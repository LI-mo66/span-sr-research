"""Small actual-F0 CUDA resume check for the read-only journal overlay."""
import copy
import json
from pathlib import Path
import tempfile

import torch
import train as t
import guarded360 as g
import resume_streaming as s


def main():
    torch.set_num_threads(2)
    torch.manual_seed(10)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    cfg = json.loads((t.ROOT / 'research/multiscale_f0/template.json').read_text(encoding='utf-8'))
    cfg['arm'] = 'F0'; cfg['model']['upscale'] = 3
    arch, _ = t.a.fusion.components()
    model = t.a.fusion.build_model(arch, cfg).cuda().train()
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, [200000,400000,600000,800000], gamma=.5)
    st = scheduler.state_dict()
    st.update(last_epoch=500000, _last_lr=[5e-5], _step_count=500001)
    scheduler.load_state_dict(st); opt.param_groups[0]['lr'] = 5e-5
    batches = []
    for _ in range(4):
        x = torch.rand(2,3,8,8,device='cuda')
        with torch.no_grad():
            y = model(x).detach() + torch.rand(2,3,24,24,device='cuda') * .2
        batches.append((x,y))
    def advance():
        before = copy.deepcopy(model.state_dict())
        value = t.a.step(model,opt,scheduler,batches)
        t.apply_cap(model,before,t.RHO,t.GROUPS)
        return dict(update=scheduler.last_epoch,mean_l1=value['mean_l1'])
    rows = [advance(), advance()]
    saved = t.a.snapshot(model,opt,scheduler,500002,t.a.rng())
    advance(); advance()
    expected = t.a.snapshot(model,opt,scheduler,500004,t.a.rng())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        torch.save(saved, root/'state.pt')
        loaded = torch.load(root/'state.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(loaded['model'],strict=True)
        opt.load_state_dict(loaded['optimizer']); scheduler.load_state_dict(loaded['scheduler'])
        t.a.restore(loaded['rng'])
        path = root/'steps.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        legacy = t.committed(path,500002,1,500001)
        original_bytes = path.read_bytes()
        # Use the installed entry-point hook, not just the standalone reader.
        g.native = lambda project: t
        s.install(g,root/'overlay.json')
        hooked = g.native(t.ROOT)
        observed = hooked.committed(path,500002,1,500001)
        assert list(observed) == legacy
        assert [r['mean_l1'] for r in observed][-1000:] == [r['mean_l1'] for r in legacy][-1000:]
        assert path.read_bytes() == original_bytes
        t.equal(loaded,t.a.snapshot(model,opt,scheduler,500002,t.a.rng()))
        advance(); advance()
        t.equal(expected,t.a.snapshot(model,opt,scheduler,500004,t.a.rng()))
    print(json.dumps(dict(status='PASS',gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        checks=['Actual F0 CUDA direct4 equals disk2+streaming recovery+2',
                'Full model/Adam/scheduler/Python/NumPy/torch/CUDA RNG exact equality',
                'Legacy and streaming committed rows/rolling losses identical; clean file bytes unchanged'],
        scope='Small synthetic journal/resume integration; server data and long trajectory still require runtime checks.')))


if __name__ == '__main__':
    main()
