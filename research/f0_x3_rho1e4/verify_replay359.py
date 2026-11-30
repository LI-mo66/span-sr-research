"""Small actual-F0 CUDA checks for the isolated trigger replay helpers."""
import copy
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import torch
import train as t
from replay359_gpu import actual_step, attribution


def main():
    torch.set_num_threads(2); torch.manual_seed(10)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True; torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    cfg = json.loads((t.ROOT / 'research/multiscale_f0/template.json').read_text())
    cfg['arm'] = 'F0'; cfg['model']['upscale'] = 3
    cfg['crop_border'] = 3; cfg['self_ensemble'] = True
    arch, metrics = t.a.fusion.components()
    model = t.a.fusion.build_model(arch, cfg).cuda().train()
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, [200000,400000,600000,800000], gamma=.5)
    ss = scheduler.state_dict(); ss.update(last_epoch=359619, _last_lr=[1e-4], _step_count=359620)
    scheduler.load_state_dict(ss)
    batches = []
    for _ in range(4):
        x = torch.rand(2, 3, 8, 8, device='cuda')
        with torch.no_grad(): y = model(x).detach() + torch.rand(2, 3, 24, 24, device='cuda') * .02
        batches.append((x, y))
    before = t.a.snapshot(model, opt, scheduler, 359619, t.a.rng())
    first, caps = actual_step(t, model, opt, scheduler, batches)
    after = t.a.snapshot(model, opt, scheduler, 359620, t.a.rng())
    model.load_state_dict(before['model'], strict=True)
    opt.load_state_dict(copy.deepcopy(before['optimizer'])); scheduler.load_state_dict(before['scheduler'])
    t.a.restore(before['rng'])
    second, caps2 = actual_step(t, model, opt, scheduler, batches)
    t.equal(first, second); t.equal(caps, caps2)
    t.equal(model.state_dict(), after['model']); t.equal(opt.state_dict(), after['optimizer'])
    t.equal(scheduler.state_dict(), after['scheduler']); t.equal(t.a.rng(), after['rng'])
    model.load_state_dict(before['model'], strict=True)
    result = attribution(t, model, batches, first['gradients_after_clip'], first['gradient_norm_before_clip'], 'cuda')
    assert len(result['rows']) == 8
    assert abs(result['summed_signed_contributions'] - 1) < 2e-3
    model.load_state_dict(after['model'], strict=True)
    t.a.trainer.SCALE = 3
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        cv2.imwrite(str(folder / 'lr.png'), np.full((8,8,3), 127, dtype=np.uint8))
        cv2.imwrite(str(folder / 'hr.png'), np.full((24,24,3), 127, dtype=np.uint8))
        scores = t.a.trainer.evaluate(model, {'fixture': [(folder/'hr.png', folder/'lr.png')]},
            metrics, cfg, folder, 359, 359620)
        assert t.finite(scores) and set(scores) == {'fixture','fixture_x8'}
        for name, param in model.named_parameters():
            if param.requires_grad: t.equal(param, after['model'][name])
        t.equal(opt.state_dict(), after['optimizer']); t.equal(scheduler.state_dict(), after['scheduler'])
    print(json.dumps(dict(status='PASS', device=torch.cuda.get_device_name(), torch=str(torch.__version__),
        attribution_relative_error=result['relative_reconstruction_error'],
        checks=['Actual F0 exact native step replay with projection', 'Full model/Adam/scheduler/RNG equality',
            'Per-image gradient reconstruction', 'Plain+x8 PNG evaluation preserves trainable parameters and optimizer'],
        scope='Small synthetic integration check; real359620 snapshot and381-update behavior not tested locally.')), flush=True)


if __name__ == '__main__': main()
