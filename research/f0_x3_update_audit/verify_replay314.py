"""Actual F0 synthetic check: read-only hook and parameter observations preserve updates."""
import argparse
import copy
import json
import torch
import audit as a
from cap_screen import apply_cap
from replay314 import applied_changes, equal


def main(device):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(10)
    cfg = json.loads((a.ROOT/'research/multiscale_f0/template.json').read_text())
    cfg['arm'] = 'F0'
    cfg['model']['upscale'] = 3
    arch, _ = a.fusion.components()
    model = a.fusion.build_model(arch, cfg).to(device).train()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [200000,400000], gamma=.5)
    batches = []
    for _ in range(4):
        x = torch.rand(2,3,8,8,device=device)
        with torch.no_grad():
            y = model(x).detach() + torch.rand(2,3,24,24,device=device)*.02
        batches.append((x,y))
    seed = a.snapshot(model,optimizer,scheduler,0,a.rng())
    reference = None
    for instrumented in (False,True):
        model.load_state_dict(seed['model'],strict=True)
        optimizer.load_state_dict(copy.deepcopy(seed['optimizer']))
        scheduler.load_state_dict(copy.deepcopy(seed['scheduler']))
        a.restore(seed['rng'])
        target = None
        observations = []
        def hook(module,inputs,prediction):
            if target is not None:
                with torch.no_grad():
                    observations.append((prediction.detach()-target).abs().mean((1,2,3)).cpu().tolist())
        handle = model.register_forward_hook(hook) if instrumented else None
        for step in range(2):
            old = copy.deepcopy(model.state_dict())
            def draw():
                nonlocal target
                for x,y in batches:
                    target=y
                    yield x,y
                    target=None
            value = a.step(model,optimizer,scheduler,draw())
            assert not value.get('original_loss_guard')
            caps=apply_cap(model,old,.0005)
            if instrumented:
                changes=applied_changes(model,old)
                assert len(changes)==len(value['changes'])
                assert all(r['applied_delta_norm']>=0 for r in changes)
                assert all(r['applied_delta_norm']<=r['parameter_norm']*.0005*1.001+1e-6 for r in caps)
        if handle is not None:handle.remove()
        result=(copy.deepcopy(model.state_dict()),copy.deepcopy(optimizer.state_dict()),
                copy.deepcopy(scheduler.state_dict()),a.rng())
        if reference is None:reference=result
        else:
            equal(reference,result)
            assert len(observations)==8 and all(len(r)==2 for r in observations)
    print('PASS actual F0 observer invariance: trainable/cache state, Adam, scheduler, RNG and8 micro observations',device,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    main(p.parse_args().device)
