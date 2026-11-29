"""Actual F0 shape/optimizer/moment invariants for both proposed cap configurations."""
import copy
import json
import torch
import audit as a
from cap_screen import apply_cap
from replay314 import equal
from counterfactual314 import image_gradients


def main():
    torch.set_num_threads(2);torch.manual_seed(10)
    cfg=json.loads((a.ROOT/'research/multiscale_f0/template.json').read_text())
    cfg['arm']='F0';cfg['model']['upscale']=3
    arch,_=a.fusion.components()
    model=a.fusion.build_model(arch,cfg).cuda().train()
    optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=1e-4)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,[200000,400000],gamma=.5)
    batches=[]
    for _ in range(4):
        x=torch.rand(2,3,8,8,device='cuda')
        with torch.no_grad():y=model(x).detach()+torch.rand(2,3,24,24,device='cuda')*.02
        batches.append((x,y))
    seed=a.snapshot(model,optimizer,scheduler,0,a.rng())
    for rho,groups in ((.0001,('conv_1','block_1')),(.0005,('conv_1','block_1','block_2','block_3'))):
        model.load_state_dict(seed['model'],strict=True)
        optimizer.load_state_dict(copy.deepcopy(seed['optimizer']))
        scheduler.load_state_dict(copy.deepcopy(seed['scheduler']))
        a.restore(seed['rng']);before=copy.deepcopy(model.state_dict())
        value=a.step(model,optimizer,scheduler,batches)
        assert not value.get('original_loss_guard')
        proposal=copy.deepcopy(model.state_dict());moments=copy.deepcopy(optimizer.state_dict())
        rows=apply_cap(model,before,rho,groups)
        assert tuple(r['group'] for r in rows)==groups
        assert all(r['applied_delta_norm']<=r['parameter_norm']*rho*1.001+1e-6 for r in rows)
        for name,p in model.named_parameters():
            if not any(name.startswith(g+'.') or name==g for g in groups):equal(p,proposal[name])
        equal(moments,optimizer.state_dict())
        assert optimizer.param_groups[0]['lr']==1e-4 and scheduler.last_epoch==1
        assert model(batches[0][0]).shape==(2,3,24,24)
        if rho==.0001:
            attribution=image_gradients(model,dict(before=dict(model=before),
                gradients_after_clip=value['gradients_after_clip'],batches=batches,
                samples=[dict(index=i) for i in range(8)],after=dict(update=1),
                row=dict(gradient_norm_before_clip=value['gradient_norm_before_clip'])))
            assert len(attribution['images'])==8
            assert abs(attribution['sum_projection']-attribution['total_preclip_norm'])<1e-5
    print('PASS both actual F0 cap plans: group bounds, untouched groups, unchanged Adam moments, LR and shape',flush=True)
    print('PASS per-image gradient attribution reconstructs actual F0 total preclip norm',flush=True)


if __name__=='__main__':main()
