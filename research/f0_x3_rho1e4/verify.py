"""Actual F0 promotion/restore and native scheduler boundary checks; no accuracy claim."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import torch
import train as t


def main(device,output):
    torch.set_num_threads(2);torch.manual_seed(10)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    cfg=json.loads((t.ROOT/'research/multiscale_f0/template.json').read_text())
    cfg['arm']='F0';cfg['model']['upscale']=3
    arch,_=t.a.fusion.components()
    model=t.a.fusion.build_model(arch,cfg).to(device).train()
    opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=2e-4)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,[200000,400000,600000,800000],gamma=.5)
    sc=scheduler.state_dict();sc.update(last_epoch=313998,_last_lr=[1e-4],_step_count=313999)
    scheduler.load_state_dict(sc);opt.param_groups[0]['lr']=1e-4
    batches=[]
    for _ in range(4):
        x=torch.rand(2,3,8,8,device=device)
        with torch.no_grad():y=model(x).detach()+torch.rand(2,3,24,24,device=device)*.02
        batches.append((x,y))
    active=0
    def advance():
        nonlocal active
        before=copy.deepcopy(model.state_dict())
        value=t.a.step(model,opt,scheduler,batches);assert not value.get('original_loss_guard')
        proposal=copy.deepcopy(model.state_dict());moments=copy.deepcopy(opt.state_dict())
        caps=t.apply_cap(model,before,t.RHO,t.GROUPS)
        t.equal(moments,opt.state_dict())
        details=t.full_updates(model,before,value['changes'],caps)
        assert len(details)==len(value['changes']) and t.finite(details)
        for row in details:
            if row['name'].split('.',1)[0] not in t.GROUPS:
                t.equal(dict(model.named_parameters())[row['name']],proposal[row['name']])
        active+=sum(r['cap_active'] for r in caps)
    advance();advance();assert scheduler.last_epoch==314000
    # Inference cache refresh must not change trainable weights or Adam/scheduler.
    source=t.a.snapshot(model,opt,scheduler,314000,t.a.rng())
    model.eval()
    with torch.inference_mode():assert model(batches[0][0]).shape==(2,3,24,24)
    model.train()
    for name,param in model.named_parameters():
        if param.requires_grad:t.equal(param,source['model'][name])
    t.equal(opt.state_dict(),source['optimizer']);t.equal(scheduler.state_dict(),source['scheduler'])
    t.a.restore(source['rng'])
    metrics={n+s:dict(psnr=30.,ssim=.9) for n in ('DIV2K_valid','Set5','Set14','B100','Urban100','Manga109') for s in ('','_x8')}
    saved=t.checkpoint(model,opt,scheduler,314000,'fixture',dict(update=314000,metrics=metrics))
    t.check_state(saved,'fixture')
    invalid=copy.deepcopy(saved);invalid['format']='X3-native-update-diagnostic-v1'
    try:t.check_state(invalid,'fixture')
    except AssertionError:pass
    else:raise AssertionError('Wrong checkpoint format accepted')
    advance();advance()
    expected=copy.deepcopy((model.state_dict(),opt.state_dict(),scheduler.state_dict(),t.a.rng()))
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);file=root/'latest.pt';torch.save(saved,file)
        loaded=torch.load(file,map_location='cpu',weights_only=False);t.check_state(loaded,'fixture')
        model.load_state_dict(loaded['model'],strict=True);opt.load_state_dict(loaded['optimizer'])
        scheduler.load_state_dict(loaded['scheduler']);t.a.restore(loaded['rng'])
        advance();advance()
        t.equal(expected,(model.state_dict(),opt.state_dict(),scheduler.state_dict(),t.a.rng()))
        log=root/'steps.jsonl'
        log.write_text('{"update":314001}\n{"update":314002}\n{"update":314003')
        assert len(t.committed(log,314001,1,314001))==1
        assert list(root.glob('steps.jsonl.before-resume-*'))
        log.write_text('{"update":314002}\n')
        try:t.committed(log,314002,1,314001)
        except AssertionError:pass
        else:raise AssertionError('Committed gap accepted')
        log.write_text('{"update":314000}\n{"update":315000}\n')
        assert len(t.committed(log,315000,1000,314000))==2
    assert active>0
    parameter=torch.nn.Parameter(torch.ones((),device=device))
    optimizer=torch.optim.Adam([parameter],lr=2e-4)
    schedule=torch.optim.lr_scheduler.MultiStepLR(optimizer,[200000,400000,600000,800000],gamma=.5)
    state=schedule.state_dict();state.update(last_epoch=399999,_last_lr=[1e-4],_step_count=400000)
    schedule.load_state_dict(state);optimizer.param_groups[0]['lr']=1e-4
    for u,used,after in ((400000,1e-4,5e-5),(400001,5e-5,5e-5)):
        assert optimizer.param_groups[0]['lr']==used
        parameter.grad=torch.ones_like(parameter);optimizer.step();schedule.step()
        assert schedule.last_epoch==u and optimizer.param_groups[0]['lr']==after==t.expected_lr(u)
    report=dict(status='PASS',device=device,torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if device=='cuda' else None,
        checks=['Actual F0 rho1e-4 active projection','Untouched groups/Adam moments unchanged',
                'Trainable weights invariant under inference cache refresh','Formal checkpoint format validation',
                'Disk2+2 resume equals direct4: full model/Adam/scheduler/RNG','Committed journal/partial tail/gap handling',
                'Actual Adam/MultiStep400K boundary'],scope='Synthetic engineering checks only; real diagnostic state/data/metrics checked on server before training.')
    if output:Path(output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--output')
    args=p.parse_args();main(args.device,args.output)
