"""Actual-F0 CUDA tests: full-state promotion/restore and warning-vs-failure policy."""
import copy
import json
from pathlib import Path
import tempfile

import torch
import train as t
import guarded360 as g


def rejected(action, label):
    try: action()
    except AssertionError: return
    raise AssertionError('Accepted '+label)


def main():
    torch.set_num_threads(2); torch.manual_seed(10)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=True; torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    cfg=json.loads((t.ROOT/'research/multiscale_f0/template.json').read_text())
    cfg['arm']='F0'; cfg['model']['upscale']=3
    arch,_=t.a.fusion.components(); model=t.a.fusion.build_model(arch,cfg).cuda().train()
    opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=2e-4)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,[200000,400000,600000,800000],gamma=.5)
    sc=scheduler.state_dict(); sc.update(last_epoch=359998,_last_lr=[1e-4],_step_count=359999); scheduler.load_state_dict(sc)
    opt.param_groups[0]['lr']=1e-4
    batches=[]
    for _ in range(4):
        x=torch.rand(2,3,8,8,device='cuda')
        with torch.no_grad(): y=model(x).detach()+torch.rand(2,3,24,24,device='cuda')*.2
        batches.append((x,y))
    def advance():
        before=copy.deepcopy(model.state_dict()); pb=t.a.probe(model,batches[0])
        value=t.a.step(model,opt,scheduler,batches); caps=t.apply_cap(model,before,t.RHO,t.GROUPS)
        pa=t.a.probe(model,batches[0])
        warning=g.functional_guard(t,value,caps,pb,pa,.2,[.1]*1000,[p['lr'] for p in opt.param_groups],scheduler.last_epoch)
        return value,caps,pb,pa,warning
    advance(); advance(); assert scheduler.last_epoch==360000
    metrics={name:dict(psnr=30.,ssim=.9) for name in g.LABELS}
    saved=g.snapshot(t,model,opt,scheduler,360000,'fixture',dict(update=360000,metrics=metrics))
    advance(); advance()
    expected=t.a.snapshot(model,opt,scheduler,360002,t.a.rng())
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'latest.pt'; torch.save(saved,path)
        loaded=torch.load(path,map_location='cpu',weights_only=False); g.check_state(t,loaded,'fixture')
        model.load_state_dict(loaded['model'],strict=True); opt.load_state_dict(loaded['optimizer'])
        scheduler.load_state_dict(loaded['scheduler']); t.a.restore(loaded['rng'])
        advance(); advance()
        t.equal(expected,t.a.snapshot(model,opt,scheduler,360002,t.a.rng()))
    # Force a genuine large finite gradient in this fixture; model architecture and forward are unchanged.
    target=next(p for n,p in model.named_parameters() if n=='conv_1.conv.0.weight')
    handle=target.register_hook(lambda grad:grad*1e7)
    try: value,caps,pb,pa,warning=advance()
    finally: handle.remove()
    assert warning and value['gradient_norm_before_clip']>1 and value['gradient_norm_after_clip']<=.1+5e-6
    def check(v=value,c=caps,left=pb,right=pa):
        return g.functional_guard(t,v,c,left,right,.2,[.1]*1000,[1e-4],360003)
    bad=dict(value,gradient_norm_after_clip=.2); rejected(lambda:check(v=bad),'postclip violation')
    bad=dict(value,mean_l1=float('nan')); rejected(lambda:check(v=bad),'nonfinite loss')
    badcaps=copy.deepcopy(caps); badcaps[0]['applied_delta_norm']=1.
    rejected(lambda:check(c=badcaps),'actual cap violation')
    rejected(lambda:check(right=max(.8,pb*3)),'probe damage')
    boundary=copy.deepcopy(saved); boundary.update(update=400000,epoch=400,epoch_record=dict(update=400000,metrics=metrics))
    boundary['scheduler'].update(last_epoch=400000,_last_lr=[5e-5]); boundary['optimizer']['param_groups'][0]['lr']=5e-5
    g.check_state(t,boundary,'fixture')
    boundary['optimizer']['param_groups'][0]['lr']=1e-4
    rejected(lambda:g.check_state(t,boundary,'fixture'),'wrong400K saved LR')
    # Small CPU artifact fixture with the real400K schedule transition and full journal counts.
    boundary['optimizer']['param_groups'][0]['lr']=5e-5
    boundary['model']={'fixture':torch.ones(1)}
    boundary['optimizer']['state']={}
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        history=[dict(update=u,metrics=metrics) for u in range(360000,400001,1000)]
        (out/'epochs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
        (out/'steps.jsonl').write_text(''.join(json.dumps(dict(update=u,lr_used=[t.expected_lr(u-1)],lr_after=[t.expected_lr(u)]))+'\n' for u in range(360001,400001)))
        (out/'parameter-updates.jsonl').write_text(''.join(json.dumps(dict(update=u,parameters=[]))+'\n' for u in range(360001,400001)))
        (out/'warnings.jsonl').touch()
        for name in ('protocol.json','reference360k.json','reference295k.json','parent-best.json'):
            (out/name).write_text('{}')
        boundary['epoch_record']=history[-1]
        torch.save(boundary,out/'latest.pt'); torch.save(boundary,out/'epoch00400_u400000.pt')
        g.receipt(t,out,400000); result=g.audit_output(t,out,'fixture',400000)
        assert result['step_count']==40000 and result['lr']==[5e-5]
        (out/'steps.jsonl').write_text('corrupt\n')
        rejected(lambda:g.audit_output(t,out,'fixture',400000),'damaged final artifact')
    print(json.dumps(dict(status='PASS',device=torch.cuda.get_device_name(),torch=str(torch.__version__),
        preclip_warning_fixture=value['gradient_norm_before_clip'],postclip=value['gradient_norm_after_clip'],
        checks=['Actual F0 full model/Adam/scheduler/RNG disk2+2 restore equals direct4',
            'Genuine finite high-gradient warning remains clipped and projected',
            'Reject postclip, cap, probe and nonfinite violations','400K state requires5e-5',
            '400K artifact audit: hashes,40000 contiguous updates,41 evaluations and LR boundary; reject corruption'],
        scope='Small synthetic CUDA integration, not long-term stability or real360K promotion.')),flush=True)


if __name__=='__main__': main()
