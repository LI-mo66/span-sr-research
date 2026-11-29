"""Independent full-state continuation of the successful front-rho1e-4 case."""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/f0_x3_update_audit'))
import torch
import audit as a
from cap_screen import apply_cap
from replay314 import equal
from continue_to400 import quality_stop

FORMAT='F0-X3-frontcap-rho1e4-v2'
ORIGIN=314000
GROUPS=('conv_1','block_1')
RHO=.0001


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def finite(value):
    if torch.is_tensor(value):
        return not (value.is_floating_point() or value.is_complex()) or bool(torch.isfinite(value).all())
    if isinstance(value,dict):return all(finite(v) for v in value.values())
    if isinstance(value,(tuple,list)):return all(finite(v) for v in value)
    if isinstance(value,float):return math.isfinite(value)
    return True


def expected_lr(update):return 2e-4*.5**sum(update>=m for m in (200000,400000,600000,800000))


def json_write(path,value):
    a.write_json(path,value)
    with path.open('rb') as stream:os.fsync(stream.fileno())


def checkpoint(model,opt,scheduler,update,fingerprint,record):
    state=a.snapshot(model,opt,scheduler,update,a.rng())
    state.update(format=FORMAT,fingerprint=fingerprint,epoch=update//1000,epoch_record=record)
    return state


def check_state(state,fingerprint):
    u=state['update']
    assert state['format']==FORMAT and state['fingerprint']==fingerprint
    assert u>=ORIGIN and u%1000==0 and state['epoch']==u//1000
    assert state['scheduler']['last_epoch']==u
    assert state['scheduler']['base_lrs']==[2e-4]
    assert dict(state['scheduler']['milestones'])=={200000:1,400000:1,600000:1,800000:1}
    assert state['scheduler']['gamma']==.5
    assert state['scheduler']['_last_lr']==[expected_lr(u)]
    assert [g['lr'] for g in state['optimizer']['param_groups']]==[expected_lr(u)]
    assert set(state['rng'])=={'python','numpy','torch','cuda'}
    assert state['epoch_record']['update']==u
    assert set(state['epoch_record']['metrics'])=={n+s for n in ('DIV2K_valid','Set5','Set14','B100','Urban100','Manga109') for s in ('','_x8')}
    assert finite(state['model']) and finite(state['optimizer']) and finite(state['epoch_record'])


def committed(path,update,stride,first):
    raw=path.read_bytes();lines=raw.decode('utf-8').splitlines();rows=[]
    for i,line in enumerate(lines):
        if not line.strip():continue
        try:r=json.loads(line)
        except json.JSONDecodeError:
            if i==len(lines)-1 and not raw.endswith(b'\n'):break
            raise
        if r['update']<=update:rows.append(r)
    assert [r['update'] for r in rows]==list(range(first,update+1,stride)),str(path)
    assert finite(rows)
    canonical=''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows).encode()
    if canonical!=raw:
        path.with_name(path.name+f'.before-resume-{time.time_ns()}.txt').write_bytes(raw)
        tmp=path.with_suffix('.tmp');tmp.write_bytes(canonical);tmp.replace(path)
    return rows


def full_updates(model,before,proposal,caps):
    named=dict(model.named_parameters());active={r['group'] for r in caps if r['cap_active']}
    rows=[]
    for r in proposal:
        name=r['name'];pn=r['parameter_norm']
        if name.split('.',1)[0] in active:
            delta=named[name].detach()-before[name]
            dn=float(delta.norm());maximum=float(delta.abs().max())
        else:dn=r['update_norm'];maximum=r['update_absmax']
        rows.append(dict(name=name,parameter_norm=pn,proposed_delta_norm=r['update_norm'],
            applied_delta_norm=dn,applied_relative_update=dn/max(pn,1e-30),applied_absmax=maximum))
    return rows


def print_scores(history):
    current=history[-1]
    print('CURRENT_AND_BEST epoch',current['update']//1000,'update',current['update'],flush=True)
    print('dataset currentPSNR currentSSIM bestPSNR sameWeightSSIM bestEpoch bestUpdate mark',flush=True)
    for name,score in current['metrics'].items():
        best=min(history,key=lambda r:(-r['metrics'][name]['psnr'],r['update']))
        peak=best['metrics'][name]
        print(name,f"{score['psnr']:.8f}",f"{score['ssim']:.8f}",f"{peak['psnr']:.8f}",
            f"{peak['ssim']:.8f}",best['update']//1000,best['update'],
            'NEW_BEST' if best['update']==current['update'] else '',flush=True)
    selected=min(history,key=lambda r:(-r['metrics']['DIV2K_valid']['psnr'],r['update']))
    print('UNIFIED_DIV_SELECTED_UPDATE',selected['update'],'best history starts at promoted314K',flush=True)


def receipt(out,update):
    names=['latest.pt',f'epoch{update//1000:05d}_u{update}.pt','epochs.jsonl','steps.jsonl',
           'parameter-updates.jsonl','protocol.json','reference314k.json']
    hashes={}
    for name in names:
        path=out/name
        for attempt in range(3):
            try:
                with path.open('rb') as stream:os.fsync(stream.fileno())
                hashes[name]=a.trainer.digest(path);break
            except OSError:
                if attempt==2:raise
                time.sleep(2)
    json_write(out/f'verification-{update}.json',dict(status='PASS',as_of_update=update,file_sha256=hashes,
        mutable_on_resume=['latest.pt','epochs.jsonl','steps.jsonl','parameter-updates.jsonl']))
    json_write(out/f'COMPLETE-{update}.json',dict(update=update,status='FILES_VERIFIED_NOT_STABILITY_PROOF'))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-project',type=Path,required=True)
    p.add_argument('--diagnostic',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--until-update',type=int,required=True)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    out=args.output.resolve();source=args.source_project.resolve();diagnostic=args.diagnostic.resolve()
    assert out.is_relative_to(Path('/home/featurize/work').resolve())
    assert ORIGIN<args.until_update<=1000000 and args.until_update%1000==0
    assert torch.__version__=='2.2.2+cu121' and torch.cuda.is_available()
    assert '4090' in torch.cuda.get_device_name()
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()=='6e71b81cdcb53479233b674d35132f7233f96e64'
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=source,text=True).strip()
    source_run=source/'runs/F0-X3-FRONTCAP5E4-S10-V1'
    parent=read(source_run/'protocol.json')
    old=read(diagnostic/'report.json');trial=old['results']['front1e4']
    assert old['status']=='COUNTERFACTUALS_COMPLETE_REVIEW_REQUIRED' and old['source_unchanged']
    assert old['start_update']==313000 and old['reference_exact']
    assert trial['completed_updates']==1000 and trial['failure'] is None and finite(trial['metrics'])
    trial_protocol=read(diagnostic/'protocol.json')
    assert trial_protocol['start']==313000 and trial_protocol['stop']==314000
    assert trial_protocol['adam_reset'] is False and trial_protocol['architecture_changed'] is False
    assert trial['sample_stream_sha256']==trial_protocol['expected_sample_stream_sha256']
    assert ['front1e4',RHO,list(GROUPS)] in trial_protocol['plans']
    origin=diagnostic/'front1e4/diagnostic-end.pt'
    counter_steps=diagnostic/'front1e4/steps.jsonl'
    input_paths=[origin,diagnostic/'report.json',diagnostic/'protocol.json',counter_steps,
                 source_run/'protocol.json',source_run/'reference295k.json']
    input_hashes={str(path):a.trainer.digest(path) for path in input_paths}
    counter_rows=[json.loads(s) for s in counter_steps.read_text().splitlines() if s.strip()]
    assert [r['update'] for r in counter_rows]==list(range(313001,314001)) and finite(counter_rows)
    assert all(tuple(c['group'] for c in r['caps'])==GROUPS and all(c['rho']==RHO for c in r['caps']) for r in counter_rows)
    cfg=parent['original_cfg'];manifests=parent['data']
    assert cfg['arm']=='F0' and cfg['model']['upscale']==3 and cfg['hr_patch']==192
    assert cfg['effective_batch']==64 and cfg['micro_batch']==16 and cfg['loader_workers']==0
    assert cfg['self_ensemble'] is True and cfg['crop_border']==3 and cfg['test_y_channel'] is True
    for rel,sha in parent['code_hashes'].items():
        assert a.trainer.digest(ROOT/rel)==sha,rel
    dependencies=list(parent['code_hashes'])+[
        'research/multiscale_f0/trainer.py','research/runtime.py','research/image_io.py',
        'basicsr/archs/span_arch.py','basicsr/utils/registry.py','basicsr/utils/color_util.py',
        'basicsr/metrics/metric_util.py','basicsr/metrics/psnr_ssim.py']
    for rel in dependencies:
        assert a.trainer.digest(ROOT/rel)==a.trainer.digest(source/rel),rel
    code_hashes={rel:a.trainer.digest(ROOT/rel) for rel in dependencies}
    for rel in ('research/f0_x3_update_audit/replay314.py','research/f0_x3_update_audit/continue_to400.py'):
        code_hashes[rel]=a.trainer.digest(ROOT/rel)
    code_hashes[str(Path(__file__).relative_to(ROOT))]=a.trainer.digest(Path(__file__))
    protocol=dict(format=FORMAT,origin_update=ORIGIN,input_hashes=input_hashes,code_hashes=code_hashes,
        parent_fingerprint=hashlib.sha256(json.dumps(parent,sort_keys=True).encode()).hexdigest(),
        original_cfg=cfg,data=manifests,rho=RHO,groups=list(GROUPS),gradient_clip=.1,
        optimizer_reset=False,loss='RGB L1',architecture_changed=False,model_mapping_changed=False,
        stage_limit_not_scheduler_horizon=True,
        stopping='Original raw microL1>1; meanL1>max(.1,4*recentMedian); probe jump2x and>.001; preclip>1 abort-only; existing295K quality gates. No automatic rescue.',
        environment=dict(torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name()))
    fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    out.parent.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(out.parent).free>3*1024**3
    if args.resume:
        assert read(out/'protocol.json')==protocol
        assert not (out/'ANOMALY.json').exists(),'Do not silently resume a failed trial'
        state=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
        check_state(state,fingerprint)
        assert a.trainer.digest(out/'latest.pt')==read(out/f"verification-{state['update']}.json")['file_sha256']['latest.pt']
    else:
        assert not out.exists(),'Output exists; use reviewed resume or a new run'
        state=torch.load(origin,map_location='cpu',weights_only=False)
        assert state['format']=='X3-native-update-diagnostic-v1' and state['update']==ORIGIN
        assert state['scheduler']['last_epoch']==ORIGIN and state['scheduler']['base_lrs']==[2e-4]
        assert state['scheduler']['_last_lr']==[1e-4] and state['scheduler']['gamma']==.5
        assert dict(state['scheduler']['milestones'])=={200000:1,400000:1,600000:1,800000:1}
        assert [g['lr'] for g in state['optimizer']['param_groups']]==[1e-4]
        assert set(state['rng'])=={'python','numpy','torch','cuda'}
        assert finite(state['model']) and finite(state['optimizer'])
        out.mkdir();json_write(out/'protocol.json',protocol)
    (out/'status.txt').write_text('PREFLIGHT_AND_PROMOTION_CHECK\n')
    start=update=state['update'];assert start<args.until_update
    a.trainer.SCALE=3
    data={n:[(Path(r['hr']),Path(r['lr'])) for r in rows] for n,rows in manifests.items()}
    assert {n:len(rows) for n,rows in data.items()}==dict(train=3450,DIV2K_valid=100,Set5=5,Set14=14,B100=100,Urban100=100,Manga109=109)
    for n,rows in manifests.items():
        for r in rows:
            for side in ('hr','lr'):assert a.trainer.digest(Path(r[side]))==r[side+'_sha256']
        print('PASS ordered original PNG hashes',n,len(rows),flush=True)
    training_hr={r['hr_sha256'] for r in manifests['train']}
    for n,rows in manifests.items():
        if n!='train':assert not training_hr & {r['hr_sha256'] for r in rows}
    a.enable_cache(manifests,args.cache)
    for n,pairs in data.items():
        for hr,lr in pairs:
            high,low=a.trainer.aligned(hr,lr)
            if n=='train':assert min(low.shape[:2])>=64
        print('PASS geometry',n,len(pairs),flush=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    arch,metrics=a.fusion.components()
    model=a.fusion.build_model(arch,cfg).cuda().train();model.load_state_dict(state['model'],strict=True)
    assert not any(isinstance(m,(torch.nn.modules.batchnorm._BatchNorm,torch.nn.Dropout,
        torch.nn.Dropout2d,torch.nn.Dropout3d)) for m in model.modules())
    opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=cfg['lr'],
        betas=tuple(cfg['adam_betas']),eps=cfg['adam_eps'])
    scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,cfg['milestones'],gamma=cfg['gamma'])
    opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
    assert len(opt.state)==272
    equal(model.state_dict(),state['model']);equal(opt.state_dict(),state['optimizer']);equal(scheduler.state_dict(),state['scheduler'])
    private=random.Random(12345)
    sample=[a.trainer.sample(private.choice(data['train']),192,private) for _ in range(4)]
    fixed=tuple(torch.stack([s[k] for s in sample]).cuda() for k in (0,1))
    rng=state['rng']
    validation={n:pairs for n,pairs in data.items() if n!='train'}
    if not args.resume:
        folder=out/'promotion-check';folder.mkdir()
        scores=a.trainer.evaluate(model,validation,metrics,cfg,folder,314,ORIGIN)
        for name,score in scores.items():
            for key,value in score.items():assert abs(value-trial['metrics'][name][key])<2e-6,(name,key,value,trial['metrics'][name][key])
        for name,param in model.named_parameters():
            if param.requires_grad:equal(param,state['model'][name])
        equal(opt.state_dict(),state['optimizer']);equal(scheduler.state_dict(),state['scheduler'])
        json_write(out/'reference314k.json',scores)
        reference=read(source_run/'reference295k.json');json_write(out/'reference295k.json',reference)
        history=[dict(update=ORIGIN,metrics=scores)]
        (out/'epochs.jsonl').write_text(json.dumps(history[0])+'\n')
        (out/'steps.jsonl').touch();(out/'parameter-updates.jsonl').touch()
        a.restore(rng)
        initial=checkpoint(model,opt,scheduler,ORIGIN,fingerprint,history[0]);check_state(initial,fingerprint)
        a.trainer.atomic_save(initial,out/'epoch00314_u314000.pt');a.trainer.atomic_save(initial,out/'latest.pt')
        reloaded=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
        check_state(reloaded,fingerprint)
        equal(model.state_dict(),reloaded['model']);equal(opt.state_dict(),reloaded['optimizer'])
        equal(scheduler.state_dict(),reloaded['scheduler']);equal(a.rng(),reloaded['rng'])
        del initial,reloaded
        receipt(out,ORIGIN)
        print('PASS promotion: strict full state, six-set plain+x8 metrics, saved-reloaded state and RNG; no Adam reset',flush=True)
    else:
        history=committed(out/'epochs.jsonl',update,1000,ORIGIN)
        equal(history[-1],state['epoch_record'])
        committed(out/'steps.jsonl',update,1,ORIGIN+1)
        committed(out/'parameter-updates.jsonl',update,1,ORIGIN+1)
        reference=read(out/'reference295k.json')
        a.restore(rng)
    del state
    losses=[r['mean_l1'] for r in counter_rows]
    if args.resume:losses=(losses+[r['mean_l1'] for r in committed(out/'steps.jsonl',update,1,ORIGIN+1)])[-1000:]
    print_scores(history)
    reason=quality_stop(history,reference)
    status='STOPPED_QUALITY_REVIEW_REQUIRED' if reason else 'TRAINING'
    (out/'status.txt').write_text(status+'\n')
    previous=None
    with (out/'steps.jsonl').open('a',buffering=1) as steps,(out/'parameter-updates.jsonl').open('a',buffering=1) as updates:
        while update<args.until_update and reason is None:
            before=a.snapshot(model,opt,scheduler,update,a.rng())
            probe_before=a.probe(model,fixed);batches=[];samples_log=[];value=None;caps=[]
            def draw():
                for micro in range(4):
                    samples=[]
                    for _ in range(16):
                        pair=random.choice(data['train']);trace=a.RandomTrace(random)
                        samples.append(a.trainer.sample(pair,192,trace))
                        samples_log.append(dict(micro=micro,hr=str(pair[0]),lr=str(pair[1]),draws=trace.draws))
                    b=tuple(torch.stack([s[k] for s in samples]) for k in (0,1));batches.append(b)
                    yield tuple(t.cuda() for t in b)
            lr_used=[g['lr'] for g in opt.param_groups]
            try:
                value=a.step(model,opt,scheduler,draw());assert not value.get('original_loss_guard'),value
                caps=apply_cap(model,before['model'],RHO,GROUPS)
                probe_after=a.probe(model,fixed)
                assert value['gradient_norm_before_clip']<=1.,('gradient-shock abort-only',value['gradient_norm_before_clip'])
                assert value['mean_l1']<=max(.1,4*statistics.median(losses)),('whole-step loss',value['mean_l1'])
                assert not (probe_after>2*probe_before and probe_after-probe_before>.001),('probe jump',probe_before,probe_after)
                assert [g['lr'] for g in opt.param_groups]==[expected_lr(update+1)]
                assert all(torch.isfinite(p).all() for p in model.parameters())
            except Exception as error:
                a.trainer.atomic_save(dict(before=before,after=a.snapshot(model,opt,scheduler,scheduler.last_epoch,a.rng()),
                    previous=previous,batches=batches,samples=samples_log,fixed_probe=fixed,values=value,caps=caps,
                    attempted_update=update+1,diagnostic_only=True),out/'failure.pt')
                json_write(out/'ANOMALY.json',dict(attempted_update=update+1,error=repr(error),
                    action='Abort, retain instance and complete checkpoint; no automatic rollback/retry/LR change'))
                raise
            update+=1
            details=full_updates(model,before['model'],value['changes'],caps)
            updates.write(json.dumps(dict(update=update,parameters=details),allow_nan=False)+'\n')
            row=dict(update=update,mean_l1=value['mean_l1'],micro_losses=value['micro_losses'],lr_used=lr_used,
                lr_after=[g['lr'] for g in opt.param_groups],gradient_norm_before_clip=value['gradient_norm_before_clip'],
                gradient_norm_after_clip=value['gradient_norm_after_clip'],fixed_probe_before=probe_before,
                fixed_probe_after=probe_after,caps=caps)
            steps.write(json.dumps(row,allow_nan=False)+'\n');losses=(losses+[row['mean_l1']])[-1000:]
            previous=dict(before=before,batches=batches,samples=samples_log,update=update)
            if update==start+1 or update%100==0:print('RHO1E4',update,'/',args.until_update,json.dumps(row),flush=True)
            del value
            if update%1000==0:
                scores=a.trainer.evaluate(model,validation,metrics,cfg,out,update//1000,update)
                assert finite(scores) and finite(opt.state_dict())
                record=dict(update=update,metrics=scores);history.append(record)
                state=checkpoint(model,opt,scheduler,update,fingerprint,record);check_state(state,fingerprint)
                a.trainer.atomic_save(state,out/f'epoch{update//1000:05d}_u{update}.pt')
                with (out/'epochs.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                a.trainer.atomic_save(state,out/'latest.pt');del state
                reason=quality_stop(history,reference)
                json_write(out/f'gate-{update}.json',dict(update=update,stop=reason))
                receipt(out,update)
                print_scores(history)
                print('QUALITY_GATE',update,json.dumps(reason),flush=True)
    if reason:status='STOPPED_QUALITY_REVIEW_REQUIRED'
    else:status=f'COMPLETE_{args.until_update//1000}K_REVIEW_REQUIRED_NO_SHUTDOWN'
    assert all(a.trainer.digest(Path(path))==sha for path,sha in input_hashes.items())
    selected=min(history,key=lambda r:(-r['metrics']['DIV2K_valid']['psnr'],r['update']))
    json_write(out/'report.json',dict(status=status,update=update,stop_reason=reason,
        source_unchanged=True,selected_update=selected['update'],selected_metrics=selected['metrics'],
        fixed_end_metrics=history[-1]['metrics'],scope='One seed, optimization-only continuation; not permanent stability proof.'))
    (out/'status.txt').write_text(status+'\n')
    print('RHO1E4_FINISHED',status,update,flush=True)


if __name__=='__main__':main()
