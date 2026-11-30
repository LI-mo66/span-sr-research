"""Full-state 360K promotion and unchanged optimization, functional abort policy v3."""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
PIN = '97c6c88045d0f93625fb812b121c614dcdc9e54a'
FORMAT = 'F0-X3-rho1e4-functional-guard-v3'
ORIGIN = 360000
REVIEWED_DIAGNOSTIC_SHA = '4a40a98b8b00410a5a872838575c718a3d796461dcfa6aa910fae5e759b3e0f9'
LABELS = {n+s for n in ('DIV2K_valid','Set5','Set14','B100','Urban100','Manga109') for s in ('','_x8')}


def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def write(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        f.write(json.dumps(value, indent=2, allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def status(out, text):
    tmp = out/'status.tmp'; tmp.write_text(text+'\n', encoding='utf-8'); tmp.replace(out/'status.txt')
    print('STATUS', text, flush=True)


def native(project):
    spec = importlib.util.spec_from_file_location('guarded_pinned_train',project/'research/f0_x3_rho1e4/train.py')
    t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t); return t


def check_state(t, state, fingerprint):
    u = state['update']
    assert state['format']==FORMAT and state['fingerprint']==fingerprint
    assert u>=ORIGIN and u%1000==0 and state['epoch']==u//1000
    assert state['scheduler']['last_epoch']==u
    assert state['scheduler']['base_lrs']==[2e-4] and state['scheduler']['gamma']==.5
    assert dict(state['scheduler']['milestones'])=={200000:1,400000:1,600000:1,800000:1}
    assert state['scheduler']['_last_lr']==[t.expected_lr(u)]
    assert [g['lr'] for g in state['optimizer']['param_groups']]==[t.expected_lr(u)]
    assert set(state['rng'])=={'python','numpy','torch','cuda'}
    assert state['epoch_record']['update']==u and set(state['epoch_record']['metrics'])==LABELS
    assert t.finite(state['model']) and t.finite(state['optimizer']) and t.finite(state['epoch_record'])


def snapshot(t, model, opt, scheduler, update, fingerprint, record):
    state = t.a.snapshot(model,opt,scheduler,update,t.a.rng())
    state.update(format=FORMAT,fingerprint=fingerprint,epoch=update//1000,epoch_record=record)
    check_state(t,state,fingerprint); return state


def functional_guard(t, value, caps, pb, pa, reference_probe, losses, lr_after, update):
    assert not value.get('original_loss_guard'), value
    assert t.finite(value) and t.finite(caps), 'Nonfinite step measurements'
    assert len(value['micro_losses'])==4 and max(value['micro_losses'])<=1.
    assert value['gradient_norm_before_clip']>=0 and 0<=value['gradient_norm_after_clip']<=.1+5e-6
    assert tuple(c['group'] for c in caps)==t.GROUPS and all(c['rho']==t.RHO for c in caps)
    assert all(c['applied_delta_norm']<=c['parameter_norm']*t.RHO*(1+1e-3)+1e-6 for c in caps)
    assert value['mean_l1']<=max(.1,4*statistics.median(losses)), 'Whole-step loss jump'
    assert math.isfinite(pb) and math.isfinite(pa)
    assert not (pa>2*pb and pa-pb>.001), 'Single-step fixed probe jump'
    assert not (pa>2*reference_probe and pa-reference_probe>.001), 'Fixed probe drift from reviewed warning'
    assert lr_after==[t.expected_lr(update)], 'Unexpected LR'
    # Preclip>1 is a warning, not an optimization intervention or automatic success.
    return value['gradient_norm_before_clip']>1.


def draw_batches(a, train, batches, samples_log):
    import torch
    for micro in range(4):
        samples=[]
        for _ in range(16):
            pair=random.choice(train); trace=a.RandomTrace(random)
            samples.append(a.trainer.sample(pair,192,trace))
            samples_log.append(dict(micro=micro,hr=str(pair[0]),lr=str(pair[1]),draws=trace.draws))
        batch=tuple(torch.stack([s[k] for s in samples]) for k in (0,1))
        batches.append(batch); yield tuple(v.cuda() for v in batch)


def scores(history):
    current=history[-1]; u=current['update']
    print('CURRENT_AND_BEST epoch',u//1000,'update',u,flush=True)
    print('dataset currentPSNR currentSSIM bestPSNR sameWeightSSIM bestEpoch bestUpdate mark',flush=True)
    for name,score in current['metrics'].items():
        best=min(history,key=lambda r:(-r['metrics'][name]['psnr'],r['update'])); peak=best['metrics'][name]
        print(name,f"{score['psnr']:.8f}",f"{score['ssim']:.8f}",f"{peak['psnr']:.8f}",f"{peak['ssim']:.8f}",
            best['update']//1000,best['update'],'NEW_BEST' if best['update']==u else '',flush=True)
    selected=min(history,key=lambda r:(-r['metrics']['DIV2K_valid']['psnr'],r['update']))
    print('UNIFIED_DIV_SELECTED_UPDATE',selected['update'],'new history starts at360K; parent history retained separately',flush=True)


def receipt(t, out, update):
    names=['latest.pt',f'epoch{update//1000:05d}_u{update}.pt','epochs.jsonl','steps.jsonl',
        'parameter-updates.jsonl','warnings.jsonl','protocol.json','reference360k.json','reference295k.json','parent-best.json']
    for name in names:
        # Writable descriptor supports fsync on both the Windows test host and Linux server.
        with (out/name).open('rb+') as f: os.fsync(f.fileno())
    write(out/f'verification-{update}.json',dict(status='PASS',as_of_update=update,
        file_sha256={name:sha(out/name) for name in names}))
    write(out/f'COMPLETE-{update}.json',dict(update=update,status='FILES_VERIFIED_NOT_STABILITY_PROOF'))


def audit_output(t, out, fingerprint, update):
    import torch
    saved=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
    check_state(t,saved,fingerprint); assert saved['update']==update
    r=read(out/f'verification-{update}.json'); assert r['status']=='PASS' and r['as_of_update']==update
    for name,digest in r['file_sha256'].items(): assert sha(out/name)==digest,name
    history=[json.loads(s) for s in (out/'epochs.jsonl').read_text().splitlines() if s.strip()]
    assert [r['update'] for r in history]==list(range(ORIGIN,update+1,1000))
    t.equal(saved['epoch_record'],history[-1])
    for name in ('steps.jsonl','parameter-updates.jsonl'):
        expected=ORIGIN+1
        with (out/name).open() as f:
            for line in f:
                if not line.strip(): continue
                row=json.loads(line); assert row['update']==expected and t.finite(row),(name,expected)
                if name=='steps.jsonl':
                    assert row['lr_used']==[t.expected_lr(expected-1)] and row['lr_after']==[t.expected_lr(expected)]
                expected+=1
        assert expected==update+1,(name,expected,update)
    return dict(update=update,latest_sha256=sha(out/'latest.pt'),
        immutable_sha256=sha(out/f'epoch{update//1000:05d}_u{update}.pt'),
        step_count=update-ORIGIN,evaluation_count=len(history),lr=saved['scheduler']['_last_lr'])


def main():
    p=argparse.ArgumentParser()
    for key in ('project','diagnostic','output'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--until-update',type=int,required=True); p.add_argument('--resume',action='store_true')
    args=p.parse_args(); project,diagnostic,out=(getattr(args,n).resolve() for n in ('project','diagnostic','output'))
    assert out.is_relative_to(project/'runs') and ORIGIN<args.until_update<=1000000 and args.until_update%1000==0
    out.mkdir(parents=True,exist_ok=True)
    result=dict(status='INITIALIZING',automatic_shutdown=False,architecture_changed=False,optimizer_reset=False)
    phase='PREFLIGHT'
    try:
        import fcntl
        lockpath=Path('/home/featurize/span-x4-runtime/logs/server-gpu.lock'); lockpath.parent.mkdir(parents=True,exist_ok=True)
        with lockpath.open('a') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
            assert not busy,('GPU_BUSY',busy)
            assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()==PIN
            assert not subprocess.check_output(['git','status','--porcelain'],cwd=project,text=True).strip()
            t=native(project); a=t.a
            import torch
            import numpy as np
            import image_io as io
            assert torch.__version__=='2.2.2+cu121' and torch.cuda.is_available() and '4090' in torch.cuda.get_device_name()
            torch.set_num_threads(2)
            torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
            torch.backends.cudnn.allow_tf32=True; torch.backends.cuda.matmul.allow_tf32=False
            torch.use_deterministic_algorithms(True)
            old=project/'runs/F0-X3-RHO1E4-U320K-01-R1'
            source_protocol=read(old/'protocol.json'); reviewed=read(diagnostic/'report.json'); dp=read(diagnostic/'protocol.json')
            assert dp['diagnostic_sha256']==REVIEWED_DIAGNOSTIC_SHA and dp['training_pin']==PIN
            assert dp['start']==359619 and dp['attempted_trigger']==359620 and dp['stop']==360000
            assert reviewed['status']=='DIAGNOSTIC_360K_COMPLETE_REVIEW_REQUIRED' and reviewed['update']==ORIGIN
            assert reviewed['exact_trigger_replay'] and reviewed['source_unchanged'] and reviewed['stop_reason'] is None
            assert reviewed['continuation_completed_updates']==380 and reviewed['existing_quality_gate'] is None
            assert reviewed['attribution_reconstruction_error']<2e-3 and not reviewed['additional_preclip_over1_updates']
            assert source_protocol['rho']==t.RHO and source_protocol['groups']==list(t.GROUPS)
            assert source_protocol['gradient_clip']==.1 and source_protocol['optimizer_reset'] is False
            for path,digest in dp['source_hashes'].items(): assert sha(Path(path))==digest,path
            for rel,digest in source_protocol['code_hashes'].items(): assert sha(project/rel)==digest,rel
            inputs=[diagnostic/n for n in ('report.json','protocol.json','diagnostic-end.pt','steps.jsonl')]
            input_hashes={str(path):sha(path) for path in inputs}; input_hashes.update(dp['source_hashes'])
            input_hashes[str(old/'reference295k.json')]=sha(old/'reference295k.json')
            diagrows=[json.loads(line) for line in (diagnostic/'steps.jsonl').read_text().splitlines() if line.strip()]
            assert [r['update'] for r in diagrows]==list(range(359621,360001)) and t.finite(diagrows)
            cfg=source_protocol['original_cfg']; manifests=source_protocol['data']
            assert cfg['arm']=='F0' and cfg['seed']==10 and cfg['model']['upscale']==3 and cfg['hr_patch']==192
            assert cfg['effective_batch']==64 and cfg['micro_batch']==16 and cfg['loader_workers']==0
            assert cfg['self_ensemble'] is True and cfg['crop_border']==3 and cfg['test_y_channel'] is True
            protocol=dict(format=FORMAT,origin_update=ORIGIN,original_cfg=cfg,data=manifests,input_hashes=input_hashes,
                native_pin=PIN,native_code_hashes=source_protocol['code_hashes'],controller_sha256=sha(Path(__file__)),
                rho=t.RHO,groups=list(t.GROUPS),gradient_clip=.1,optimizer_reset=False,architecture_changed=False,
                model_mapping_changed=False,stage_limit_not_scheduler_horizon=True,
                guard_policy='Preclip>1: log and capture warning. Original micro-loss/finite/postclip/cap/LR/per-step-probe/quality guards remain; cumulative probe drift also checked.',
                best_scope='360K and later in this run; earlier parent best retained separately')
            fp=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
            if args.resume:
                assert read(out/'protocol.json')==protocol and not (out/'ANOMALY.json').exists()
                state=torch.load(out/'latest.pt',map_location='cpu',weights_only=False); check_state(t,state,fp)
                assert sha(out/'latest.pt')==read(out/f"verification-{state['update']}.json")['file_sha256']['latest.pt']
            else:
                assert not (out/'protocol.json').exists(),'Output already used'
                state=torch.load(diagnostic/'diagnostic-end.pt',map_location='cpu',weights_only=False)
                assert state['format']=='X3-native-update-diagnostic-v1' and state['diagnostic_only'] is True and state['update']==ORIGIN
                assert state['scheduler']['last_epoch']==ORIGIN and state['scheduler']['_last_lr']==[1e-4]
                assert [g['lr'] for g in state['optimizer']['param_groups']]==[1e-4]
                assert dict(state['scheduler']['milestones'])=={200000:1,400000:1,600000:1,800000:1}
                assert state['scheduler']['base_lrs']==[2e-4] and state['scheduler']['gamma']==.5
                assert len(state['optimizer']['state'])==272 and all(int(v['step'])==ORIGIN for v in state['optimizer']['state'].values())
                assert set(state['rng'])=={'python','numpy','torch','cuda'} and t.finite(state['model']) and t.finite(state['optimizer'])
            start=update=state['update']; assert start<args.until_update
            journal_size=sum((old/n).stat().st_size for n in ('steps.jsonl','parameter-updates.jsonl'))
            future=args.until_update-start
            required=int(1.5*(journal_size/(359619-314000)*future+(old/'latest.pt').stat().st_size*(future//1000+3)))+3*1024**3
            print('DISK_BYTES',dict(free=shutil.disk_usage(out).free,estimated_required=required),flush=True)
            assert shutil.disk_usage(out).free>=required,'Insufficient persistent disk'
            status(out,'CHECKING_ORIGINAL_PNG_AND_CACHE_PIXELS')
            paths={}
            for name,rows in manifests.items():
                for row in rows:
                    for side in ('hr','lr'):
                        path=Path(row[side]); assert sha(path)==row[side+'_sha256'],str(path); paths[str(path.resolve())]=path
                print('PASS_PNG_SHA',name,len(rows),flush=True)
            a.trainer.SCALE=3
            data={n:[(Path(r['hr']),Path(r['lr'])) for r in rows] for n,rows in manifests.items()}
            assert {n:len(rows) for n,rows in data.items()}==dict(train=3450,DIV2K_valid=100,Set5=5,Set14=14,B100=100,Urban100=100,Manga109=109)
            cache=Path('/home/featurize/span-f0-x3-rho1e4-runtime/image_cache')
            assert not os.path.lexists(cache) or cache.is_dir(),'Cache is file/broken symlink'
            a.enable_cache(manifests,cache)
            for i,path in enumerate(paths.values(),1):
                assert np.array_equal(io.read(path),io.decode(path)),('CACHE_PIXEL_MISMATCH',str(path))
                if i%250==0: print('CACHE_PIXELS_VERIFIED',i,'/',len(paths),flush=True)
            io.mapped.cache_clear()
            arch,metrics=a.fusion.components(); model=a.fusion.build_model(arch,cfg).cuda().train()
            assert not any(isinstance(m,(torch.nn.modules.batchnorm._BatchNorm,torch.nn.Dropout,torch.nn.Dropout2d,torch.nn.Dropout3d)) for m in model.modules())
            opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=cfg['lr'],betas=tuple(cfg['adam_betas']),eps=cfg['adam_eps'])
            scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,cfg['milestones'],gamma=cfg['gamma'])
            model.load_state_dict(state['model'],strict=True); opt.load_state_dict(copy.deepcopy(state['optimizer'])); scheduler.load_state_dict(state['scheduler'])
            t.equal(model.state_dict(),state['model']); t.equal(opt.state_dict(),state['optimizer']); t.equal(scheduler.state_dict(),state['scheduler'])
            saved_rng=state['rng']
            failure=torch.load(old/'failure.pt',map_location='cpu',weights_only=False)
            fixed=tuple(v.cuda() for v in failure['fixed_probe']); trigger_loss=failure['values']['mean_l1']
            reference_probe=reviewed['frozen_batch']['before']['fixed_probe']
            validation={n:rows for n,rows in data.items() if n!='train'}
            oldhistory=[json.loads(line) for line in (old/'epochs.jsonl').read_text().splitlines() if line.strip()]
            if not args.resume:
                phase='VERIFYING_380_UPDATE_PROMOTION_REPLAY'; status(out,phase)
                start_state=failure['after']
                model.load_state_dict(start_state['model'],strict=True)
                opt.load_state_dict(copy.deepcopy(start_state['optimizer'])); scheduler.load_state_dict(start_state['scheduler']); a.restore(start_state['rng'])
                for expected in diagrows:
                    before_weights=copy.deepcopy(model.state_dict()); pb=a.probe(model,fixed)
                    rb=[]; rs=[]
                    v=a.step(model,opt,scheduler,draw_batches(a,data['train'],rb,rs)); assert not v.get('original_loss_guard')
                    caps=t.apply_cap(model,before_weights,t.RHO,t.GROUPS); pa=a.probe(model,fixed)
                    row={k:x for k,x in v.items() if k not in ('changes','gradients_after_clip')}
                    row.update(update=scheduler.last_epoch,caps=caps,fixed_probe_before=pb,fixed_probe_after=pa,lr=[g['lr'] for g in opt.param_groups])
                    t.equal(row,expected)
                    if expected['update']%50==0: print('PROMOTION_REPLAY_EXACT',expected['update'],'/360000',flush=True)
                t.equal(model.state_dict(),state['model']); t.equal(opt.state_dict(),state['optimizer'])
                t.equal(scheduler.state_dict(),state['scheduler']); t.equal(a.rng(),state['rng'])
                write(out/'promotion-replay.json',dict(status='EXACT_MATCH',updates=380,model=True,adam=True,scheduler=True,rng=True,
                    cached_inputs_equal_original_png_trajectory=True))
                print('PASS_380_UPDATE_REPLAY full model/Adam/scheduler/RNG equal diagnostic360K exactly',flush=True)
                phase='PROMOTING_VERIFIED_360K'; status(out,phase)
                folder=out/'promotion-check'; folder.mkdir()
                observed=a.trainer.evaluate(model,validation,metrics,cfg,folder,360,ORIGIN)
                assert t.finite(observed)
                for n,s in observed.items():
                    for k,v in s.items(): assert abs(v-reviewed['end_metrics'][n][k])<2e-6,(n,k,v,reviewed['end_metrics'][n][k])
                for n,param in model.named_parameters():
                    if param.requires_grad: t.equal(param,state['model'][n])
                t.equal(opt.state_dict(),state['optimizer']); t.equal(scheduler.state_dict(),state['scheduler']); a.restore(saved_rng)
                write(out/'protocol.json',protocol); write(out/'reference360k.json',observed); write(out/'reference295k.json',read(old/'reference295k.json'))
                best=min(oldhistory,key=lambda r:(-r['metrics']['DIV2K_valid']['psnr'],r['update']))
                parent_checkpoint=old/f"epoch{best['update']//1000:05d}_u{best['update']}.pt"
                write(out/'parent-best.json',dict(source_run=str(old),selected=best,checkpoint=str(parent_checkpoint),
                    checkpoint_exists=parent_checkpoint.is_file(),sha256=sha(parent_checkpoint) if parent_checkpoint.is_file() else None))
                history=[dict(update=ORIGIN,metrics=observed)]
                (out/'epochs.jsonl').write_text(json.dumps(history[0])+'\n')
                for n in ('steps.jsonl','parameter-updates.jsonl','warnings.jsonl'): (out/n).touch()
                promoted=snapshot(t,model,opt,scheduler,ORIGIN,fp,history[0])
                for name in ('epoch00360_u360000.pt','latest.pt'): a.trainer.atomic_save(promoted,out/name)
                reloaded=torch.load(out/'latest.pt',map_location='cpu',weights_only=False); check_state(t,reloaded,fp)
                t.equal(promoted,reloaded); receipt(t,out,ORIGIN)
                print('PASS_360K_PROMOTION six-set plain+x8 metrics, trainable model, full Adam/scheduler/RNG and disk roundtrip',flush=True)
                del promoted,reloaded
            else:
                history=t.committed(out/'epochs.jsonl',update,1000,ORIGIN); t.equal(history[-1],state['epoch_record'])
                for name in ('steps.jsonl','parameter-updates.jsonl'): t.committed(out/name,update,1,ORIGIN+1)
                warnings=[json.loads(s) for s in (out/'warnings.jsonl').read_text().splitlines() if s.strip()]
                assert all(r['update']<=update for r in warnings),'Uncommitted warning tail requires review'
                a.restore(saved_rng)
            del failure
            del state
            losses=[]
            with (old/'steps.jsonl').open() as f:
                for line in f:
                    if line.strip():
                        row=json.loads(line)
                        if row['update']>=358620: losses.append(row['mean_l1'])
            losses=(losses+[trigger_loss]+[r['mean_l1'] for r in diagrows])[-1000:]
            if args.resume: losses=(losses+[r['mean_l1'] for r in t.committed(out/'steps.jsonl',update,1,ORIGIN+1)])[-1000:]
            ref=read(out/'reference295k.json'); reason=t.quality_stop(history,ref); scores(history)
            phase=f'TRAINING_{start}_TO_{args.until_update}'; status(out,phase)
            warning_count=sum(1 for s in (out/'warnings.jsonl').read_text().splitlines() if s.strip())
            last_capture=-1000; largest_capture=0.; previous=None
            with (out/'steps.jsonl').open('a',buffering=1) as steps,(out/'parameter-updates.jsonl').open('a',buffering=1) as updates,(out/'warnings.jsonl').open('a',buffering=1) as warnings:
                while update<args.until_update and reason is None:
                    before=a.snapshot(model,opt,scheduler,update,a.rng()); pb=a.probe(model,fixed)
                    batches=[]; samples_log=[]; value=None; caps=[]; lr_used=[g['lr'] for g in opt.param_groups]
                    try:
                        value=a.step(model,opt,scheduler,draw_batches(a,data['train'],batches,samples_log)); assert not value.get('original_loss_guard'),value
                        caps=t.apply_cap(model,before['model'],t.RHO,t.GROUPS); pa=a.probe(model,fixed)
                        warning=functional_guard(t,value,caps,pb,pa,reference_probe,losses,[g['lr'] for g in opt.param_groups],update+1)
                        assert scheduler.last_epoch==update+1 and all(torch.isfinite(p).all() for p in model.parameters())
                    except Exception as error:
                        a.trainer.atomic_save(dict(before=before,after=a.snapshot(model,opt,scheduler,scheduler.last_epoch,a.rng()),previous=previous,
                            batches=batches,samples=samples_log,fixed_probe=fixed,values=value,caps=caps,attempted_update=update+1,diagnostic_only=True),out/'failure.pt')
                        write(out/'ANOMALY.json',dict(attempted_update=update+1,error=repr(error),action='Stop and retain full states; no rescue, rollback or LR change'))
                        raise
                    update+=1
                    row={k:v for k,v in value.items() if k not in ('gradients_after_clip','changes')}
                    row.update(update=update,lr_used=lr_used,lr_after=[g['lr'] for g in opt.param_groups],fixed_probe_before=pb,fixed_probe_after=pa,caps=caps,preclip_warning=warning)
                    if warning:
                        warning_count+=1; capture=None; norm=value['gradient_norm_before_clip']
                        if update-last_capture>=1000 or norm>2*largest_capture:
                            assert shutil.disk_usage(out).free>1024**3,'Insufficient disk for warning snapshot'
                            capture=f'gradient-warning-{update}.pt'
                            a.trainer.atomic_save(dict(before=before,after=a.snapshot(model,opt,scheduler,update,a.rng()),batches=batches,samples=samples_log,
                                fixed_probe=fixed,values=value,caps=caps,attempted_update=update,diagnostic_only=True),out/capture)
                            last_capture=update; largest_capture=max(largest_capture,norm)
                        warnings.write(json.dumps(dict(**row,capture=capture),allow_nan=False)+'\n')
                        print('GRADIENT_WARNING_FUNCTIONAL_CHECKS_PASSED',update,norm,'capture',capture,flush=True)
                    steps.write(json.dumps(row,allow_nan=False)+'\n')
                    updates.write(json.dumps(dict(update=update,parameters=t.full_updates(model,before['model'],value['changes'],caps)),allow_nan=False)+'\n')
                    losses=(losses+[row['mean_l1']])[-1000:]; previous=dict(before=before,batches=batches,samples=samples_log,update=update)
                    if update==start+1 or update%100==0: print('GUARDED_RHO1E4',update,'/',args.until_update,json.dumps(row),flush=True)
                    del value
                    if update%1000==0:
                        observed=a.trainer.evaluate(model,validation,metrics,cfg,out,update//1000,update)
                        assert t.finite(observed) and t.finite(opt.state_dict())
                        record=dict(update=update,metrics=observed); history.append(record)
                        saved=snapshot(t,model,opt,scheduler,update,fp,record)
                        a.trainer.atomic_save(saved,out/f'epoch{update//1000:05d}_u{update}.pt')
                        with (out/'epochs.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
                        a.trainer.atomic_save(saved,out/'latest.pt'); del saved
                        reason=t.quality_stop(history,ref); write(out/f'gate-{update}.json',dict(update=update,stop=reason))
                        receipt(t,out,update); scores(history); print('QUALITY_GATE',update,json.dumps(reason),flush=True)
            final='STOPPED_QUALITY_REVIEW_REQUIRED' if reason else f'COMPLETE_{args.until_update//1000}K_FUNCTIONAL_REVIEW_REQUIRED_NO_SHUTDOWN'
            phase='FINAL_CPU_ARTIFACT_AUDIT'; status(out,phase)
            verified=audit_output(t,out,fp,update)
            selected=min(history,key=lambda r:(-r['metrics']['DIV2K_valid']['psnr'],r['update']))
            source_unchanged=all(sha(Path(path))==digest for path,digest in input_hashes.items()); assert source_unchanged
            result.update(status=final,update=update,stop_reason=reason,selected_update=selected['update'],selected_metrics=selected['metrics'],
                fixed_end_metrics=history[-1]['metrics'],preclip_warning_count=warning_count,source_unchanged=True,
                final_audit=verified,
                scope='Full-state continuation. Warning policy changed; optimizer math, model and LR unchanged. New best history starts360K; parent best separate. No future stability guarantee.')
            write(out/'report.json',result); status(out,final); print('FINAL_REPORT',json.dumps(result),flush=True)
    except Exception as error:
        result.update(status='FAILED_REVIEW_REQUIRED_NO_SHUTDOWN',phase=phase,error=repr(error))
        write(out/'report.json',result); status(out,result['status']); raise


if __name__=='__main__': main()
