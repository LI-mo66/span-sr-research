"""Read-only400K acceptance and trend collection; no data decoding/GPU/training."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import heapq
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

sys.dont_write_bytecode = True
NAMES = ('DIV2K_valid','Set5','Set14','B100','Urban100','Manga109')
LABELS = tuple(n+s for n in NAMES for s in ('','_x8'))


def emit(label, value):
    print(label,json.dumps(value,ensure_ascii=False,allow_nan=False),flush=True)


def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        for number,line in enumerate(f,1):
            if line.strip():
                try: yield json.loads(line)
                except json.JSONDecodeError as error: raise ValueError(f'{path.name} line{number}: {error}') from error


def finite(value):
    if isinstance(value,dict): return all(finite(v) for v in value.values())
    if isinstance(value,(list,tuple)): return all(finite(v) for v in value)
    return math.isfinite(value) if isinstance(value,float) else True


def step_summary(path, expected_lr, start=360000, end=400000):
    return summarize_step_records(rows(path),expected_lr,start,end)


def summarize_step_records(records, expected_lr, start, end):
    used=Counter(); after=Counter(); bins=defaultdict(lambda:dict(count=0,loss_sum=0.,clipped=0,warnings=0,max_loss=(0.,0),max_grad=(0.,0)))
    caps={n:dict(count=0,active=0,scale_sum=0.,min_scale=1.) for n in ('conv_1','block_1')}
    warnings=[]; worst=[]; boundaries={}; expected=start+1; postmax=0.
    boundary_updates={start+1,end}
    for milestone in (200000,400000,600000,800000): boundary_updates.update((milestone-1,milestone,milestone+1))
    for row in records:
        u=row['update']; assert u==expected and finite(row),(expected,u); expected+=1
        assert row['lr_used']==[expected_lr(u-1)] and row['lr_after']==[expected_lr(u)]
        assert len(row['micro_losses'])==4 and max(row['micro_losses'])<=1.
        assert 0<=row['gradient_norm_after_clip']<=.1+5e-6
        pre=row['gradient_norm_before_clip']; assert pre>=0
        assert row['preclip_warning']==(pre>1.) and row['clip_applied']==(pre>.1)
        if row['preclip_warning']: warnings.append(u)
        used[str(row['lr_used'])]+=1; after[str(row['lr_after'])]+=1
        if u in boundary_updates: boundaries[u]={k:row[k] for k in ('lr_used','lr_after','mean_l1')}
        postmax=max(postmax,row['gradient_norm_after_clip'])
        b=bins[(u-1)//1000*1000+1]; b['count']+=1; b['loss_sum']+=row['mean_l1']
        b['clipped']+=int(row['clip_applied']); b['warnings']+=int(row['preclip_warning'])
        b['max_loss']=max(b['max_loss'],(row['mean_l1'],u)); b['max_grad']=max(b['max_grad'],(pre,u))
        heapq.heappush(worst,(pre,u,row['mean_l1'],row['fixed_probe_before'],row['fixed_probe_after']))
        if len(worst)>8: heapq.heappop(worst)
        assert [c['group'] for c in row['caps']]==list(caps)
        for c in row['caps']:
            assert c['rho']==1e-4 and 0<c['scale']<=1.
            assert c['applied_delta_norm']<=c['parameter_norm']*1e-4*(1+1e-3)+1e-6
            v=caps[c['group']]; v['count']+=1; v['active']+=int(c['cap_active'])
            v['scale_sum']+=c['scale']; v['min_scale']=min(v['min_scale'],c['scale'])
    assert expected==end+1,(expected,end+1)
    return dict(count=end-start,lr_used=dict(used),lr_after=dict(after),boundaries=boundaries,max_postclip=postmax,
        warning_updates=warnings,top_preclip=sorted(worst,reverse=True),bins=dict(bins),caps=caps)


def metric_summary(history,start=360000,end=400000):
    assert [r['update'] for r in history]==list(range(start,end+1,1000))
    assert all(set(r['metrics'])==set(LABELS) and finite(r['metrics']) and all(
        all(k in s and isinstance(s[k],(int,float)) and not isinstance(s[k],bool) for k in ('psnr','ssim'))
        for s in r['metrics'].values()) for r in history)
    return min(history,key=lambda r:(-r['metrics']['DIV2K_valid']['psnr'],r['update']))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--project',type=Path,required=True)
    project=p.parse_args().project.resolve()
    run=project/'runs/F0-X3-RHO1E4-FUNCTIONAL-U400K-01'
    stage=project/'logs/f0_x3_rho1e4/FEAT-X3-FUNCTIONAL-360K-400K-04'
    watcher=stage/'auto-release400-01'
    emit('TIME_UTC',datetime.now(timezone.utc).isoformat()); emit('RUN',str(run))
    print('\n===== 1. 完成、异常及自动关机记录 =====',flush=True)
    for path in (run/'status.txt',run/'ANOMALY.json',watcher/'watch-status.json',watcher/'release-result.json'):
        print(str(path),flush=True); print(path.read_text(encoding='utf-8-sig') if path.is_file() else '未发现',flush=True)
    report=read(run/'report.json')
    emit('TRAINING_REPORT',{k:v for k,v in report.items() if k not in ('selected_metrics','fixed_end_metrics')})
    if (watcher/'persistent-verification.json').is_file():
        r=read(watcher/'persistent-verification.json')
        emit('PRE_RELEASE_VERIFICATION',dict(status=r['status'],audit=r['audit'],file_count=len(r['files']),
            selected_checkpoint=r['selected_checkpoint'],selected_sha256=r['selected_sha256']))
    print('\n===== 2. 控制器、协议与完整产物CPU验收 =====',flush=True)
    protocol=read(run/'protocol.json'); controller=stage/'guarded360.py'
    assert sha(controller)==protocol['controller_sha256'],'Controller provenance mismatch'
    spec=importlib.util.spec_from_file_location('read_only_400k_controller',controller)
    g=importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    t=g.native(project)
    import torch
    torch.set_num_threads(1)
    fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    audit_ok=True
    try:
        audit=g.audit_output(t,run,fingerprint,400000)
        assert report['status']=='COMPLETE_400K_FUNCTIONAL_REVIEW_REQUIRED_NO_SHUTDOWN' and report['update']==400000
        assert report['stop_reason'] is None and report['source_unchanged'] is True and not (run/'ANOMALY.json').exists()
        assert audit==report['final_audit']
        for rel,digest in protocol['native_code_hashes'].items(): assert sha(project/rel)==digest,rel
        for path,digest in protocol['input_hashes'].items(): assert sha(Path(path))==digest,path
        emit('CPU_ACCEPTANCE',dict(status='PASS',**audit))
    except Exception as error:
        audit_ok=False; emit('CPU_ACCEPTANCE',dict(status='FAILED',error=repr(error)))
    emit('SOURCE_HEAD',subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip())
    emit('SOURCE_DIRTY',subprocess.check_output(['git','status','--porcelain'],cwd=project,text=True).strip())
    emit('TRAINING_SETTINGS',dict(scale=protocol['original_cfg']['model']['upscale'],seed=protocol['original_cfg']['seed'],
        patch=protocol['original_cfg']['hr_patch'],micro_batch=protocol['original_cfg']['micro_batch'],
        effective_batch=protocol['original_cfg']['effective_batch'],rho=protocol['rho'],groups=protocol['groups'],
        clip=protocol['gradient_clip'],optimizer_reset=protocol['optimizer_reset'],guard_policy=protocol['guard_policy']))
    print('\n===== 3. 400K完整断点 =====',flush=True)
    saved=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
    steps=[int(v['step']) for v in saved['optimizer']['state'].values()]
    emit('CHECKPOINT',dict(format=saved['format'],fingerprint=saved['fingerprint'],update=saved['update'],epoch=saved['epoch'],
        optimizer_lr=[v['lr'] for v in saved['optimizer']['param_groups']],scheduler=saved['scheduler'],
        Adam_entries=len(steps),Adam_step_range=[min(steps),max(steps)] if steps else [],rng_fields=sorted(saved['rng']),
        model_and_Adam_finite=t.finite(saved['model']) and t.finite(saved['optimizer'])))
    print('400000步使用1e-4；完成后断点保存5e-5，供400001步开始使用。',flush=True)
    print('\n===== 4. 40000步损失、裁剪、告警和约束 =====',flush=True)
    summary=step_summary(run/'steps.jsonl',t.expected_lr)
    emit('STEP_TOTALS',{k:v for k,v in summary.items() if k not in ('bins','caps','warning_updates')})
    print('区间 步数 平均L1 最大L1@步数 最大裁剪前范数@步数 裁剪比例 预警数',flush=True)
    for first,b in sorted(summary['bins'].items()):
        print(f'{first}-{first+999}',b['count'],f"{b['loss_sum']/b['count']:.8f}",b['max_loss'],b['max_grad'],
            f"{b['clipped']/b['count']:.2%}",b['warnings'],flush=True)
    for name,c in summary['caps'].items():
        emit('CAP_SUMMARY',dict(group=name,count=c['count'],active=c['active'],active_fraction=c['active']/c['count'],
            mean_scale=c['scale_sum']/c['count'],min_scale=c['min_scale'],bounds='PASS'))
    warning_rows=list(rows(run/'warnings.jsonl'))
    assert [r['update'] for r in warning_rows]==summary['warning_updates']
    assert len(warning_rows)==report['preclip_warning_count']
    emit('WARNINGS',dict(count=len(warning_rows),first_updates=summary['warning_updates'][:20],
        last_updates=summary['warning_updates'][-20:],full_journal=str(run/'warnings.jsonl')))
    if len(warning_rows)<=20: displayed=warning_rows
    else:
        candidates=warning_rows[:3]+warning_rows[-3:]+sorted(warning_rows,key=lambda r:r['gradient_norm_before_clip'],reverse=True)[:12]
        displayed=sorted({r['update']:r for r in candidates}.values(),key=lambda r:r['update'])
        emit('WARNING_DETAIL_SCOPE',dict(displayed=len(displayed),total=len(warning_rows),selection='first3,last3,top12preclip; complete counts and1K bins above'))
    for r in warning_rows:
        capture=r.get('capture')
        if capture: assert (run/capture).is_file() and (run/capture).resolve().is_relative_to(run.resolve())
    for r in displayed:
        capture=r.get('capture'); exists=(run/capture).is_file() if capture else None
        emit('WARNING_DETAIL',dict(update=r['update'],mean_l1=r['mean_l1'],preclip=r['gradient_norm_before_clip'],
            postclip=r['gradient_norm_after_clip'],probe_before=r['fixed_probe_before'],probe_after=r['fixed_probe_after'],
            capture=capture,capture_exists=exists))
    print('\n===== 5. 评测完整性、同一权重及父阶段最佳 =====',flush=True)
    history=list(rows(run/'epochs.jsonl')); selected=metric_summary(history)
    assert selected['update']==report['selected_update'] and selected['metrics']==report['selected_metrics']
    assert history[-1]['metrics']==report['fixed_end_metrics'] and saved['epoch_record']==history[-1]
    print('评测41次完整；新阶段普通DIV统一所选步数',selected['update'],flush=True)
    parent=read(run/'parent-best.json'); oldbest=parent['selected']
    combined=min([oldbest,*history],key=lambda r:(-r['metrics']['DIV2K_valid']['psnr'],r['update']))
    emit('PARENT_BEST',dict(update=oldbest['update'],checkpoint=parent['checkpoint'],
        exists_now=Path(parent['checkpoint']).is_file(),archived_sha256=parent.get('sha256')))
    combined_path=(Path(parent['checkpoint']) if combined is oldbest else run/f"epoch{combined['update']//1000:05d}_u{combined['update']}.pt")
    emit('UNIFIED_COMBINED_BEST',dict(update=combined['update'],checkpoint=str(combined_path),exists=combined_path.is_file(),
        metrics=combined['metrics'],scope='Parent archived best plus all360K-400K weights, ordinaryDIV selection; not per-test cherry-picking.'))
    print('集合 360K_PSNR 新阶段所选PSNR 新阶段所选SSIM 400K_PSNR 400K_SSIM Δ400K_vs360K',flush=True)
    for name in LABELS:
        base=history[0]['metrics'][name]; best=selected['metrics'][name]; end=history[-1]['metrics'][name]
        print(name,f"{base['psnr']:.8f}",f"{best['psnr']:.8f}",f"{best['ssim']:.8f}",
            f"{end['psnr']:.8f}",f"{end['ssim']:.8f}",f"{end['psnr']-base['psnr']:+.8f}",flush=True)
    print('\n===== 6. 四个10K窗口均值 =====',flush=True)
    windows=[(361000,370000),(371000,380000),(381000,390000),(391000,400000)]
    parts=[[r for r in history if lo<=r['update']<=hi] for lo,hi in windows]
    assert all(len(part)==10 for part in parts)
    print('集合 361-370K 371-380K 381-390K 391-400K 最后两窗差',flush=True)
    for name in LABELS:
        values=[mean(r['metrics'][name]['psnr'] for r in part) for part in parts]
        print(name,*(f'{v:.8f}' for v in values),f'{values[-1]-values[-2]:+.8f}',flush=True)
    print('\n===== 7. 每1K验证与六集合x8 PSNR =====',flush=True)
    print('步数 DIV_plain DIV_x8 Set5_x8 Set14_x8 B100_x8 Urban_x8 Manga_x8',flush=True)
    for r in history:
        print(r['update'],*(f"{r['metrics'][n]['psnr']:.8f}" for n in ('DIV2K_valid',*(name+'_x8' for name in NAMES))),flush=True)
    missing=[]; stopped=[]
    for u in range(361000,400001,1000):
        path=run/f'gate-{u}.json'
        if not path.is_file(): missing.append(u)
        elif read(path)['stop'] is not None: stopped.append(read(path))
    emit('QUALITY_GATES',dict(expected=40,missing=missing,stops=stopped))
    if missing or stopped: audit_ok=False
    print('\n===== 8. 下阶段数据可用性，仅检查路径 =====',flush=True)
    for name,records in protocol['data'].items():
        emit('ORIGINAL_PATHS',dict(dataset=name,total=len(records),
            missing_hr=sum(not Path(r['hr']).is_file() for r in records),
            missing_lr=sum(not Path(r['lr']).is_file() for r in records)))
    cache=Path('/home/featurize/span-f0-x3-rho1e4-runtime/image_cache')
    emit('CACHE_PATH',dict(path=str(cache),exists=os.path.lexists(cache),is_directory=cache.is_dir()))
    print('数据/缓存可能随实例归还消失；不影响对持久化结果的验收。继续训练前需另行恢复并验证。',flush=True)
    print('\n===== 最终检查状态 =====',flush=True)
    emit('ARTIFACT_ACCEPTANCE',dict(passed=audit_ok,scope='Artifact/numerical audit only; metric trends still require review before continuation.'))
    print('只读CPU检查结束；未使用GPU、解码数据、修改训练产物、启动训练或关机。',flush=True)


if __name__=='__main__':
    try: main()
    except Exception as error:
        emit('CPU_COLLECTION_FAILED',dict(error=repr(error),action='Keep artifacts; do not start continuation from this report.'))
        raise
