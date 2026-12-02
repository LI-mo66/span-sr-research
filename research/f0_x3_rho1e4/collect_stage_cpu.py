"""Read-only stage acceptance, losses, warnings and same-weight plain/x8 trends."""
from collections import defaultdict
import argparse
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

sys.dont_write_bytecode=True
import collect400_cpu as c


def stage_windows(history,start,end):
    assert start>=360000 and end>start and (end-start)%10000==0
    parts=[]
    for first in range(start+1000,end+1,10000):
        last=first+9000; part=[r for r in history if first<=r['update']<=last]
        assert len(part)==10,(first,last,len(part)); parts.append((first,last,part))
    return parts


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--stage-start',type=int,required=True)
    p.add_argument('--until-update',type=int,required=True)
    args=p.parse_args(); project=args.project.resolve(); stage=args.stage.resolve(); start=args.stage_start; end=args.until_update
    assert stage.is_relative_to(project/'logs') and start>=360000 and end>start and (end-start)%10000==0
    run=project/'runs/F0-X3-RHO1E4-FUNCTIONAL-U400K-01'; watcher=stage/f'auto-release{end//1000}-01'
    c.emit('RUN',str(run)); c.emit('CHECK_SCOPE',dict(origin=360000,stage_start=start,target=end))
    print('\n===== 1. 完成状态、异常、自动关机 =====',flush=True)
    for path in (run/'status.txt',run/'ANOMALY.json',watcher/'watch-status.json',watcher/'release-result.json'):
        print(path,flush=True); print(path.read_text(encoding='utf-8-sig') if path.is_file() else '未发现',flush=True)
    report=c.read(run/'report.json'); protocol=c.read(run/'protocol.json')
    c.emit('TRAINING_REPORT',{k:v for k,v in report.items() if k not in ('selected_metrics','fixed_end_metrics')})
    if (watcher/'persistent-verification.json').is_file():
        r=c.read(watcher/'persistent-verification.json')
        c.emit('PRE_RELEASE_VERIFICATION',dict(status=r['status'],audit=r['audit'],file_count=len(r['files']),
            selected_checkpoint=r['selected_checkpoint'],selected_sha256=r['selected_sha256']))
    print('\n===== 2. 完整产物CPU验收 =====',flush=True)
    controller=stage/'guarded360.py'; assert c.sha(controller)==protocol['controller_sha256']
    spec=importlib.util.spec_from_file_location('read_only_stage_controller',controller)
    g=importlib.util.module_from_spec(spec); spec.loader.exec_module(g); t=g.native(project)
    import torch
    torch.set_num_threads(1)
    c.emit('CPU_ENVIRONMENT',dict(python=sys.version.split()[0],torch=str(torch.__version__),cuda_build=torch.version.cuda))
    fingerprint=g.hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    accepted=True
    try:
        audit=g.audit_output(t,run,fingerprint,end)
        assert report['status']==f'COMPLETE_{end//1000}K_FUNCTIONAL_REVIEW_REQUIRED_NO_SHUTDOWN'
        assert report['update']==end and report['stop_reason'] is None and report['source_unchanged'] is True
        assert not (run/'ANOMALY.json').exists() and audit==report['final_audit']
        for name,digest in protocol['native_code_hashes'].items(): assert c.sha(project/name)==digest,name
        for name,digest in protocol['input_hashes'].items(): assert c.sha(Path(name))==digest,name
        c.emit('CPU_ACCEPTANCE',dict(status='PASS',**audit))
    except Exception as error:
        accepted=False; c.emit('CPU_ACCEPTANCE',dict(status='FAILED',error=repr(error)))
    c.emit('SOURCE_HEAD',subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip())
    c.emit('SOURCE_DIRTY',subprocess.check_output(['git','status','--porcelain'],cwd=project,text=True).strip())
    c.emit('TRAINING_SETTINGS',dict(scale=protocol['original_cfg']['model']['upscale'],seed=protocol['original_cfg']['seed'],
        HR_patch=protocol['original_cfg']['hr_patch'],micro_batch=protocol['original_cfg']['micro_batch'],
        effective_batch=protocol['original_cfg']['effective_batch'],rho=protocol['rho'],groups=protocol['groups'],
        clip=protocol['gradient_clip'],optimizer_reset=protocol['optimizer_reset'],guard_policy=protocol['guard_policy']))
    saved=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
    adam_steps=[int(v['step']) for v in saved['optimizer']['state'].values()]
    assert adam_steps and all(v==end for v in adam_steps)
    c.emit('CHECKPOINT',dict(format=saved['format'],fingerprint=saved['fingerprint'],update=saved['update'],epoch=saved['epoch'],
        optimizer_lr=[p['lr'] for p in saved['optimizer']['param_groups']],scheduler=saved['scheduler'],
        Adam_entries=len(adam_steps),Adam_step_range=[min(adam_steps),max(adam_steps)],rng_fields=sorted(saved['rng']),
        model_and_Adam_finite=t.finite(saved['model']) and t.finite(saved['optimizer'])))
    c.emit('NEXT_PLANNED_LR',dict(next_update=end+1,lr=t.expected_lr(end),
        next_milestone=next((u for u in (200000,400000,600000,800000) if u>end),None)))
    print('\n===== 3. 全程与本阶段更新、裁剪、预警及约束 =====',flush=True)
    total=c.step_summary(run/'steps.jsonl',t.expected_lr,start=360000,end=end)
    current=c.summarize_step_records((r for r in c.rows(run/'steps.jsonl') if start<r['update']<=end),t.expected_lr,start,end)
    for label,s in (('FULL_SINCE_360K',total),('CURRENT_STAGE',current)):
        c.emit(label,{k:v for k,v in s.items() if k not in ('bins','caps','warning_updates')})
        c.emit(label+'_WARNING_COUNTS',dict(count=len(s['warning_updates']),first=s['warning_updates'][:20],last=s['warning_updates'][-20:]))
        for name,v in s['caps'].items():
            c.emit(label+'_CAPS',dict(group=name,count=v['count'],active_fraction=v['active']/v['count'],
                mean_scale=v['scale_sum']/v['count'],min_scale=v['min_scale'],bounds='PASS'))
    bins=defaultdict(lambda:dict(count=0,loss_sum=0.,clipped=0,warnings=0,max_loss=(0.,0),max_grad=(0.,0)))
    for first,b in current['bins'].items():
        key=(first-1)//10000*10000+1; target=bins[key]
        for name in ('count','loss_sum','clipped','warnings'): target[name]+=b[name]
        target['max_loss']=max(target['max_loss'],b['max_loss']); target['max_grad']=max(target['max_grad'],b['max_grad'])
    print('每10K区间 步数 平均L1 最大L1@步数 最大裁剪前范数@步数 裁剪比例 预警数',flush=True)
    for first,b in sorted(bins.items()):
        print(f'{first}-{first+9999}',b['count'],f"{b['loss_sum']/b['count']:.8f}",b['max_loss'],b['max_grad'],
            f"{b['clipped']/b['count']:.2%}",b['warnings'],flush=True)
    warning_rows=list(c.rows(run/'warnings.jsonl'))
    assert [r['update'] for r in warning_rows]==total['warning_updates'] and len(warning_rows)==report['preclip_warning_count']
    for r in warning_rows:
        if r.get('capture'): assert (run/r['capture']).is_file() and (run/r['capture']).resolve().is_relative_to(run.resolve())
    focused=[r for r in warning_rows if r['update']>start]
    chosen=focused if len(focused)<=20 else sorted({r['update']:r for r in (focused[:3]+focused[-3:]+sorted(focused,key=lambda r:r['gradient_norm_before_clip'],reverse=True)[:12])}.values(),key=lambda r:r['update'])
    c.emit('STAGE_WARNINGS',dict(total=len(focused),displayed=len(chosen),full_journal=str(run/'warnings.jsonl')))
    for r in chosen:
        c.emit('WARNING_DETAIL',{k:r.get(k) for k in ('update','mean_l1','gradient_norm_before_clip','gradient_norm_after_clip',
            'fixed_probe_before','fixed_probe_after','capture')})
    print('\n===== 4. 普通DIV统一所选权重及同权重普通/x8结果 =====',flush=True)
    history=list(c.rows(run/'epochs.jsonl')); selected=c.metric_summary(history,start=360000,end=end)
    assert selected['update']==report['selected_update'] and selected['metrics']==report['selected_metrics']
    assert saved['epoch_record']==history[-1] and report['fixed_end_metrics']==history[-1]['metrics']
    by_update={r['update']:r for r in history}; oldbest=min((r for r in history if r['update']<=start),
        key=lambda r:(-r['metrics']['DIV2K_valid']['psnr'],r['update']))
    parent=c.read(run/'parent-best.json')['selected']
    combined=min([parent,*history],key=lambda r:(-r['metrics']['DIV2K_valid']['psnr'],r['update']))
    selected_file=run/f"epoch{selected['update']//1000:05d}_u{selected['update']}.pt"
    c.emit('SELECTION',dict(previous_best_update=oldbest['update'],selected_update=selected['update'],
        combined_with_parent_update=combined['update'],selected_checkpoint=str(selected_file),
        exists=selected_file.is_file(),selected_sha256=c.sha(selected_file),
        scope='OrdinaryDIV selection; same weight across all datasets and plain/x8.'))
    c.emit('SELECTED_METRICS',selected['metrics'])
    print('集合 旧阶段最佳PSNR 现所选PSNR 现所选SSIM Δ所选 末点PSNR 末点SSIM Δ末点_vs阶段起点',flush=True)
    for name in c.LABELS:
        old=oldbest['metrics'][name]; best=selected['metrics'][name]; last=history[-1]['metrics'][name]; base=by_update[start]['metrics'][name]
        print(name,f"{old['psnr']:.8f}",f"{best['psnr']:.8f}",f"{best['ssim']:.8f}",f"{best['psnr']-old['psnr']:+.8f}",
            f"{last['psnr']:.8f}",f"{last['ssim']:.8f}",f"{last['psnr']-base['psnr']:+.8f}",flush=True)
    print('\n===== 5. 本阶段各10K窗口PSNR均值 =====',flush=True)
    windows=stage_windows(history,start,end)
    print('集合',*(f'{lo//1000}-{hi//1000}K' for lo,hi,_ in windows),'最后两窗差',flush=True)
    for name in c.LABELS:
        values=[mean(r['metrics'][name]['psnr'] for r in part) for _,_,part in windows]
        print(name,*(f'{v:.8f}' for v in values),f'{values[-1]-values[-2]:+.8f}' if len(values)>1 else '不足两窗',flush=True)
    print('\n===== 6. 本阶段每1K六集合x8 PSNR =====',flush=True)
    print('步数 DIV_plain DIV_x8 Set5_x8 Set14_x8 B100_x8 Urban_x8 Manga_x8',flush=True)
    for row in history:
        if row['update']>=start:
            print(row['update'],*(f"{row['metrics'][n]['psnr']:.8f}" for n in ('DIV2K_valid',*(name+'_x8' for name in c.NAMES))),flush=True)
    missing=[]; stopped=[]
    for u in range(361000,end+1,1000):
        path=run/f'gate-{u}.json'
        if not path.is_file(): missing.append(u)
        elif c.read(path)['stop'] is not None: stopped.append(c.read(path))
    c.emit('QUALITY_GATES',dict(expected=(end-360000)//1000,missing=missing,stops=stopped))
    if missing or stopped: accepted=False
    print('\n===== 7. 后续续训资源路径可用性，不解码数据 =====',flush=True)
    for name,records in protocol['data'].items():
        c.emit('ORIGINAL_PATHS',dict(dataset=name,total=len(records),missing_hr=sum(not Path(r['hr']).is_file() for r in records),
            missing_lr=sum(not Path(r['lr']).is_file() for r in records)))
    cache=Path('/home/featurize/span-f0-x3-rho1e4-runtime/image_cache')
    c.emit('CACHE_PATH',dict(path=str(cache),exists=os.path.lexists(cache),is_directory=cache.is_dir()))
    c.emit('ARTIFACT_ACCEPTANCE',dict(passed=accepted,scope='Artifact/numerical audit; review metric trends separately before the next50K.'))
    print('只读CPU检查结束；未使用GPU、解码PNG、改写训练产物、启动训练或关机。',flush=True)


if __name__=='__main__':
    try: main()
    except Exception as error:
        c.emit('CPU_COLLECTION_FAILED',dict(error=repr(error),action='Keep artifacts; do not continue from an unaccepted report.'))
        raise
