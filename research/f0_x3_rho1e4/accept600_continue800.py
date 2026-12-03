"""CPU acceptance of600K, then unchanged full-state resume to800K; no shutdown."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import time

import collect400_cpu as c
import queue600_no_shutdown as q

DROP_LIMIT = .20  # Conservative engineering stop/review threshold, not significance.


def quality_review(history):
    selected = c.metric_summary(history, start=360000, end=600000)
    by_update = {r['update']: r for r in history}
    windows = [(541000,550000),(581000,590000),(591000,600000)]
    parts = [[r for r in history if lo <= r['update'] <= hi] for lo,hi in windows]
    assert all(len(rows) == 10 for rows in parts)
    table, stops = {}, []
    for name in c.LABELS:
        averages = [mean(r['metrics'][name]['psnr'] for r in rows) for rows in parts]
        final = by_update[600000]['metrics'][name]
        base = by_update[550000]['metrics'][name]
        deltas = dict(last10_vs_550k_window=averages[2]-averages[0],
            last10_vs_previous10=averages[2]-averages[1],fixed600k_vs550k=final['psnr']-base['psnr'])
        table[name] = dict(selected=selected['metrics'][name],fixed600k=final,
            mean541_550=averages[0],mean581_590=averages[1],mean591_600=averages[2],**deltas)
        for key,value in deltas.items():
            if value < -DROP_LIMIT:
                stops.append(dict(dataset=name,comparison=key,delta_psnr=value))
    return dict(selected_update=selected['update'],table=table,stops=stops,
        rule='Review instead of auto-continuing if any listed plain/x8 comparison drops more than0.20dB; engineering screen only')


def check_adam(state, t, g, fp):
    g.check_state(t,state,fp)
    assert state['update'] == 600000 and state['epoch'] == 600
    assert state['scheduler']['_last_lr'] == [2.5e-5]
    assert len(state['optimizer']['state']) == 272
    assert all(int(v['step']) == 600000 for v in state['optimizer']['state'].values())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--stage',type=Path,required=True)
    args = p.parse_args()
    project,stage = args.project.resolve(),args.stage.resolve()
    assert stage.is_relative_to(project/'logs')
    run = project/'runs/F0-X3-RHO1E4-FUNCTIONAL-U400K-01'
    previous = project/'logs/f0_x3_rho1e4/FEAT-X3-FUNCTIONAL-550K-600K-07'
    tools = Path(__file__).resolve().parent
    g = q.load('accept600_controller',tools/'guarded360.py')
    w = q.load('accept600_report_helpers',tools/'watch_functional_release.py')
    overlay = q.load('accept600_streaming',tools/'resume_streaming.py')
    stage.mkdir(parents=True,exist_ok=True)
    phase = 'CHECKING_600K_CPU_NO_TRAINING_YET'
    def mark(value):
        nonlocal phase
        phase=value; g.status(stage,value)
    try:
        import fcntl
        with (stage/'queue.lock').open('a') as unique:
            fcntl.flock(unique.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert not (stage/'continuation-started.json').exists(),'Continuation already submitted; do not repeat'
            mark(phase)
            while q.cancel_watchers(project,run):
                print('WAITING_FOR_CANCELLED_WATCHERS; trainer is not signalled',flush=True)
                time.sleep(5)
            assert not w.active(run),'Trainer still active; no concurrent audit/resume'
            lockpath=Path('/home/featurize/span-x4-runtime/logs/server-gpu.lock')
            lockpath.parent.mkdir(parents=True,exist_ok=True)
            with lockpath.open('a') as held:
                fcntl.flock(held.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                assert not w.active(run)
                assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU busy; no changes to other jobs'
                assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()==g.PIN
                assert not subprocess.check_output(['git','status','--porcelain'],cwd=project,text=True).strip()
                protocol=g.read(run/'protocol.json')
                fp=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
                assert fp==q.FP
                assert g.sha(tools/'guarded360.py')==protocol['controller_sha256']==overlay.CONTROLLER_SHA
                execution=g.read(previous/'execution-overlay.json')
                assert execution['overlay_sha256']==g.sha(tools/'resume_streaming.py')
                assert execution['controller_sha256']==protocol['controller_sha256']
                report=q.check_report(w,run,600000)
                import torch
                torch.set_num_threads(1)
                assert torch.__version__=='2.2.2+cu121',str(torch.__version__)
                t=g.native(project)
                print('CPU_AUDIT: full600K state, receipt SHA and streaming240000 updates; large journals may take several minutes',flush=True)
                audit=g.audit_output(t,run,fp,600000)
                assert audit==report['final_audit']
                saved=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
                check_adam(saved,t,g,fp)
                for rel,digest in protocol['native_code_hashes'].items(): assert g.sha(project/rel)==digest,rel
                for path,digest in protocol['input_hashes'].items(): assert g.sha(Path(path))==digest,path
                history=list(c.rows(run/'epochs.jsonl'))
                review=quality_review(history)
                assert review['selected_update']==report['selected_update']
                selected=next(r for r in history if r['update']==review['selected_update'])
                assert selected['metrics']==report['selected_metrics']
                assert saved['epoch_record']==history[-1] and report['fixed_end_metrics']==history[-1]['metrics']
                steps=c.step_summary(run/'steps.jsonl',t.expected_lr,start=360000,end=600000)
                warning_rows=list(c.rows(run/'warnings.jsonl'))
                assert [r['update'] for r in warning_rows]==steps['warning_updates']
                assert len(warning_rows)==report['preclip_warning_count']
                for row in warning_rows:
                    if row.get('capture'):
                        capture=(run/row['capture']).resolve()
                        assert capture.is_relative_to(run.resolve()) and capture.is_file()
                for update in range(361000,600001,1000):
                    gate=g.read(run/f'gate-{update}.json')
                    assert gate['update']==update and gate['stop'] is None,gate
                selected_file=run/f"epoch{review['selected_update']//1000:05d}_u{review['selected_update']}.pt"
                assert selected_file.is_file()
                missing=[r[side] for rows in protocol['data'].values() for r in rows for side in ('hr','lr') if not Path(r[side]).is_file()]
                assert not missing,('Original data missing',missing[:10])
                summary=dict(status='PASS' if not review['stops'] else 'QUALITY_REVIEW_REQUIRED',audit=audit,
                    checkpoint=dict(update=saved['update'],lr=saved['scheduler']['_last_lr'],Adam_entries=272,rng_fields=sorted(saved['rng'])),
                    selected_checkpoint=str(selected_file),selected_sha256=g.sha(selected_file),
                    step_summary={k:v for k,v in steps.items() if k not in ('bins','caps')},quality=review,
                    automatic_shutdown=False)
                g.write(stage/'acceptance-600k.json',summary)
                print('600K_CPU_ACCEPTANCE',summary['status'],flush=True)
                print('UNIFIED_DIV_SELECTED_UPDATE',review['selected_update'],flush=True)
                print('dataset selectedPSNR selectedSSIM fixed600K_PSNR last10Mean last10_vsPrevious10',flush=True)
                for name,row in review['table'].items():
                    print(name,f"{row['selected']['psnr']:.8f}",f"{row['selected']['ssim']:.8f}",
                        f"{row['fixed600k']['psnr']:.8f}",f"{row['mean591_600']:.8f}",f"{row['last10_vs_previous10']:+.8f}",flush=True)
                assert not review['stops'],('600K quality review required; no training submitted',review['stops'])
                old=project/'runs/F0-X3-RHO1E4-U320K-01-R1'
                old_size=sum((old/n).stat().st_size for n in ('steps.jsonl','parameter-updates.jsonl'))
                current_size=sum((run/n).stat().st_size for n in ('steps.jsonl','parameter-updates.jsonl'))
                per_step=max(old_size/(359619-314000),current_size/240000)
                needed=int(1.5*(per_step*200000+(run/'latest.pt').stat().st_size*203))+3*1024**3
                free=shutil.disk_usage(run).free
                print('DISK_GIB',dict(free=round(free/1024**3,2),required=round(needed/1024**3,2)),flush=True)
                assert free>=needed,'Insufficient disk for200K; expand persistent work storage, do not delete history'
                for name in ('report.json','protocol.json','verification-600000.json','gate-600000.json','parent-best.json'):
                    g.write(stage/('source600-'+name),g.read(run/name))
                receipt=g.read(run/'verification-600000.json')
                g.write(stage/'source600-file-prefixes.json',{name:dict(bytes=(run/name).stat().st_size,sha256=digest)
                    for name,digest in receipt['file_sha256'].items()})
                g.write(stage/'continuation-plan.json',dict(start=600000,stop=800000,fingerprint=fp,
                    source_latest_sha256=audit['latest_sha256'],lr_used_through800000=2.5e-5,lr_after800000=1.25e-5,
                    architecture_changed=False,optimizer_reset=False,training_settings_changed=False,
                    automatic_shutdown=False,overlay_sha256=g.sha(tools/'resume_streaming.py')))
                del saved
            env=os.environ.copy()
            for key in ('CUDA_VISIBLE_DEVICES','PYTHONOPTIMIZE','MS_VERIFY_CASE'): env.pop(key,None)
            env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
            mark('TRAINING_600K_TO_800K_NO_SHUTDOWN')
            g.write(stage/'continuation-started.json',dict(start=600000,stop=800000,automatic_shutdown=False))
            subprocess.run([sys.executable,'-u',str(tools/'resume_streaming.py'),
                '--controller',str(tools/'guarded360.py'),'--overlay-manifest',str(stage/'execution-overlay.json'),
                '--project',str(project),'--diagnostic','/home/featurize/work/span-x4-research/records/X3-359620-GPU-REPLAY-01',
                '--output',str(run),'--until-update','800000','--resume'],env=env,check=True)
            q.check_report(w,run,800000)
            mark('COMPLETE_800K_NO_SHUTDOWN_REVIEW_REQUIRED')
    except Exception as error:
        failed_phase=phase
        mark('STOPPED_INSTANCE_RETAINED')
        g.write(stage/'error.json',dict(phase=failed_phase,error=repr(error),automatic_shutdown=False))
        raise


if __name__=='__main__': main()
