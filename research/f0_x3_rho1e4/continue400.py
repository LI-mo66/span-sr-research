"""External Python-only supervisor; unchanged97c6c88 trainer, verified340K ->400K."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time

PIN='97c6c88045d0f93625fb812b121c614dcdc9e54a'


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def write(path,value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as stream:
        stream.write(json.dumps(value,indent=2,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
    tmp.replace(path)


def status(path,value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as stream:
        stream.write(value+'\n');stream.flush();os.fsync(stream.fileno())
    tmp.replace(path)


def journal(path,first,last,stride,finite):
    rows=[];expected=first
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip():continue
            row=json.loads(line)
            assert row['update']==expected,(path.name,expected,row['update'])
            assert finite(row),path.name
            if stride==1000:rows.append(row)
            expected+=stride
    assert expected==last+stride,(path.name,expected,last+stride)
    return rows


def audit_run(t,run,expected=None):
    import torch
    protocol=read(run/'protocol.json')
    fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    state=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
    t.check_state(state,fingerprint);u=state['update']
    if expected is not None:assert u==expected,(u,expected)
    assert not (run/'ANOMALY.json').exists()
    receipt=read(run/f'verification-{u}.json')
    assert receipt['status']=='PASS' and receipt['as_of_update']==u
    for name,digest in receipt['file_sha256'].items():
        path=run/name;assert path.resolve().is_relative_to(run.resolve())
        assert sha(path)==digest,name
    assert read(run/f'COMPLETE-{u}.json')['update']==u
    history=journal(run/'epochs.jsonl',314000,u,1000,t.finite)
    journal(run/'steps.jsonl',314001,u,1,t.finite)
    journal(run/'parameter-updates.jsonl',314001,u,1,t.finite)
    assert state['epoch_record']==history[-1]
    report=read(run/'report.json')
    assert report['update']==u and report['source_unchanged'] is True
    assert report['fixed_end_metrics']==history[-1]['metrics']
    selected=min(history,key=lambda r:(-r['metrics']['DIV2K_valid']['psnr'],r['update']))
    assert report['selected_update']==selected['update'] and report['selected_metrics']==selected['metrics']
    return dict(update=u,latest_sha256=sha(run/'latest.pt'),
        immutable_checkpoint=f'epoch{u//1000:05d}_u{u}.pt',
        immutable_checkpoint_sha256=sha(run/f'epoch{u//1000:05d}_u{u}.pt'),status=report['status'],
        stop_reason=report['stop_reason'],fingerprint=fingerprint,selected_update=selected['update'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--stage',type=Path,required=True)
    args=p.parse_args();project,stage=args.project.resolve(),args.stage.resolve()
    assert stage.is_relative_to(project/'logs') and not (stage/'protocol.json').exists()
    stage.mkdir(parents=True,exist_ok=True)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
    os.environ['PYTHONUNBUFFERED']='1'
    os.environ.pop('PYTHONOPTIMIZE',None);os.environ.pop('MS_VERIFY_CASE',None)
    phase='CPU_AUDIT_340K'
    result=dict(status='INITIALIZING',stop_update=400000,automatic_shutdown=False)
    try:
        import torch
        torch.set_num_threads(1)
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()==PIN
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=project,text=True).strip()
        spec=importlib.util.spec_from_file_location('rho1e4_pinned_train',project/'research/f0_x3_rho1e4/train.py')
        t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
        run=project/'runs/F0-X3-RHO1E4-U320K-01-R1'
        status(stage/'status.txt',phase)
        verified=audit_run(t,run,340000)
        assert verified['status']=='COMPLETE_340K_REVIEW_REQUIRED_NO_SHUTDOWN' and verified['stop_reason'] is None
        assert verified['latest_sha256']=='b0ba5f0d8da80607c32808965a773a6eb7d6ac9361e4591b87373f87947cf35b'
        assert verified['immutable_checkpoint_sha256']=='0c9ade82dab3c4845db3beb39ee616da612433fa5716f532d12fa40954f2976e'
        assert verified['fingerprint']=='5ec9f46c035af6d9de8f01c03dff23054e07299dd9983b9c88b8359d234b6381'
        for name in ('report.json','protocol.json','verification-340000.json'):
            write(stage/('source340-'+name),read(run/name))
        write(stage/'source340-file-prefixes.json',{name:dict(bytes=(run/name).stat().st_size,sha256=digest)
            for name,digest in read(run/'verification-340000.json')['file_sha256'].items()})
        protocol=read(run/'protocol.json')
        assert protocol['rho']==.0001 and protocol['groups']==['conv_1','block_1']
        assert protocol['gradient_clip']==.1 and protocol['optimizer_reset'] is False
        for rel,digest in protocol['code_hashes'].items():assert sha(project/rel)==digest,rel
        origins=[Path(s) for s in protocol['input_hashes'] if s.endswith('/front1e4/diagnostic-end.pt')]
        assert len(origins)==1
        diagnostic=origins[0].parent.parent
        for path,digest in protocol['input_hashes'].items():assert sha(Path(path))==digest,path
        missing=[]
        for name,rows in protocol['data'].items():
            for side in ('hr','lr'):
                absent=[r[side] for r in rows if not Path(r[side]).is_file()]
                print('ORIGINAL_PATHS',name,side,'missing',len(absent),flush=True);missing.extend(absent)
        assert not missing,('DATA_NOT_READY',missing[:20])
        source=Path('/home/featurize/work/span-x4-research/code/span-f0-x3-frontcap-296k-04')
        cache=Path('/home/featurize/span-f0-x3-rho1e4-runtime/image_cache')
        assert not os.path.lexists(cache) or cache.is_dir(),'Cache is file/broken symlink'
        write(stage/'protocol.json',dict(start_update=340000,stop_update=400000,source_audit=verified,
            run=str(run),diagnostic=str(diagnostic),source_project=str(source),cache=str(cache),
            training_pin=PIN,manager_sha256=sha(Path(__file__)),
            same_trainer_and_optimization=True,scope='External orchestration only; no model/LR/rho/guard changes.'))
        completed=verified['update']-314000
        journal_bytes=sum((run/name).stat().st_size for name in ('steps.jsonl','parameter-updates.jsonl','epochs.jsonl'))
        checkpoint_bytes=(run/verified['immutable_checkpoint']).stat().st_size
        future=400000-verified['update']
        required=int(1.5*(journal_bytes/completed*future+checkpoint_bytes*(future//1000+2)))+3*1024**3
        free=shutil.disk_usage(run).free
        print('DISK_BYTES',dict(free=free,estimated_required=required),flush=True)
        assert free>=required,'Insufficient disk; expand storage before retrying in a new stage'
        phase='GPU_PREFLIGHT'
        status(stage/'status.txt',phase)
        import fcntl
        lockpath=Path('/home/featurize/span-x4-runtime/logs/server-gpu.lock');lockpath.parent.mkdir(parents=True,exist_ok=True)
        with lockpath.open('a') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
            assert not busy,('GPU_BUSY',busy)
            assert sha(run/'latest.pt')==verified['latest_sha256'],'Checkpoint changed after CPU audit'
            phase='TRAINING_340K_TO_400K'
            status(stage/'status.txt',phase)
            print('PASS340K full-state/hash/history/data-path checks; resuming unchanged trainer to400K',flush=True)
            command=[sys.executable,'-u','research/f0_x3_rho1e4/train.py','--source-project',str(source),
                '--diagnostic',str(diagnostic),'--output',str(run),'--cache',str(cache),
                '--until-update','400000','--resume']
            child=subprocess.run(command,cwd=project,stdin=subprocess.DEVNULL,check=False,
                                 pass_fds=(lock.fileno(),))
            result['child_returncode']=child.returncode
            if child.returncode!=0:
                raise RuntimeError(f'Native trainer exited{child.returncode}; inspect run/report and ANOMALY; no automatic retry')
            phase='FINAL_CPU_ARTIFACT_AUDIT'
            status(stage/'status.txt',phase)
            final=audit_run(t,run)
            assert sha(run/verified['immutable_checkpoint'])==verified['immutable_checkpoint_sha256']
            if final['stop_reason'] is None:
                assert final['update']==400000 and final['status']=='COMPLETE_400K_REVIEW_REQUIRED_NO_SHUTDOWN'
                endpoint=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
                assert endpoint['scheduler']['_last_lr']==[5e-5]
                assert [g['lr'] for g in endpoint['optimizer']['param_groups']]==[5e-5]
                del endpoint
            else:assert final['status']=='STOPPED_QUALITY_REVIEW_REQUIRED'
            result.update(status=final['status'],final_audit=final)
            write(stage/'report.json',result);status(stage/'status.txt',result['status'])
            print('MANAGER_FINISHED',json.dumps(result),flush=True)
    except Exception as error:
        result.update(status='FAILED_REVIEW_REQUIRED_INSTANCE_RETAINED',phase=phase,error=repr(error))
        write(stage/'report.json',result);status(stage/'status.txt',result['status'])
        raise


if __name__=='__main__':main()
