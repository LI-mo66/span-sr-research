"""External stage-targeted release watcher; never edits or signals the trainer."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

def expected_status(target):
    assert 360000 < target <= 1000000 and target % 1000 == 0
    return f'COMPLETE_{target//1000}K_FUNCTIONAL_REVIEW_REQUIRED_NO_SHUTDOWN'


def expected_lr(target):
    return 2e-4 * .5**sum(target>=v for v in (200000,400000,600000,800000))


def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def write(path, value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        f.write(json.dumps(value,indent=2,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def matches(argv, run):
    if not any(Path(v).name=='guarded360.py' for v in argv): return False
    try: return Path(argv[argv.index('--output')+1]).resolve()==run
    except (ValueError,IndexError): return False


def active(run):
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit(): continue
        try:
            argv=[v.decode(errors='replace') for v in (entry/'cmdline').read_bytes().split(b'\0') if v]
            if matches(argv,run): return True
        except (OSError,RuntimeError): pass
    return False


def completed_report(run, target):
    expected = expected_status(target)
    assert (run/'status.txt').read_text().strip()==expected,'Training not successfully complete at requested target'
    assert not (run/'ANOMALY.json').exists(),'ANOMALY exists; instance retained'
    r=read(run/'report.json')
    assert r['status']==expected and r['update']==target and r['stop_reason'] is None
    assert r['source_unchanged'] is True and r['architecture_changed'] is False and r['optimizer_reset'] is False
    audit=r['final_audit']
    assert audit['update']==target and audit['step_count']==target-360000 and audit['evaluation_count']==(target-360000)//1000+1 and audit['lr']==[expected_lr(target)]
    return r


def issue_release(command, log, invoke=subprocess.run):
    # Persist intent before the host can disappear. Return0 means accepted, not verified power-off.
    record=dict(status='REQUESTING_PLATFORM_RELEASE',command=command,utc=datetime.now(timezone.utc).isoformat())
    write(log,record)
    try:
        result=invoke(command,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=90)
    except subprocess.TimeoutExpired:
        record.update(status='RELEASE_RESPONSE_TIMEOUT_REQUEST_STATE_UNKNOWN')
        write(log,record); raise
    record.update(status='RELEASE_COMMAND_ACCEPTED' if result.returncode==0 else 'RELEASE_COMMAND_FAILED',
        returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
    write(log,record)
    if result.returncode: raise RuntimeError('Platform release command failed; inspect release-result.json')


def main():
    p=argparse.ArgumentParser()
    for name in ('project','run','stage','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--target-update',type=int,required=True)
    args=p.parse_args(); target=args.target_update; expected_status(target)
    project,run,stage,out=(getattr(args,k).resolve() for k in ('project','run','stage','output'))
    work=Path('/home/featurize/work').resolve()
    assert all(path.is_relative_to(work) for path in (project,run,stage,out)),'Required results must be on persistent work storage'
    assert run.is_relative_to(project/'runs') and stage.is_relative_to(project/'logs') and out.is_relative_to(stage)
    out.mkdir(parents=True,exist_ok=True); cancel=out/'CANCEL'
    event=out/'watch-status.json'
    try:
        import fcntl
        with (stage/'auto-release.lock').open('a') as unique:
            fcntl.flock(unique.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            release=shutil.which('featurize'); assert release,'featurize CLI unavailable; no shutdown armed'
            help_result=subprocess.run([release,'instance','release','--help'],stdin=subprocess.DEVNULL,
                capture_output=True,text=True,timeout=30)
            (out/'release-help.txt').write_text(help_result.stdout+help_result.stderr,encoding='utf-8')
            assert help_result.returncode==0,'Platform release command unavailable'
            last=None
            print('Waiting for the existing trainer to finish',target,'. No training changes. Cancel:',cancel,flush=True)
            while active(run):
                if cancel.exists(): write(event,dict(status='CANCELLED')); return
                path=run/'status.txt'; state=path.read_text().strip() if path.exists() else 'WAITING_FOR_RUN_STATUS'
                if state!=last:
                    print('TRAINING_STATUS',state,flush=True); write(event,dict(status='WAITING_FOR_TRAINER_EXIT',training_status=state)); last=state
                time.sleep(15)
            if cancel.exists(): write(event,dict(status='CANCELLED')); return
            completed_report(run,target)
            lockpath=Path('/home/featurize/span-x4-runtime/logs/server-gpu.lock'); lockpath.parent.mkdir(parents=True,exist_ok=True)
            with lockpath.open('a') as held:
                # Never wait through and then release an unrelated queued GPU job.
                fcntl.flock(held.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                write(event,dict(status='VERIFYING_PERSISTENT_TARGET_ARTIFACTS'))
                controller=stage/'guarded360.py'
                assert controller.resolve().is_relative_to(work)
                protocol=read(run/'protocol.json')
                assert sha(controller)==protocol['controller_sha256'],'Controller provenance mismatch'
                spec=importlib.util.spec_from_file_location('release_controller',controller)
                g=importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
                t=g.native(project)
                fp=g.hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
                audit=g.audit_output(t,run,fp,target)
                report=completed_report(run,target); assert audit==report['final_audit']
                verified=[]
                for path,digest in protocol['input_hashes'].items():
                    file=Path(path).resolve(); assert file.is_relative_to(work)
                    assert g.sha(file)==digest,path
                for name,digest in read(run/f'verification-{target}.json')['file_sha256'].items():
                    file=(run/name).resolve(); assert file.is_relative_to(work)
                    with file.open('rb+') as f: os.fsync(f.fileno())
                    verified.append(dict(path=str(file),sha256=digest))
                selected=run/f"epoch{report['selected_update']//1000:05d}_u{report['selected_update']}.pt"
                assert selected.is_file() and selected.resolve().is_relative_to(work)
                with selected.open('rb+') as f: os.fsync(f.fileno())
                write(out/'persistent-verification.json',dict(status='PASS',audit=audit,files=verified,
                    selected_checkpoint=str(selected),selected_sha256=g.sha(selected),
                    note='Artifacts already reside on persistent work storage; no duplicate run copy.'))
                print('PASS',target,'full-state/hash/journal/LR/persistent-storage checks. Release in30 seconds.',flush=True)
                for _ in range(6):
                    if cancel.exists(): write(event,dict(status='CANCELLED')); return
                    time.sleep(5)
                assert not active(run),'Trainer restarted; instance retained'
                busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
                assert not busy,('Other GPU computation detected; instance retained',busy)
                completed_report(run,target)
                if cancel.exists(): write(event,dict(status='CANCELLED')); return
                write(event,dict(status='REQUESTING_PLATFORM_RELEASE',audit=audit))
                issue_release([release,'instance','release'],out/'release-result.json')
                write(event,dict(status='RELEASE_COMMAND_ACCEPTED',audit=audit))
                print('Platform release command accepted; request/result persisted.',flush=True)
    except Exception as error:
        write(event,dict(status='RETAINED_OR_RELEASE_FAILED_READ_LOG',error=repr(error)))
        print('NO_UNCHECKED_RELEASE:',repr(error),flush=True); raise


if __name__=='__main__': main()
