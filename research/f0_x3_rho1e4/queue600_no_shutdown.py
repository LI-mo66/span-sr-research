"""Wait for verified550K, then resume unchanged full state to600K; never release."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

FP = 'd8bdae2c4e660a174bca5de4bd98ea2b583f44095a30488d6e1a13fb27147035'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def watcher_output(argv, run, project):
    if not any(Path(v).name == 'watch_functional_release.py' for v in argv):
        return None
    try:
        actual = Path(argv[argv.index('--run') + 1]).resolve()
        output = Path(argv[argv.index('--output') + 1]).resolve()
    except (ValueError, IndexError):
        return None
    if actual != run or not output.is_relative_to(project / 'logs'):
        return None
    return output


def cancel_watchers(project, run):
    active = []
    for item in Path('/proc').iterdir():
        if not item.name.isdigit():
            continue
        try:
            argv = [v.decode(errors='replace') for v in (item/'cmdline').read_bytes().split(b'\0') if v]
        except (OSError, RuntimeError):
            continue
        output = watcher_output(argv, run, project)
        if output is not None:
            if not output.is_dir():
                raise RuntimeError('Watcher output absent: ' + str(output))
            with (output/'CANCEL').open('a') as stream:
                stream.flush(); os.fsync(stream.fileno())
            active.append(int(item.name))
    return active


def check_report(w, run, target):
    report = w.completed_report(run, target)
    assert report['automatic_shutdown'] is False
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--stage', type=Path, required=True)
    args = p.parse_args()
    project, stage = args.project.resolve(), args.stage.resolve()
    assert stage.is_relative_to(project/'logs')
    run = project/'runs/F0-X3-RHO1E4-FUNCTIONAL-U400K-01'
    previous = project/'logs/f0_x3_rho1e4/FEAT-X3-FUNCTIONAL-500K-550K-06-R1'
    tools = Path(__file__).resolve().parent
    g = load('queue600_controller', tools/'guarded360.py')
    w = load('queue600_watcher_helpers', tools/'watch_functional_release.py')
    overlay = load('queue600_streaming', tools/'resume_streaming.py')
    stage.mkdir(parents=True, exist_ok=True)
    def mark(value):
        g.status(stage, value)
    try:
        import fcntl
        with (stage/'queue.lock').open('a') as unique:
            fcntl.flock(unique.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not (stage/'continuation-started.json').exists(), 'Queue already submitted training; do not repeat'
            mark('WAITING_FOR_VERIFIED_550K_NO_SHUTDOWN')
            # No GPU lock while waiting. Do not signal the existing trainer.
            while True:
                watchers = cancel_watchers(project, run)
                if w.active(run):
                    time.sleep(15)
                    continue
                check_report(w, run, 550000)
                if watchers:
                    mark('WAITING_FOR_CANCELLED_RELEASE_WATCHERS_TO_EXIT')
                    time.sleep(5)
                    continue
                break
            mark('VERIFYING_550K_FULL_STATE_BEFORE_600K')
            lockpath = Path('/home/featurize/span-x4-runtime/logs/server-gpu.lock')
            lockpath.parent.mkdir(parents=True, exist_ok=True)
            with lockpath.open('a') as held:
                fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                assert not w.active(run)
                assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(), 'GPU busy; queue stopped without changing other jobs'
                assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip() == g.PIN
                assert not subprocess.check_output(['git','status','--porcelain'],cwd=project,text=True).strip()
                protocol = g.read(run/'protocol.json')
                fp = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
                assert fp == FP
                assert g.sha(tools/'guarded360.py') == protocol['controller_sha256'] == overlay.CONTROLLER_SHA
                execution = g.read(previous/'execution-overlay.json')
                assert execution['overlay_sha256'] == g.sha(tools/'resume_streaming.py')
                assert execution['controller_sha256'] == protocol['controller_sha256']
                import torch
                torch.set_num_threads(1)
                assert torch.__version__ == '2.2.2+cu121', str(torch.__version__)
                t = g.native(project)
                report = check_report(w,run,550000)
                print('AUDITING_ALL_550K_RECEIPTS_AND_STREAMING_JOURNALS',flush=True)
                audit = g.audit_output(t,run,fp,550000)
                assert audit == report['final_audit']
                saved = torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
                g.check_state(t,saved,fp)
                assert saved['update'] == 550000 and saved['scheduler']['_last_lr'] == [5e-5]
                assert len(saved['optimizer']['state']) == 272
                assert all(int(v['step']) == 550000 for v in saved['optimizer']['state'].values())
                del saved
                old = project/'runs/F0-X3-RHO1E4-U320K-01-R1'
                size = sum((old/n).stat().st_size for n in ('steps.jsonl','parameter-updates.jsonl'))
                needed = int(1.5*(size/(359619-314000)*50000+(old/'latest.pt').stat().st_size*53))+3*1024**3
                free = shutil.disk_usage(run).free
                print('DISK_BYTES',dict(free=free,estimated_required=needed),flush=True)
                assert free >= needed, 'Insufficient persistent disk; instance retained'
                for name in ('report.json','protocol.json','verification-550000.json','gate-550000.json','parent-best.json'):
                    g.write(stage/('source550-'+name),g.read(run/name))
                receipt = g.read(run/'verification-550000.json')
                g.write(stage/'source550-file-prefixes.json',{name:dict(bytes=(run/name).stat().st_size,sha256=digest)
                    for name,digest in receipt['file_sha256'].items()})
                g.write(stage/'continuation-plan.json',dict(start=550000,stop=600000,
                    source_latest_sha256=audit['latest_sha256'],fingerprint=fp,
                    lr_used_through600000=5e-5,lr_after600000=2.5e-5,
                    architecture_changed=False,optimizer_reset=False,training_settings_changed=False,
                    automatic_shutdown=False,overlay_sha256=g.sha(tools/'resume_streaming.py')))
            # Original controller acquires the shared GPU lock itself. Nothing is
            # reset and no watcher/release command is launched by this queue.
            env = os.environ.copy()
            env.pop('CUDA_VISIBLE_DEVICES',None)
            env.pop('PYTHONOPTIMIZE',None)
            env.pop('MS_VERIFY_CASE',None)
            env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
            mark('TRAINING_550K_TO_600K_NO_SHUTDOWN')
            g.write(stage/'continuation-started.json',dict(start=550000,stop=600000,automatic_shutdown=False))
            command = [sys.executable,'-u',str(tools/'resume_streaming.py'),
                '--controller',str(tools/'guarded360.py'),'--overlay-manifest',str(stage/'execution-overlay.json'),
                '--project',str(project),'--diagnostic','/home/featurize/work/span-x4-research/records/X3-359620-GPU-REPLAY-01',
                '--output',str(run),'--until-update','600000','--resume']
            subprocess.run(command,env=env,check=True)
            check_report(w,run,600000)
            mark('COMPLETE_600K_NO_SHUTDOWN_REVIEW_REQUIRED')
    except Exception as error:
        mark('QUEUE_STOPPED_INSTANCE_RETAINED')
        g.write(stage/'queue-error.json',dict(error=repr(error),automatic_shutdown=False))
        raise


if __name__ == '__main__':
    main()
