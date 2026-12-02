"""CPU-only target-stage tests. Platform commands are mocked."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile

import watch_functional_release as w


def rejected(fn):
    try: fn()
    except (AssertionError,RuntimeError,subprocess.TimeoutExpired): return
    raise AssertionError('Unsafe release accepted')


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); run=root/'run'; run.mkdir()
        for target in (400000,500000,550000,600000,1000000):
            report=dict(status=w.expected_status(target),update=target,stop_reason=None,source_unchanged=True,
                architecture_changed=False,optimizer_reset=False,final_audit=dict(update=target,
                    step_count=target-360000,evaluation_count=(target-360000)//1000+1,lr=[w.expected_lr(target)]))
            (run/'status.txt').write_text(report['status']+'\n')
            (run/'report.json').write_text(json.dumps(report))
            assert w.completed_report(run,target)==report
            if target!=400000: rejected(lambda:w.completed_report(run,400000))
            bad=copy.deepcopy(report); bad['final_audit']['step_count']-=1
            (run/'report.json').write_text(json.dumps(bad)); rejected(lambda:w.completed_report(run,target))
            bad=copy.deepcopy(report); bad['final_audit']['lr']=[2e-4]
            (run/'report.json').write_text(json.dumps(bad)); rejected(lambda:w.completed_report(run,target))
            (run/'report.json').write_text(json.dumps(report)); (run/'ANOMALY.json').write_text('{}')
            rejected(lambda:w.completed_report(run,target)); (run/'ANOMALY.json').unlink()
        calls=[]; log=root/'release.json'
        def mock(command,**kwargs):
            assert w.read(log)['status']=='REQUESTING_PLATFORM_RELEASE'
            calls.append(command); return subprocess.CompletedProcess(command,0,'accepted','')
        w.issue_release(['FAKE'],log,invoke=mock)
        assert len(calls)==1 and w.read(log)['status']=='RELEASE_COMMAND_ACCEPTED'
        def failed(command,**kwargs): return subprocess.CompletedProcess(command,1,'','failed')
        rejected(lambda:w.issue_release(['FAKE'],log,invoke=failed))
        assert w.read(log)['status']=='RELEASE_COMMAND_FAILED'
        assert w.matches(['python','/tmp/guarded360.py','--output',str(run.resolve())],run.resolve())
        assert not w.matches(['python','watch_functional_release.py','--output',str(run.resolve())],run.resolve())
    print('PASS target-stage watcher CPU fixtures:400K/500K/550K/600K/1M expected state/LR; reject wrong stage/count/LR/anomaly; intent before mocked API; failed API logged; process match. No real release/GPU.',flush=True)


if __name__=='__main__': main()
