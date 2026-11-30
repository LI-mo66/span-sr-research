"""CPU-only acceptance/rejection tests. All platform release calls are mocked."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile

import watch400_release as w


def rejected(fn):
    try: fn()
    except (AssertionError,RuntimeError,subprocess.TimeoutExpired): return
    raise AssertionError('Unsafe condition accepted')


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); run=root/'run'; run.mkdir()
        report=dict(status=w.EXPECTED,update=400000,stop_reason=None,source_unchanged=True,
            architecture_changed=False,optimizer_reset=False,
            final_audit=dict(update=400000,step_count=40000,evaluation_count=41,lr=[5e-5]))
        def restore(value=report,status=w.EXPECTED):
            (run/'status.txt').write_text(status+'\n')
            (run/'report.json').write_text(json.dumps(value))
        restore(); assert w.completed_report(run)==report
        for key,value in (('update',399000),('stop_reason',{'quality':'failed'}),('source_unchanged',False)):
            bad=copy.deepcopy(report); bad[key]=value; restore(bad); rejected(lambda:w.completed_report(run))
        bad=copy.deepcopy(report); bad['final_audit']['lr']=[1e-4]; restore(bad); rejected(lambda:w.completed_report(run))
        restore(status='STOPPED_QUALITY_REVIEW_REQUIRED'); rejected(lambda:w.completed_report(run))
        restore(); (run/'ANOMALY.json').write_text('{}'); rejected(lambda:w.completed_report(run))
        (run/'ANOMALY.json').unlink()
        assert w.matches(['python','/tmp/task/guarded360.py','--output',str(run.resolve())],run.resolve())
        assert not w.matches(['python','watch400_release.py','--output',str(run.resolve())],run.resolve())
        assert not w.matches(['python','guarded360.py','--output',str(root/'other')],run.resolve())
        calls=[]; log=root/'release-result.json'
        def mock(command,**kwargs):
            calls.append(command)
            assert w.read(log)['status']=='REQUESTING_PLATFORM_RELEASE'
            return subprocess.CompletedProcess(command,0,'accepted','')
        w.issue_release(['FAKE','instance','release'],log,invoke=mock)
        assert len(calls)==1 and w.read(log)['status']=='RELEASE_COMMAND_ACCEPTED'
        def failed(command,**kwargs): return subprocess.CompletedProcess(command,1,'','rejected')
        rejected(lambda:w.issue_release(['FAKE'],log,invoke=failed))
        assert w.read(log)['status']=='RELEASE_COMMAND_FAILED'
        def timeout(command,**kwargs): raise subprocess.TimeoutExpired(command,90)
        rejected(lambda:w.issue_release(['FAKE'],log,invoke=timeout))
        assert w.read(log)['status']=='RELEASE_RESPONSE_TIMEOUT_REQUEST_STATE_UNKNOWN'
    print('PASS CPU watcher gates: accept completed400K; reject failed/partial/quality/anomaly/LR errors; correct process matching; persist release intent before mocked API; failure and timeout recorded. No real shutdown or GPU used.',flush=True)


if __name__=='__main__': main()
