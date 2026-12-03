"""CPU-only queue safety checks; no GPU, release or live process actions."""
import ast
import json
from pathlib import Path
import tempfile
import queue600_no_shutdown as q
import watch_functional_release as w


def main():
    with tempfile.TemporaryDirectory() as tmp:
        project=Path(tmp).resolve(); run=project/'runs/test'; run.mkdir(parents=True)
        out=project/'logs/previous/auto-release'; out.mkdir(parents=True)
        args=['python','watch_functional_release.py','--run',str(run),'--output',str(out)]
        assert q.watcher_output(args,run,project)==out
        assert q.watcher_output(['python','resume_streaming.py','--output',str(run)],run,project) is None
        assert q.watcher_output(args,project/'runs/other',project) is None
        assert q.watcher_output(args[:-1]+[str(project/'outside')],run,project) is None
        for target in (550000,600000):
            report=dict(status=w.expected_status(target),update=target,stop_reason=None,source_unchanged=True,
                architecture_changed=False,optimizer_reset=False,automatic_shutdown=False,
                final_audit=dict(update=target,step_count=target-360000,evaluation_count=(target-360000)//1000+1,lr=[w.expected_lr(target)]))
            (run/'status.txt').write_text(report['status'])
            (run/'report.json').write_text(json.dumps(report))
            assert q.check_report(w,run,target)==report
            (run/'ANOMALY.json').write_text('{}')
            try: q.check_report(w,run,target)
            except AssertionError: pass
            else: raise AssertionError('Anomaly accepted')
            (run/'ANOMALY.json').unlink()
        assert w.expected_lr(599999)==5e-5 and w.expected_lr(600000)==2.5e-5
        assert not w.matches(['python','queue600_no_shutdown.py','--project',str(project),'--stage',str(out)],run)
        source=Path(q.__file__).read_text(encoding='utf-8')
        tree=ast.parse(source)
        calls=[n.func for n in ast.walk(tree) if isinstance(n,ast.Call)]
        assert not any(isinstance(f,ast.Attribute) and f.attr in ('kill','killpg','issue_release') for f in calls)
        assert "'--until-update','600000','--resume'" in source
        assert source.index("with lockpath.open('a') as held:")>source.index("if w.active(run):")
        print('PASS queue600: scoped watcher cancellation; unrelated processes ignored; require verified550K; reject anomaly;600K schedule; queue not mistaken for trainer; no signal/release calls.')


if __name__=='__main__': main()
