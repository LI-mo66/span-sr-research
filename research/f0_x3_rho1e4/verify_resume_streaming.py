"""CPU journal recovery regression tests; no release calls or server modifications."""
import ast
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
import tracemalloc
from types import SimpleNamespace

import resume_streaming as s
import watch_functional_release as w


def finite(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite(v) for v in value)
    return True


def rejected(fn):
    try:
        fn()
    except (ValueError, RuntimeError, UnicodeError):
        return
    raise AssertionError('Invalid journal accepted')


def main():
    folder = Path(__file__).parent
    raw = subprocess.check_output(['git', 'show', 'HEAD:research/f0_x3_rho1e4/guarded360.py'], cwd=folder)
    assert hashlib.sha256(raw).hexdigest() == s.CONTROLLER_SHA
    tree = ast.parse(raw)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'committed']
    assert len(calls) == 3, 'Controller call sites changed; re-audit overlay'
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        controller_path = root / 'guarded360.py'
        controller_path.write_bytes(raw)
        import importlib.util
        spec = importlib.util.spec_from_file_location('fixture_g', controller_path)
        g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
        fake = SimpleNamespace(finite=finite)
        g.native = lambda project: fake
        s.install(g, root / 'overlay.json')
        t = g.native(root)
        original_rng = random.getstate()
        rows = [dict(update=i, mean_l1=i / 1e7, parameters=[dict(delta=0.0)] * 8) for i in range(1, 1201)]
        for name in ('steps.jsonl', 'parameter-updates.jsonl'):
            path = root / name
            clean = ''.join(json.dumps(row) + '\n' for row in rows).encode()
            path.write_bytes(clean)
            result = t.committed(path, 1200, 1, 1)
            assert list(result) == rows and list(result) == rows
            assert path.read_bytes() == clean
            assert [r['mean_l1'] for r in result][-1000:] == [r['mean_l1'] for r in rows][-1000:]
        epochs = root / 'epochs.jsonl'
        erows = [dict(update=i, metrics={'psnr': 30.0}) for i in (360000, 361000, 362000)]
        epochs.write_text(''.join(json.dumps(r) + '\n' for r in erows))
        assert t.committed(epochs, 362000, 1000, 360000) == erows
        assert random.getstate() == original_rng
        path = root / 'steps.jsonl'
        good = b'{"update":1,"mean_l1":0.1}\n{"update":2,"mean_l1":0.2}\n'
        for bad in (good.splitlines(keepends=True)[0], good + b'{', good.replace(b'"update":2', b'"update":3'),
                    good.replace(b'"update":2', b'"update":1'), good.replace(b'0.2', b'NaN'),
                    good + b'{"update":3}\n', good.rstrip(b'\n'), b'not json\n', b'\xff\n'):
            path.write_bytes(bad)
            rejected(lambda: t.committed(path, 2, 1, 1))
            assert path.read_bytes() == bad, 'Rejected evidence was modified'
        path.write_bytes(good)
        view = t.committed(path, 2, 1, 1)
        path.write_bytes(good + b'\n')
        rejected(lambda: list(view))
        # Test a much larger journal without keeping input or decoded rows in RAM.
        large = root / 'parameter-updates.jsonl'
        count = 12000
        with large.open('w') as stream:
            for i in range(1, count + 1):
                stream.write(json.dumps(dict(update=i, parameters=[dict(name='weight', delta=0.01)] * 128)) + '\n')
        tracemalloc.start()
        view = t.committed(large, count, 1, 1)
        assert sum(1 for _ in view) == count
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak < 8 * 1024**2, peak
        assert large.stat().st_size > 50 * 1024**2
        argv = ['python', 'resume_streaming.py', '--controller', str(controller_path), '--output', str(root)]
        assert w.matches(argv, root.resolve()), 'Auto-release watcher must recognize overlay trainer'
        print('PASS streaming journal fixtures: full rows and rolling1000 identical; clean bytes/RNG unchanged; gap/duplicate/nonfinite/partial/tail rejected; watcher recognizes wrapper.')
        print('MEMORY_TEST', json.dumps(dict(file_bytes=large.stat().st_size, peak_python_bytes=peak, retained_parameter_rows=0)))


if __name__ == '__main__':
    main()
