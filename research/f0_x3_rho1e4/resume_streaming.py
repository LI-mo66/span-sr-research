"""Read-only bounded-memory journal overlay for the unchanged reviewed controller.

Only native committed() journal recovery is replaced. Clean committed files are
required; no truncation, rewriting, skipped records or optimizer intervention.
The original controller hash remains its own identity; this overlay has a
separate, explicit execution manifest, rather than masquerading as original code.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

CONTROLLER_SHA = 'f8866629c543c74db425de5d2cbe198912626139c07df94d34e785141dcbfb67'
MAX_LINE_BYTES = 8 * 1024 * 1024


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


class StreamingRows:
    """Reiterable journal; each pass validates every row and retains one row only."""
    def __init__(self, path, update, stride, first, finite, announce=True):
        self.path = Path(path)
        self.update, self.stride, self.first = update, stride, first
        if stride <= 0 or update < first - stride or (update - first) % stride:
            raise ValueError('Invalid committed journal interval')
        self.finite, self.announce = finite, announce
        self.identity = self._identity()

    def _identity(self):
        s = self.path.stat()
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)

    def __len__(self):
        return (self.update - self.first) // self.stride + 1

    def __iter__(self):
        if self._identity() != self.identity:
            raise RuntimeError('Journal changed during recovery: ' + str(self.path))
        expected, count, number = self.first, 0, 0
        with self.path.open('rb') as stream:
            while True:
                raw = stream.readline(MAX_LINE_BYTES + 1)
                if not raw:
                    break
                number += 1
                if len(raw) > MAX_LINE_BYTES:
                    raise RuntimeError(f'Oversized journal line: {self.path}:{number}')
                if not raw.strip():
                    continue
                if not raw.endswith(b'\n'):
                    raise RuntimeError(f'Partial/uncommitted journal tail: {self.path}:{number}')
                row = json.loads(raw.decode('utf-8'))
                actual = row.get('update') if isinstance(row, dict) else None
                if type(actual) is not int or actual != expected or actual > self.update:
                    raise RuntimeError(f'{self.path}:{number}: expected {expected}, found {actual}; no history repair attempted')
                if not self.finite(row):
                    raise RuntimeError(f'Nonfinite journal record: {self.path}:{number}')
                count += 1
                expected += self.stride
                if self.announce and count % 10000 == 0:
                    print('JOURNAL_STREAM_VERIFIED', self.path.name, count, '/', len(self), flush=True)
                yield row
        if expected != self.update + self.stride or count != len(self):
            raise RuntimeError(f'Incomplete journal: {self.path}: {count}/{len(self)}')
        if self._identity() != self.identity:
            raise RuntimeError('Journal changed during recovery: ' + str(self.path))


def install(controller, manifest_path):
    """The pinned controller uses only iteration for step/parameter rows."""
    original_native = controller.native

    def native(project):
        t = original_native(project)

        def committed(path, update, stride, first):
            path = Path(path)
            if path.name not in ('epochs.jsonl', 'steps.jsonl', 'parameter-updates.jsonl'):
                raise RuntimeError('Unreviewed journal caller: ' + str(path))
            view = StreamingRows(path, update, stride, first, t.finite)
            print('JOURNAL_STREAM_START', path.name, 'bytes', path.stat().st_size, flush=True)
            if path.name == 'epochs.jsonl':
                result = list(view)  # At most641 epoch records through1M.
            else:
                for _ in view:
                    pass
                result = view  # No collection of parameter records; step means are iterable.
            print('JOURNAL_STREAM_PASS', path.name, len(view), flush=True)
            return result

        t.committed = committed
        return t

    controller.native = native
    controller.write(manifest_path, dict(
        kind='read-only-streaming-journal-overlay-v1',
        overlay_sha256=sha(Path(__file__)), controller_sha256=sha(Path(controller.__file__)),
        changed='Native committed journal recovery I/O only; strict clean committed history',
        architecture_changed=False, optimizer_math_changed=False, lr_changed=False,
        data_order_changed=False, journal_rewrite=False,
        note='Execution overlay recorded separately from original mathematical protocol.'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--overlay-manifest', type=Path, required=True)
    args, forwarded = p.parse_known_args()
    if sha(args.controller) != CONTROLLER_SHA:
        raise RuntimeError('Unreviewed controller bytes; overlay not installed')
    if '--resume' not in forwarded:
        raise RuntimeError('Streaming overlay is for existing full-state resume only')
    spec = importlib.util.spec_from_file_location('unchanged_guarded360', args.controller)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    install(controller, args.overlay_manifest)
    sys.argv = [str(args.controller)] + forwarded
    controller.main()


if __name__ == '__main__':
    main()
