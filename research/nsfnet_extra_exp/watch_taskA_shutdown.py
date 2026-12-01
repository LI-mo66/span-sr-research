"""Fail-safe auto-shutdown watcher for Task A.

Shuts down the instance automatically in BOTH cases to prevent idle billing:
  1. Normal completion: TASKA_COMPLETE exists and taskA.pid exited (verifies ZIP CRC/SHA256 first).
  2. Abnormal stop / fail-safe: taskA.pid exited AND GPU stays idle for 180s (syncs disk, records reason, shuts down).
Cancel anytime by creating CANCEL_AUTO_SHUTDOWN in the output directory.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def pid_alive(pid_file: Path) -> bool:
    if not pid_file.is_file():
        return False
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def gpu_busy() -> str:
    try:
        return subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True
        ).strip()
    except Exception:
        return ''


def main():
    out = Path(sys.argv[1]).resolve()
    cancel = out / 'CANCEL_AUTO_SHUTDOWN'
    status_file = out / 'auto_shutdown_status.json'

    cmd = [shutil.which('shutdown') or '/sbin/shutdown', '-h', 'now']
    if not Path(cmd[0]).exists():
        raise SystemExit('ERROR: shutdown binary not found')
    if os.geteuid() != 0:
        sudo = shutil.which('sudo')
        if not sudo:
            raise SystemExit('ERROR: non-root and sudo missing')
        chk = subprocess.run([sudo, '-n', '-l', *cmd], capture_output=True, text=True)
        if chk.returncode != 0:
            raise SystemExit('ERROR: no passwordless sudo for shutdown: ' + chk.stderr.strip())
        cmd = [sudo, '-n', *cmd]

    print(f'WATCHER_READY (fail-safe enabled) cmd={" ".join(cmd)} cancel={cancel}', flush=True)
    idle_since = None

    while True:
        if cancel.exists():
            print('WATCHER_CANCELLED', flush=True)
            return
        alive = pid_alive(out / 'taskA.pid')
        complete = (out / 'TASKA_COMPLETE').is_file()
        busy = gpu_busy()

        if complete and not alive and not busy:
            reason = 'NORMAL_COMPLETE'
            break

        if not alive and not busy:
            if idle_since is None:
                idle_since = time.monotonic()
                print('WATCHER_DETECTED_EXIT_IDLE: taskA exited without TASKA_COMPLETE; fail-safe shutdown in 180s unless restarted', flush=True)
            elif time.monotonic() - idle_since >= 180.0:
                reason = 'FAILSAFE_ABNORMAL_EXIT_STOP_BILLING'
                break
        else:
            idle_since = None

        time.sleep(20)

    zip_ok = None
    if reason == 'NORMAL_COMPLETE':
        zp = out / 'taskA-results-review.zip'
        sp = out / 'taskA-results-review.zip.sha256'
        if zp.is_file() and sp.is_file():
            exp = sp.read_text().strip().split()[0]
            zip_ok = (sha256(zp) == exp)
            if zip_ok:
                with zipfile.ZipFile(zp) as z:
                    zip_ok = (z.testzip() is None)

    print(f'SHUTDOWN_TRIGGERED reason={reason} zip_ok={zip_ok}; syncing and shutting down in 20s...', flush=True)
    for _ in range(4):
        if cancel.exists():
            print('WATCHER_CANCELLED_DURING_COUNTDOWN', flush=True)
            return
        time.sleep(5)

    status_file.write_text(json.dumps({'status': 'REQUESTING_SHUTDOWN', 'reason': reason, 'zip_ok': zip_ok, 'cmd': cmd}, indent=2))
    os.sync()
    res = subprocess.run(cmd, capture_output=True, text=True)
    status_file.write_text(json.dumps({
        'status': 'ACCEPTED' if res.returncode == 0 else 'FAILED',
        'reason': reason, 'returncode': res.returncode, 'stdout': res.stdout, 'stderr': res.stderr,
    }, indent=2))
    os.sync()


if __name__ == '__main__':
    main()
