#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
: "${PYTHON_BIN:=/environment/miniconda3/bin/python3}"
: "${PAPER_BASE:=/home/featurize/work/span-x4-research}"
: "${PAPER_PROJECT:=$PAPER_BASE/code/span-sg6-f0-long-x8-1m}"
: "${EXTRA_EXP_OUT:=$PAPER_BASE/records/nsfnet-extra-exp-20261130}"
export PAPER_BASE PAPER_PROJECT EXTRA_EXP_OUT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

TASKA_DIR="$EXTRA_EXP_OUT/taskA_interface"
mkdir -p "$TASKA_DIR"
exec 8>>"$TASKA_DIR/taskA.lock"
flock -n 8 || { echo TASKA_ALREADY_RUNNING; exit 75; }

if [[ -e "$TASKA_DIR/TASKA_COMPLETE" ]]; then
    echo TASKA_ALREADY_COMPLETED
    exit 0
fi

stage=STARTING
trap 'code=$?; printf "STOPPED stage=%s exit=%s; no shutdown\n" "$stage" "$code" > "$TASKA_DIR/status.txt"' ERR

TOTAL_STEPS=6
CUR_STEP=0

step() {
    CUR_STEP=$((CUR_STEP + 1))
    stage=$1
    local marker=$2
    shift 2
    printf '%s\n' "$stage" > "$TASKA_DIR/status.txt" || true
    if [[ -s "$TASKA_DIR/$marker" ]]; then
        echo "[$CUR_STEP/$TOTAL_STEPS] SKIP_COMPLETED $stage"
    else
        echo "[$CUR_STEP/$TOTAL_STEPS] START $stage ($(date '+%H:%M:%S'))"
        local local_log="/tmp/nsfnet_taskA_${stage}.log"
        # Write stage log to local /tmp to avoid network-filesystem (JuiceFS/NFS) tee I/O glitches
        "$PYTHON_BIN" -u "$@" 2>&1 | tee "$local_log"
        cp -f "$local_log" "$TASKA_DIR/$stage.log" 2>/dev/null || true
        test -s "$TASKA_DIR/$marker"
        echo "[$CUR_STEP/$TOTAL_STEPS] PASS $stage ($(date '+%H:%M:%S'))"
    fi
}

step a1-pre           interface_scale_diag_pre.csv  run_taskA1_diag.py --stage pre
step a2-full-nsfnet   train_logs/full_nsfnet_summary.json    run_taskA2_ablation.py --variant full_nsfnet --total-updates 50000 --val-every 1000 --num-workers 8
step a2-wo-fourier-l1 train_logs/wo_fourier_l1_summary.json  run_taskA2_ablation.py --variant wo_fourier_l1 --total-updates 50000 --val-every 1000 --num-workers 8
step a2-wo-rms-scale  train_logs/wo_rms_scale_summary.json   run_taskA2_ablation.py --variant wo_rms_scale --total-updates 50000 --val-every 1000 --num-workers 8
step a2-summarize     interface_ablation_50k.csv    run_taskA2_ablation.py --summarize
step a1-full          interface_scale_diag.csv      run_taskA1_diag.py --stage full

# Package lightweight Task A CSVs & logs + SHA256SUMS
"$PYTHON_BIN" - <<'PY'
import hashlib, os, zipfile
from pathlib import Path

d = Path(os.environ['EXTRA_EXP_OUT']) / 'taskA_interface'
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()

items = []
for fn in ['interface_scale_diag.csv', 'interface_scale_diag.json', 'interface_ablation_50k.csv', 'interface_ablation_curves.csv']:
    p = d / fn
    if p.is_file(): items.append((p, 'taskA_interface/' + fn))
for p in sorted((d / 'train_logs').glob('*.json')):
    items.append((p, 'taskA_interface/train_logs/' + p.name))

sums = d / 'SHA256SUMS.txt'
sums.write_text('\n'.join(f'{sha(p)}  {rel}' for p, rel in items) + '\n', encoding='utf-8')
items.append((sums, 'taskA_interface/SHA256SUMS.txt'))

zp = d / 'taskA-results-review.zip'
with zipfile.ZipFile(zp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for p, rel in items: z.write(p, rel)
(d / 'taskA-results-review.zip.sha256').write_text(f'{sha(zp)}  {zp.name}\n', encoding='utf-8')
print(f'TASKA_PACKAGED zip={zp} members={len(items)}', flush=True)
PY

printf 'TASKA_COMPLETE_NO_SHUTDOWN\n' > "$TASKA_DIR/TASKA_COMPLETE"
printf 'TASKA_COMPLETE_NO_SHUTDOWN\n' > "$TASKA_DIR/status.txt"
echo TASKA_COMPLETE_NO_SHUTDOWN
