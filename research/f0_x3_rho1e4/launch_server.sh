#!/usr/bin/env bash
set -Eeuo pipefail
commit=$1
repo=/home/featurize/work/span-x4-research/code/span-f0-x2x3-screen-01
source_project=/home/featurize/work/span-x4-research/code/span-f0-x3-frontcap-296k-04
project=/home/featurize/work/span-x4-research/code/span-f0-x3-rho1e4-320k-01
python_bin=/environment/miniconda3/bin/python3
records=/home/featurize/work/span-x4-research/records
group="$project/logs/f0_x3_rho1e4/FEAT-X3-RHO1E4-314K-320K-01"
run="$project/runs/F0-X3-RHO1E4-U320K-01"
test -x "$python_bin"
test -d "$repo"
test -d "$source_project"
mkdir -p "$records"
bootlog="$records/x3-rho1e4-launch-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$bootlog") 2>&1
trap 'rc=$?; echo "LAUNCH_FAILED line=$LINENO exit=$rc log=$bootlog"; exit "$rc"' ERR
command -v flock >/dev/null
command -v nvidia-smi >/dev/null
[[ ! -e "$project" ]] || { echo "PROJECT_ALREADY_EXISTS: $project; inspect rather than overwrite"; exit 1; }
[[ $(git -C "$source_project" rev-parse HEAD) == 6e71b81cdcb53479233b674d35132f7233f96e64 ]]
[[ -z $(git -C "$source_project" status --porcelain) ]]
CUDA_VISIBLE_DEVICES="" "$python_bin" - "$source_project" <<'PY'
import json,sys
from pathlib import Path
source=Path(sys.argv[1])
protocol=json.loads((source/'runs/F0-X3-FRONTCAP5E4-S10-V1/protocol.json').read_text())
missing=[]
for name,rows in protocol['data'].items():
    for side in ('hr','lr'):
        absent=[r[side] for r in rows if not Path(r[side]).is_file()]
        print(f'ORIGINAL_PATHS {name} {side}: missing={len(absent)}/{len(rows)}',file=sys.stderr)
        missing.extend(absent)
if missing:
    print('\n'.join(missing[:20]),file=sys.stderr)
    raise SystemExit('DATA_NOT_READY: no worktree/GPU task submitted; restore originals before launch')
PY
pointer="$source_project/logs/x3-counter313-current-path.txt"
test -f "$pointer"
diagnostic=$(cat "$pointer")
test -f "$diagnostic/report.json"
test -f "$diagnostic/front1e4/diagnostic-end.pt"

cache=$(CUDA_VISIBLE_DEVICES="" "$python_bin" - "$diagnostic" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
report=json.loads((root/'report.json').read_text())
assert report['status']=='COUNTERFACTUALS_COMPLETE_REVIEW_REQUIRED'
assert report['source_unchanged'] and report['start_update']==313000
case=report['results']['front1e4']
assert case['completed_updates']==1000 and case['failure'] is None
protocol=json.loads((root/'protocol.json').read_text())
assert protocol['start']==313000 and protocol['stop']==314000
assert case['sample_stream_sha256']==protocol['expected_sample_stream_sha256']
previous=Path(protocol['previous_exact_reference'])
old_cache=Path(json.loads((previous/'protocol.json').read_text())['cache'])
if old_cache.is_dir():
    print(old_cache)
else:
    print('Verified cache absent; originals will be SHA-checked and cache regenerated.',file=sys.stderr)
    print('/home/featurize/span-f0-x3-rho1e4-runtime/image_cache')
PY
)
echo "Selected source diagnostic: $diagnostic"
echo "Cache: $cache"
git -C "$repo" cat-file -e "$commit^{commit}"
git -C "$repo" worktree add --detach "$project" "$commit"
cd "$project"
[[ $(git rev-parse HEAD) == "$commit" ]]
[[ -z $(git status --porcelain) ]]
mkdir -p "$group"
"$python_bin" -m py_compile research/f0_x3_rho1e4/train.py research/f0_x3_rho1e4/verify.py
bash -n research/f0_x3_rho1e4/worker.sh
local_dir=$(mktemp -d /tmp/span-x3-rho1e4-XXXXXXXX)
cp research/f0_x3_rho1e4/worker.sh "$local_dir/worker.sh"
export PYTHON_BIN="$python_bin" PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
nohup bash "$local_dir/worker.sh" "$project" "$source_project" "$diagnostic" "$cache" "$group" "$run" "$commit" > "$group/nohup.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$group/pid.txt"
printf '\nSUBMITTED PID=%s\nLOG=%s/nohup.log\nSTATUS=%s/status.txt\nRUN=%s\nBOOTLOG=%s\n' "$pid" "$group" "$group" "$run" "$bootlog"
echo 'Full promotion/metrics checks first; then314K to320K; no automatic shutdown.'
