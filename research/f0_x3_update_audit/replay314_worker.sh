#!/usr/bin/env bash
set -Eeuo pipefail
project=$1
output=$2
cache=$3
delivery=$4
python_bin=${PYTHON_BIN:-/environment/miniconda3/bin/python3}
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
unset PYTHONOPTIMIZE MS_VERIFY_CASE
phase=WAITING_GPU_PREFLIGHT
trap 'rc=$?; if ((rc!=0)); then printf "FAILED phase=%s exit=%s NO_SHUTDOWN\n" "$phase" "$rc" > "$output.worker-status.txt"; fi' EXIT
mkdir -p /home/featurize/span-x4-runtime/logs
exec 9>>/home/featurize/span-x4-runtime/logs/server-gpu.lock
flock -n 9 || { echo GPU_LOCK_BUSY; exit 75; }
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
[[ $(git -C "$project" rev-parse HEAD) == 6e71b81cdcb53479233b674d35132f7233f96e64 ]]
[[ -z $(git -C "$project" status --porcelain) ]]
[[ ! -e "$output" && ! -e "$cache" ]]
export PYTHONPATH="$project/research/f0_x3_update_audit${PYTHONPATH:+:$PYTHONPATH}"
phase=GPU_OBSERVER_INVARIANCE_TEST
echo "$phase" > "$output.worker-status.txt"
"$python_bin" -u "$delivery/verify_replay314.py" --device cuda
phase=PNG_RECHECK_AND_EXACT_313K_TO_314K_REPLAY
echo "$phase" > "$output.worker-status.txt"
"$python_bin" -u "$delivery/replay314.py" --project "$project" --output "$output" --cache "$cache"
echo COMPLETE_DIAGNOSTIC_ONLY_REVIEW_REPORT_NO_SHUTDOWN > "$output.worker-status.txt"
echo 'DIAGNOSTIC_COMPLETED; NO_FIX_OR_LONG_TRAINING_WAS_RUN; NO_SHUTDOWN'
