#!/usr/bin/env bash
set -Eeuo pipefail
project=$1
previous=$2
output=$3
delivery=$4
python_bin=${PYTHON_BIN:-/environment/miniconda3/bin/python3}
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
unset PYTHONOPTIMIZE MS_VERIFY_CASE
phase=GPU_PREFLIGHT
trap 'rc=$?; if ((rc!=0)); then printf "FAILED phase=%s exit=%s NO_SHUTDOWN\n" "$phase" "$rc" > "$output.worker-status.txt"; fi' EXIT
mkdir -p /home/featurize/span-x4-runtime/logs
exec 9>>/home/featurize/span-x4-runtime/logs/server-gpu.lock
flock -n 9 || { echo GPU_LOCK_BUSY; exit 75; }
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
[[ $(git -C "$project" rev-parse HEAD) == 6e71b81cdcb53479233b674d35132f7233f96e64 ]]
[[ -z $(git -C "$project" status --porcelain) ]]
[[ ! -e "$output" ]]
export PYTHONPATH="$project/research/f0_x3_update_audit${PYTHONPATH:+:$PYTHONPATH}"
phase=TESTING_CAP_PLANS_AND_SAMPLER_ORACLE
echo "$phase" > "$output.worker-status.txt"
"$python_bin" -u "$delivery/verify_counter313.py"
"$python_bin" -u "$delivery/verify_counter314.py"
phase=HEALTHY_313K_TWO_CASES_1000_UPDATES_EACH
echo "$phase" > "$output.worker-status.txt"
"$python_bin" -u "$delivery/counterfactual314.py" --project "$project" --previous "$previous" --output "$output" --from313k
echo FINISHED_READ_REPORT_NO_LONG_TRAINING_NO_SHUTDOWN > "$output.worker-status.txt"
