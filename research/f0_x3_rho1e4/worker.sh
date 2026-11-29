#!/usr/bin/env bash
set -Eeuo pipefail
project=$1
source_project=$2
diagnostic=$3
cache=$4
group=$5
run=$6
expected_commit=$7
python_bin=${PYTHON_BIN:-/environment/miniconda3/bin/python3}
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
unset PYTHONOPTIMIZE MS_VERIFY_CASE
cd "$project"
phase=GPU_PREFLIGHT
trap 'rc=$?; if ((rc!=0)); then printf "FAILED phase=%s exit=%s INSTANCE_RETAINED\n" "$phase" "$rc" > "$group/status.txt"; fi' EXIT
mkdir -p /home/featurize/span-x4-runtime/logs
exec 9>>/home/featurize/span-x4-runtime/logs/server-gpu.lock
flock -n 9 || { echo GPU_LOCK_BUSY; exit 75; }
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
[[ $(git rev-parse HEAD) == "$expected_commit" ]]
[[ -z $(git status --porcelain) ]]
[[ ! -e "$run" ]]
phase=ENGINEERING_CUDA
echo "$phase" > "$group/status.txt"
"$python_bin" -u research/f0_x3_rho1e4/verify.py --device cuda --output "$group/engineering-cuda.json"
phase=PROMOTING_VERIFIED_314K_AND_VALIDATING_TO_320K
echo "$phase" > "$group/status.txt"
"$python_bin" -u research/f0_x3_rho1e4/train.py --source-project "$source_project" \
    --diagnostic "$diagnostic" --output "$run" --cache "$cache" --until-update 320000
cat "$run/status.txt" > "$group/status.txt"
echo 'STAGE_FINISHED_NO_AUTOMATIC_SHUTDOWN'
