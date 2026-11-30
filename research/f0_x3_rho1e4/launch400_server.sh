#!/usr/bin/env bash
set -euo pipefail

manager_commit=${1:?Pass the fixed manager commit as argument 1}
repo=/home/featurize/work/span-x4-research/code/span-f0-x2x3-screen-01
project=/home/featurize/work/span-x4-research/code/span-f0-x3-rho1e4-320k-01
stage="$project/logs/f0_x3_rho1e4/FEAT-X3-RHO1E4-340K-400K-03"
python_bin=/environment/miniconda3/bin/python3
branch=research/f0-x3-frontcap-rho1e4-v2
pin=97c6c88045d0f93625fb812b121c614dcdc9e54a

test -x "$python_bin"
test -d "$repo"
test -d "$project"
[[ "$manager_commit" =~ ^[0-9a-f]{40}$ ]]
[[ $(git -C "$project" rev-parse HEAD) == "$pin" ]]
[[ -z $(git -C "$project" status --porcelain) ]]
if [[ -e "$stage" ]]; then
    echo "本阶段目录已存在，未重复提交：$stage"
    exit 1
fi

fetched=0
for attempt in 1 2 3; do
    echo "拉取独立管理器，第 $attempt 次尝试……"
    if GIT_TERMINAL_PROMPT=0 git -C "$repo" fetch origin \
        "refs/heads/$branch:refs/remotes/origin/$branch"; then
        fetched=1
        break
    fi
    if [[ "$attempt" != 3 ]]; then sleep 5; fi
done
[[ "$fetched" == 1 ]]
git -C "$repo" cat-file -e "$manager_commit^{commit}"
git -C "$repo" merge-base --is-ancestor "$manager_commit" "refs/remotes/origin/$branch"

local_dir=$(mktemp -d /tmp/span-x3-rho1e4-to400-XXXXXXXX)
git -C "$repo" show \
    "$manager_commit:research/f0_x3_rho1e4/continue400.py" \
    > "$local_dir/manager.py"
unset PYTHONOPTIMIZE MS_VERIFY_CASE CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$python_bin" -m py_compile "$local_dir/manager.py"

# Exclusive directory creation prevents duplicate submissions of this stage.
mkdir -p "$(dirname "$stage")"
mkdir "$stage"
cp "$local_dir/manager.py" "$stage/manager.py"
printf '%s\n' "$manager_commit" > "$stage/manager-commit.txt"
printf '%s\n' SUBMITTED_WAITING_CPU_AUDIT > "$stage/status.txt"

nohup "$python_bin" -u "$local_dir/manager.py" \
    --project "$project" --stage "$stage" \
    > "$stage/nohup.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$stage/pid.txt"
printf '\n已提交 PID=%s\n日志：%s/nohup.log\n状态：%s/status.txt\n' \
    "$pid" "$stage" "$stage"
printf '先验收340K完整状态和空间，再续训到累计400K；不自动关机。\n'
