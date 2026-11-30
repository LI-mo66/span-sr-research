#!/usr/bin/env bash
set -euo pipefail
base=/home/featurize/work/span-x4-research
repo="$base/code/span-sr-research"
code="$base/code/span-nsfnet-extra-exp-20261130"
branch=research/nsfnet-extra-exp-20261130
python_bin=/environment/miniconda3/bin/python3

export PAPER_BASE="$base"
export PAPER_PROJECT="$base/code/span-sg6-f0-long-x8-1m"
export EXTRA_EXP_OUT="$base/records/nsfnet-extra-exp-20261130"
export PYTHON_BIN="$python_bin"
export PYTHONDONTWRITEBYTECODE=1

for attempt in 1 2 3; do
    if git -C "$repo" fetch origin "$branch"; then break; fi
    if [[ "$attempt" == 3 ]]; then exit 1; fi
    sleep 3
done
target_commit=$(git -C "$repo" rev-parse "origin/$branch")
if [[ -e "$code" ]]; then
    git -C "$code" checkout --detach "$target_commit"
else
    git -C "$repo" worktree add --detach "$code" "$target_commit"
fi
bash -n "$code/research/nsfnet_extra_exp/launch_taskA.sh"

out_dir="$EXTRA_EXP_OUT/taskA_interface"
mkdir -p "$out_dir"
if [[ -f "$out_dir/TASKA_COMPLETE" ]]; then
    echo "任务 A 已全部完成：$out_dir"
    exit 0
fi
if ! flock -n "$out_dir/taskA.lock" true; then
    echo "任务 A 已在运行中：tail -f $out_dir/queue.nohup.log"
    exit 0
fi

nohup bash "$code/research/nsfnet_extra_exp/launch_taskA.sh" \
    >> "$out_dir/queue.nohup.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$out_dir/taskA.pid"
printf '任务 A 已后台启动 PID=%s (commit=%s)\n' "$pid" "$target_commit"
printf '输出目录：%s\n' "$out_dir"
printf '实时监控：tail -n 30 -f %s/queue.nohup.log\n' "$out_dir"
