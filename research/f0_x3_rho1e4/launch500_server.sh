#!/usr/bin/env bash
set -euo pipefail

repo=${1:?Pass the existing repository directory}
commit=${2:?Pass the fixed tooling commit}
project=/home/featurize/work/span-x4-research/code/span-f0-x3-rho1e4-320k-01
run="$project/runs/F0-X3-RHO1E4-FUNCTIONAL-U400K-01"
diagnostic=/home/featurize/work/span-x4-research/records/X3-359620-GPU-REPLAY-01
stage="$project/logs/f0_x3_rho1e4/FEAT-X3-FUNCTIONAL-400K-500K-05"
watch="$stage/auto-release500-01"
python_bin=/environment/miniconda3/bin/python3

test -x "$python_bin"
test -f "$run/latest.pt"
test -f "$diagnostic/report.json"
[[ "$commit" =~ ^[0-9a-f]{40}$ ]]
if [[ -e "$stage" || -L "$stage" ]]; then
    echo "500K阶段目录已存在，未重复提交：$stage"
    exit 1
fi
release_cli=$(command -v featurize)
local_dir=$(mktemp -d /tmp/span-x3-functional500-XXXXXXXX)
for file in guarded360.py watch_functional_release.py; do
    git -C "$repo" show "$commit:research/f0_x3_rho1e4/$file" > "$local_dir/$file"
done

unset PYTHONOPTIMIZE MS_VERIFY_CASE
"$python_bin" -m py_compile "$local_dir/guarded360.py" "$local_dir/watch_functional_release.py"

# CPU preflight preserves the completed400K metadata before the live report advances.
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
"$python_bin" - "$project" "$run" "$stage" "$local_dir" "$release_cli" <<'PY'
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys

project,run,stage,local=map(Path,sys.argv[1:5]); release=sys.argv[5]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module
g=load('reviewed500_controller',local/'guarded360.py')
w=load('reviewed500_watcher',local/'watch_functional_release.py')
assert not w.active(run),'This run already has an active trainer'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()==g.PIN
assert not subprocess.check_output(['git','status','--porcelain'],cwd=project,text=True).strip()
lockpath=Path('/home/featurize/span-x4-runtime/logs/server-gpu.lock')
lockpath.parent.mkdir(parents=True,exist_ok=True)
with lockpath.open('a') as held:
    fcntl.flock(held.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU busy'
    report=w.completed_report(run,400000)
    protocol=g.read(run/'protocol.json')
    fp=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    assert fp=='d8bdae2c4e660a174bca5de4bd98ea2b583f44095a30488d6e1a13fb27147035'
    assert g.sha(local/'guarded360.py')==protocol['controller_sha256'],'Trainer bytes differ from reviewed run'
    assert g.sha(run/'latest.pt')=='9a0d983b69f7d7cc6addf255dbe13c7b84c80687be8a97e39042f595d3cce762'
    assert g.sha(run/'epoch00400_u400000.pt')=='e804461a7f6c413e86cfd04948237d72a95daf72aebe93866ba770d620c1b6be'
    import torch
    torch.set_num_threads(1)
    assert torch.__version__=='2.2.2+cu121',('Original torch environment required',str(torch.__version__))
    assert '4090' in subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
    t=g.native(project)
    saved=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
    g.check_state(t,saved,fp)
    assert saved['update']==400000 and saved['scheduler']['_last_lr']==[5e-5]
    assert all(int(v['step'])==400000 for v in saved['optimizer']['state'].values())
    assert report['final_audit']['latest_sha256']==g.sha(run/'latest.pt')
    missing=[r[side] for records in protocol['data'].values() for r in records for side in ('hr','lr') if not Path(r[side]).is_file()]
    assert not missing,('Original data paths need restoration before resume',missing[:10])
    cache=Path('/home/featurize/span-f0-x3-rho1e4-runtime/image_cache')
    assert not os.path.lexists(cache) or cache.is_dir(),'Cache path is a file/broken link'
    old=project/'runs/F0-X3-RHO1E4-U320K-01-R1'
    journal_size=sum((old/n).stat().st_size for n in ('steps.jsonl','parameter-updates.jsonl'))
    required=int(1.5*(journal_size/(359619-314000)*100000+(old/'latest.pt').stat().st_size*103))+3*1024**3
    free=shutil.disk_usage(run).free
    print('DISK_BYTES',dict(free=free,estimated_required=required),flush=True)
    assert free>=required,'Expand persistent storage before launching500K'
    help_result=subprocess.run([release,'instance','release','--help'],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=30)
    assert help_result.returncode==0,'Platform release CLI unavailable'
    stage.mkdir(parents=True,exist_ok=False)
    for name in ('report.json','protocol.json','verification-400000.json','gate-400000.json','parent-best.json'):
        g.write(stage/('source400-'+name),g.read(run/name))
    g.write(stage/'source400-file-prefixes.json',{name:dict(bytes=(run/name).stat().st_size,sha256=digest)
        for name,digest in g.read(run/'verification-400000.json')['file_sha256'].items()})
    g.write(stage/'continuation-plan.json',dict(start=400000,stop=500000,initial_lr=5e-5,
        training_controller_sha256=protocol['controller_sha256'],fingerprint=fp,
        architecture_changed=False,optimizer_reset=False,settings_changed=False,auto_release_after_success=True))
    (stage/'release-help.txt').write_text(help_result.stdout+help_result.stderr,encoding='utf-8')
print('PASS：400K完整断点、SHA、Adam/LR/RNG、原控制器及500K目标检查；旧阶段报告已保留。',flush=True)
PY

cp "$local_dir/guarded360.py" "$stage/guarded360.py"
printf '%s\n' "$commit" > "$stage/tool-commit.txt"
mkdir "$watch"
cp "$local_dir/watch_functional_release.py" "$watch/watch_functional_release.py"

unset CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
nohup "$python_bin" -u "$local_dir/guarded360.py" \
    --project "$project" --diagnostic "$diagnostic" --output "$run" \
    --until-update 500000 --resume \
    > "$stage/nohup.log" 2>&1 < /dev/null &
trainer_pid=$!
printf '%s\n' "$trainer_pid" > "$stage/pid.txt"

CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
nohup "$python_bin" -u "$local_dir/watch_functional_release.py" \
    --project "$project" --run "$run" --stage "$stage" --output "$watch" \
    --target-update 500000 \
    > "$watch/nohup.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$watch/pid.txt"

printf '\n续训PID=%s\n训练日志：%s/nohup.log\n关机监控：%s/nohup.log\n' "$trainer_pid" "$stage" "$watch"
printf '累计400K→500K，学习率5e-5；每1K评测。500K正常完成并验收后自动释放实例。\n'
