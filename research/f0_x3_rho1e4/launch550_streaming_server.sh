#!/usr/bin/env bash
set -euo pipefail
repo=${1:?Existing repository}
commit=${2:?Fixed tooling commit}
project=/home/featurize/work/span-x4-research/code/span-f0-x3-rho1e4-320k-01
run="$project/runs/F0-X3-RHO1E4-FUNCTIONAL-U400K-01"
diagnostic=/home/featurize/work/span-x4-research/records/X3-359620-GPU-REPLAY-01
stage="$project/logs/f0_x3_rho1e4/FEAT-X3-FUNCTIONAL-500K-550K-06-R1"
watch="$stage/auto-release550-01"
python_bin=/environment/miniconda3/bin/python3
test -x "$python_bin"
test -f "$run/latest.pt"
test -f "$diagnostic/report.json"
[[ "$commit" =~ ^[0-9a-f]{40}$ ]]
if [[ -e "$stage" || -L "$stage" ]]; then
    echo "Recovery stage exists; refusing duplicate submission: $stage"
    exit 1
fi
release_cli=$(command -v featurize)
local_dir=$(mktemp -d /tmp/span-x3-stream550-XXXXXXXX)
for file in guarded360.py watch_functional_release.py resume_streaming.py; do
    git -C "$repo" show "$commit:research/f0_x3_rho1e4/$file" > "$local_dir/$file"
done
unset PYTHONOPTIMIZE MS_VERIFY_CASE
"$python_bin" -m py_compile "$local_dir/guarded360.py" "$local_dir/watch_functional_release.py" "$local_dir/resume_streaming.py"

CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
"$python_bin" -u - "$project" "$run" "$stage" "$local_dir" "$release_cli" <<'PY'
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
g=load('stream550_controller',local/'guarded360.py')
w=load('stream550_watcher',local/'watch_functional_release.py')
s=load('stream550_overlay',local/'resume_streaming.py')
assert not w.active(run),'Run already active'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()==g.PIN
assert not subprocess.check_output(['git','status','--porcelain'],cwd=project,text=True).strip()
lockpath=Path('/home/featurize/span-x4-runtime/logs/server-gpu.lock')
lockpath.parent.mkdir(parents=True,exist_ok=True)
with lockpath.open('a') as held:
    fcntl.flock(held.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU busy'
    # Failed startup only left status stale. Require the untouched, accepted500K
    # report/checkpoint AND every receipt hash; never repair history automatically.
    stale_status=(run/'status.txt').read_text().strip()
    assert stale_status in ('CHECKING_ORIGINAL_PNG_AND_CACHE_PIXELS',w.expected_status(500000)),stale_status
    assert not (run/'ANOMALY.json').exists(),'Anomaly requires review'
    report=g.read(run/'report.json')
    assert report['status']==w.expected_status(500000) and report['update']==500000
    assert report['stop_reason'] is None and report['source_unchanged'] is True
    assert report['architecture_changed'] is False and report['optimizer_reset'] is False
    audit=report['final_audit']
    assert audit['update']==500000 and audit['step_count']==140000 and audit['evaluation_count']==141
    assert audit['lr']==[5e-5]
    protocol=g.read(run/'protocol.json')
    fp=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    assert fp=='d8bdae2c4e660a174bca5de4bd98ea2b583f44095a30488d6e1a13fb27147035'
    assert g.sha(local/'guarded360.py')==protocol['controller_sha256']==s.CONTROLLER_SHA
    assert g.sha(run/'latest.pt')=='d76337d6372307dd9ca9be99a5c7a884f282b287dd69c0fe0aeccc766a0778d1'
    assert g.sha(run/'epoch00500_u500000.pt')=='ad021be6a60515dea06c8b7dd1ea3a69dc8390fad9bb1bda6e9615ca08fd132f'
    receipt=g.read(run/'verification-500000.json')
    assert receipt['status']=='PASS' and receipt['as_of_update']==500000
    assert set(receipt['file_sha256'])=={'latest.pt','epoch00500_u500000.pt','epochs.jsonl','steps.jsonl',
        'parameter-updates.jsonl','warnings.jsonl','protocol.json','reference360k.json','reference295k.json','parent-best.json'}
    for name,digest in receipt['file_sha256'].items():
        path=run/name
        assert path.resolve().is_relative_to(run.resolve()),name
        print('VERIFY_500K_RECEIPT',name,path.stat().st_size,flush=True)
        assert g.sha(path)==digest,('500K artifact changed; instance retained',name)
    print('PASS_500K_ALL_RECEIPT_SHA: no accepted new updates or journal changes',flush=True)
    import torch
    torch.set_num_threads(1)
    assert torch.__version__=='2.2.2+cu121',str(torch.__version__)
    assert '4090' in subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
    t=g.native(project)
    saved=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
    g.check_state(t,saved,fp)
    assert saved['update']==500000 and saved['scheduler']['_last_lr']==[5e-5]
    assert len(saved['optimizer']['state'])==272
    assert all(int(v['step'])==500000 for v in saved['optimizer']['state'].values())
    assert audit['latest_sha256']==g.sha(run/'latest.pt')
    missing=[r[side] for records in protocol['data'].values() for r in records for side in ('hr','lr') if not Path(r[side]).is_file()]
    assert not missing,('Missing original data',missing[:10])
    cache=Path('/home/featurize/span-f0-x3-rho1e4-runtime/image_cache')
    assert not os.path.lexists(cache) or cache.is_dir(),'Cache is file/broken link'
    old=project/'runs/F0-X3-RHO1E4-U320K-01-R1'
    journal_size=sum((old/n).stat().st_size for n in ('steps.jsonl','parameter-updates.jsonl'))
    required=int(1.5*(journal_size/(359619-314000)*50000+(old/'latest.pt').stat().st_size*53))+3*1024**3
    free=shutil.disk_usage(run).free
    print('DISK_BYTES',dict(free=free,estimated_required=required),flush=True)
    assert free>=required,'Expand persistent storage before launch'
    check=subprocess.run([release,'instance','release','--help'],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=30)
    assert check.returncode==0,'Release CLI unavailable'
    stage.mkdir(parents=True,exist_ok=False)
    for name in ('report.json','protocol.json','verification-500000.json','gate-500000.json','parent-best.json'):
        g.write(stage/('source500-'+name),g.read(run/name))
    (stage/'interrupted-status.txt').write_text(stale_status+'\n',encoding='utf-8')
    g.write(stage/'source500-file-prefixes.json',{name:dict(bytes=(run/name).stat().st_size,sha256=digest)
        for name,digest in receipt['file_sha256'].items()})
    g.write(stage/'continuation-plan.json',dict(start=500000,stop=550000,initial_lr=5e-5,
        fingerprint=fp,training_controller_sha256=protocol['controller_sha256'],
        io_overlay_sha256=g.sha(local/'resume_streaming.py'),
        architecture_changed=False,optimizer_reset=False,settings_changed=False,
        change='Read-only streaming journal recovery; separate execution overlay provenance',auto_release_after_success=True))
    (stage/'release-help.txt').write_text(check.stdout+check.stderr,encoding='utf-8')
print('PASS: accepted500K checkpoint/receipts/Adam/LR/RNG; safe to resume with streaming journal I/O',flush=True)
PY

cp "$local_dir/guarded360.py" "$stage/guarded360.py"
cp "$local_dir/resume_streaming.py" "$stage/resume_streaming.py"
printf '%s\n' "$commit" > "$stage/tool-commit.txt"
mkdir "$watch"
cp "$local_dir/watch_functional_release.py" "$watch/watch_functional_release.py"
unset CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
nohup "$python_bin" -u "$local_dir/resume_streaming.py" \
    --controller "$local_dir/guarded360.py" --overlay-manifest "$stage/execution-overlay.json" \
    --project "$project" --diagnostic "$diagnostic" --output "$run" \
    --until-update 550000 --resume \
    > "$stage/nohup.log" 2>&1 < /dev/null &
trainer_pid=$!
printf '%s\n' "$trainer_pid" > "$stage/pid.txt"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
nohup "$python_bin" -u "$local_dir/watch_functional_release.py" \
    --project "$project" --run "$run" --stage "$stage" --output "$watch" \
    --target-update 550000 \
    > "$watch/nohup.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$watch/pid.txt"
printf '\nSUBMITTED trainer PID=%s\nLOG=%s/nohup.log\nRELEASE_LOG=%s/nohup.log\n' "$trainer_pid" "$stage" "$watch"
printf '500K to550K; unchanged5e-5 LR. Release only after successful550K and artifact verification.\n'
