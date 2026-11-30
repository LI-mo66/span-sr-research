"""Read-only CPU collection of an abort-only diagnostic, without model execution."""
import hashlib
import json
import math
import statistics
import sys
from collections import deque
from pathlib import Path

import torch

torch.set_num_threads(1)
root = Path(sys.argv[1])
run = root / 'runs/F0-X3-RHO1E4-U320K-01-R1'
stage = root / 'logs/f0_x3_rho1e4/FEAT-X3-RHO1E4-340K-400K-03-R1'


def emit(label, value):
    print(label, json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def finite(value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite(v) for v in value)
    return math.isfinite(value) if isinstance(value, float) else True


for path in (stage / 'status.txt', stage / 'report.json', run / 'ANOMALY.json'):
    print('\nFILE', path, flush=True)
    print(path.read_text(encoding='utf-8-sig') if path.is_file() else 'NOT_FOUND', flush=True)

failure_path = run / 'failure.pt'
if not failure_path.is_file():
    raise SystemExit('failure.pt missing; no files changed')
emit('FAILURE_FILE', dict(bytes=failure_path.stat().st_size, sha256=sha(failure_path)))
f = torch.load(failure_path, map_location='cpu', weights_only=False)
before, after, values = f['before'], f['after'], f.get('values') or {}
attempt = f['attempted_update']
emit('FAILURE_KEYS', sorted(f))
emit('FAILURE_STEP', dict(attempted_update=attempt, before_update=before['update'],
    after_update=after['update'], diagnostic_only=f.get('diagnostic_only'),
    previous_update=(f.get('previous') or {}).get('update')))
emit('VALUE_SCALARS', {k: v for k, v in values.items()
    if k not in ('gradients_after_clip', 'changes')})
emit('CAPS', f.get('caps'))
for label, state in (('before', before), ('after_diagnostic', after)):
    emit('STATE_' + label, dict(model_finite=finite(state['model']),
        adam_finite=finite(state['optimizer']),
        lr=[g['lr'] for g in state['optimizer']['param_groups']],
        scheduler_count=state['scheduler']['last_epoch'],
        last_lr=state['scheduler']['_last_lr']))

gradients = values.get('gradients_after_clip', {})
grad_sizes = sorted(((name, float(g.double().norm())) for name, g in gradients.items()),
    key=lambda item: item[1], reverse=True)
post_norm = math.sqrt(sum(size * size for _, size in grad_sizes))
emit('POSTCLIP_GRADIENT', dict(recomputed_norm=post_norm, top20=grad_sizes[:20]))
groups = {}
changes = []
for name in gradients:
    old = before['model'][name].double()
    delta = after['model'][name].double() - old
    norm = float(delta.norm())
    changes.append(dict(name=name, actual_delta_norm=norm,
        relative_delta=norm / max(float(old.norm()), 1e-30),
        actual_delta_absmax=float(delta.abs().max())))
    entry = groups.setdefault(name.split('.')[0], dict(parameter_sq=0., delta_sq=0., gradient_sq=0.))
    entry['parameter_sq'] += float(old.square().sum())
    entry['delta_sq'] += norm * norm
    entry['gradient_sq'] += float(gradients[name].double().square().sum())
for name, row in groups.items():
    pn, dn, gn = (math.sqrt(row[k]) for k in ('parameter_sq', 'delta_sq', 'gradient_sq'))
    emit('ACTUAL_GROUP_UPDATE', dict(group=name, parameter_norm=pn, delta_norm=dn,
        relative_delta=dn / max(pn, 1e-30), postclip_gradient_norm=gn))
emit('ACTUAL_PARAMETER_UPDATE_TOP20', sorted(changes,
    key=lambda row: row['actual_delta_norm'], reverse=True)[:20])
for micro, batch in enumerate(f.get('batches', [])):
    emit('INPUT_BATCH', dict(micro=micro, tensors=[dict(shape=list(t.shape),
        finite=finite(t), minimum=float(t.min()), maximum=float(t.max())) for t in batch]))

latest = torch.load(run / 'latest.pt', map_location='cpu', weights_only=False)
u = latest['update']
receipt = read(run / f'verification-{u}.json')
immutable = f'epoch{u // 1000:05d}_u{u}.pt'
emit('COMMITTED_CHECKPOINT', dict(update=u, epoch=latest['epoch'],
    model_finite=finite(latest['model']), adam_finite=finite(latest['optimizer']),
    optimizer_lr=[g['lr'] for g in latest['optimizer']['param_groups']],
    scheduler=latest['scheduler'], rng_fields=sorted(latest['rng'])))
for name in ('latest.pt', immutable, 'protocol.json', 'reference314k.json'):
    emit('RECEIPT_UNCHANGED_FILE', dict(name=name,
        sha_match=sha(run / name) == receipt['file_sha256'][name]))
print('NOTE: journals contain committed plus post-checkpoint steps; old whole-journal hashes are not checked.', flush=True)

recent = deque(maxlen=1000)
with (run / 'steps.jsonl').open(encoding='utf-8-sig') as stream:
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            emit('STEP_PARSE_ERROR', dict(line=number, error=str(error)))
            break
        recent.append(row)
if recent:
    emit('RECENT_1000_SUMMARY', dict(count=len(recent), first=recent[0]['update'], last=recent[-1]['update'],
        all_finite=finite(list(recent)), median_loss=statistics.median(r['mean_l1'] for r in recent),
        max_loss=max((r['mean_l1'], r['update']) for r in recent),
        max_preclip=max((r['gradient_norm_before_clip'], r['update']) for r in recent)))
    for row in list(recent)[-12:]:
        emit('LAST_COMMITTED_STEP', {k: v for k, v in row.items() if k != 'caps'})
history = [json.loads(line) for line in (run / 'epochs.jsonl').read_text().splitlines() if line.strip()]
for row in history[-6:]:
    emit('RECENT_EVALUATION', row)
selected = min(history, key=lambda row: (-row['metrics']['DIV2K_valid']['psnr'], row['update']))
emit('UNIFIED_DIV_SELECTED', selected)
print('READ_ONLY_CPU_COMPLETE: no GPU, no training, no source/checkpoint writes, no shutdown.', flush=True)
