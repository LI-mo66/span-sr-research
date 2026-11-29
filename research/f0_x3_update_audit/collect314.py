"""CPU-only read-only audit of source files; outputs into a new forensic directory."""
import argparse, hashlib, json, math, statistics
from collections import defaultdict, deque
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def records(path):
    result=[]
    with path.open(encoding='utf-8-sig') as stream:
        for number,line in enumerate(stream,1):
            if line.strip():
                try: result.append(json.loads(line))
                except Exception as error:
                    raise RuntimeError(f'{path}:{number}: invalid JSON; no silent skipping') from error
    updates=[r['update'] for r in result]
    if updates!=sorted(set(updates)):
        raise RuntimeError(f'{path}: duplicate or unordered updates')
    return result


def bins(rows):
    result=defaultdict(list)
    for r in rows:result[(r['update']-1)//100*100+1].append(r)
    return result


def main():
    import torch
    p=argparse.ArgumentParser();p.add_argument('project',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();out=args.output
    assert not out.exists(), 'Output exists; refuse overwrite'
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    run=args.project/'runs/F0-X3-FRONTCAP5E4-S10-V1'
    stage=args.project/'logs/f0_x3_update_audit/FRONTCAP-310K-400K-07'
    def emit(*values):print(*values,flush=True)
    def finite(v):
        if torch.is_tensor(v):return not (v.is_floating_point() or v.is_complex()) or bool(torch.isfinite(v).all())
        if isinstance(v,dict):return all(finite(x) for x in v.values())
        if isinstance(v,(list,tuple)):return all(finite(x) for x in v)
        if isinstance(v,float):return math.isfinite(v)
        return True
    def preserve(path):
        if path.is_file():
            raw=path.read_bytes();(out/path.name).write_bytes(raw)
            return hashlib.sha256(raw).hexdigest()
        return None
    emit('=== STATUS AND INCIDENT ===')
    for path in (stage/'status.txt',stage/'report.json',run/'ANOMALY.json'):
        if path.is_file():
            preserve(path)
            if path.name=='report.json':
                r=read(path);emit(json.dumps({k:r.get(k) for k in ('status','update','stop_reason','checkpoint')},ensure_ascii=False))
            else:emit(path.name,path.read_text())
        else:emit(path.name,'MISSING')
    emit('Failure snapshots:',{n:(run/n).is_file() for n in ('failure-before.pt','failure-after.pt','failure-batches.pt')})
    for name in ('protocol.json','reference295k.json'):
        preserve(run/name)
    if (stage/'protocol.json').is_file():
        (out/'stage-protocol.json').write_bytes((stage/'protocol.json').read_bytes())
    for u in range(311000,314001,1000):
        preserve(stage/f'gate-{u}.json')
        for prefix in ('comparison','verification','COMPLETE'):
            preserve(run/f'{prefix}-{u}.json')
    history=records(run/'epochs.jsonl');preserve(run/'epochs.jsonl')
    labels=tuple(n+s for n in ('DIV2K_valid','Set5','Set14','B100','Urban100','Manga109') for s in ('','_x8'))
    emit('=== EVALUATIONS: update dataset PSNR SSIM ===')
    for r in history:
        if 310000<=r['update']<=314000:
            for name in labels:
                emit(r['update'],name,r['metrics'].get(name))
    steps=[r for r in records(run/'steps.jsonl') if 310000<r['update']<=314000]
    (out/'steps-310001-314000.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in steps),encoding='utf-8')
    missing=sorted(set(range(310001,314001))-{r['update'] for r in steps})
    emit('=== STEPS ===','count',len(steps),'missing_count',len(missing),'first_missing',missing[:20], 'nonfinite',sum(not finite(r) for r in steps))
    emit('100-step bins: first count meanL1 maxL1@u maxPreGrad@u maxProbeRatio@u conv1Cap block1Cap')
    for start,group in sorted(bins(steps).items()):
        ml=max(group,key=lambda r:r['mean_l1']);mg=max(group,key=lambda r:r['gradient_norm_before_clip'])
        mp=max(group,key=lambda r:r['fixed_probe_after']/max(r['fixed_probe_before'],1e-30))
        caps={name:sum(c['cap_active'] for r in group for c in r['caps'] if c['group']==name) for name in ('conv_1','block_1')}
        emit(start,len(group),statistics.mean(r['mean_l1'] for r in group),(ml['mean_l1'],ml['update']),(mg['gradient_norm_before_clip'],mg['update']),(mp['fixed_probe_after']/max(mp['fixed_probe_before'],1e-30),mp['update']),caps)
    for key in ('mean_l1','gradient_norm_before_clip'):
        emit('=== TOP 5',key,'full step records ===')
        for r in sorted(steps,key=lambda r:r[key],reverse=True)[:5]:emit(json.dumps(r))
    emit('=== CPU CHECKPOINTS ===')
    audits=[]
    for name in [f'epoch{u//1000:05d}_u{u}.pt' for u in range(310000,314001,1000)]+['latest.pt']:
        path=run/name
        if not path.is_file():emit(name,'MISSING');continue
        with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        state=torch.load(path,map_location='cpu',weights_only=False);u=state['update'];sc=state['scheduler']
        receipt_path=run/f'verification-{u}.json'
        receipt=read(receipt_path) if receipt_path.is_file() else {}
        row=dict(file=name,sha256=digest,update=u,format=state.get('format'),fingerprint=state.get('fingerprint'),lr=[g['lr'] for g in state['optimizer']['param_groups']],scheduler_count=sc.get('last_epoch'),base_lrs=sc.get('base_lrs'),last_lr=sc.get('_last_lr'),milestones=dict(sc.get('milestones',{})),gamma=sc.get('gamma'),model_finite=finite(state['model']),adam_finite=finite(state['optimizer']),rng_fields=sorted(state.get('rng',{})),receipt_sha_match=digest==receipt.get('file_sha256',{}).get(name),complete_marker=(run/f'COMPLETE-{u}.json').is_file())
        audits.append(row);emit(json.dumps(row));del state
    (out/'checkpoint-audit.json').write_text(json.dumps(audits,indent=2),encoding='utf-8')
    for path in (stage/'nohup.log',stage/'auto-release.nohup.log'):
        emit('=== LOG TAIL',path.name,'===')
        if path.is_file():
            with path.open(errors='replace') as stream:emit(''.join(deque(stream,maxlen=25)))
    emit('FORENSIC_OUTPUT',out)
    emit('No training, GPU use, source writes, source checkpoint changes or shutdown attempted.')


if __name__=='__main__':main()
