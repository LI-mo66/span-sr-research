"""CPU fixture checks for external artifact audit; no real-weight accuracy claim."""
import copy
import hashlib
import json
from pathlib import Path
import random
import tempfile
import numpy as np
import torch
import train as t
from continue400 import audit_run,sha


def fixture(endpoint):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        run=Path(tmp)
        protocol={'fixture':True};(run/'protocol.json').write_text(json.dumps(protocol))
        fp=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
        history=[]
        for u in range(314000,endpoint+1,1000):
            metrics={n+s:dict(psnr=30.+(.01 if u==317000 else 0.),ssim=.9)
                for n in ('DIV2K_valid','Set5','Set14','B100','Urban100','Manga109') for s in ('','_x8')}
            history.append(dict(update=u,metrics=metrics))
        (run/'epochs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
        (run/'steps.jsonl').write_text(''.join(json.dumps(dict(update=u,mean_l1=.02))+'\n' for u in range(314001,endpoint+1)))
        (run/'parameter-updates.jsonl').write_text(''.join(json.dumps(dict(update=u,parameters=[]))+'\n' for u in range(314001,endpoint+1)))
        state=dict(format=t.FORMAT,fingerprint=fp,update=endpoint,epoch=endpoint//1000,epoch_record=history[-1],
            model={'w':torch.tensor([1.])},optimizer=dict(param_groups=[dict(lr=t.expected_lr(endpoint))],state={}),
            scheduler=dict(last_epoch=endpoint,base_lrs=[2e-4],_last_lr=[t.expected_lr(endpoint)],
                milestones={200000:1,400000:1,600000:1,800000:1},gamma=.5),
            rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=[]))
        torch.save(state,run/'latest.pt');torch.save(state,run/f'epoch{endpoint//1000:05d}_u{endpoint}.pt')
        (run/'reference314k.json').write_text(json.dumps(history[0]['metrics']))
        (run/f'COMPLETE-{endpoint}.json').write_text(json.dumps(dict(update=endpoint)))
        report=dict(status=f'COMPLETE_{endpoint//1000}K_REVIEW_REQUIRED_NO_SHUTDOWN',update=endpoint,
            source_unchanged=True,stop_reason=None,fixed_end_metrics=history[-1]['metrics'],
            selected_update=317000,selected_metrics=history[3]['metrics'])
        (run/'report.json').write_text(json.dumps(report))
        names=['latest.pt',f'epoch{endpoint//1000:05d}_u{endpoint}.pt','epochs.jsonl','steps.jsonl',
            'parameter-updates.jsonl','protocol.json','reference314k.json']
        def receipt():
            (run/f'verification-{endpoint}.json').write_text(json.dumps(dict(status='PASS',as_of_update=endpoint,
                file_sha256={n:sha(run/n) for n in names})))
        receipt()
        assert audit_run(t,run,endpoint)['selected_update']==317000
        if endpoint==400000:
            wrong=copy.deepcopy(state)
            wrong['optimizer']['param_groups'][0]['lr']=1e-4
            wrong['scheduler']['_last_lr']=[1e-4]
            torch.save(wrong,run/'latest.pt');receipt()
            try:audit_run(t,run,endpoint)
            except AssertionError:pass
            else:raise AssertionError('Wrong 400K boundary learning rate accepted')
            torch.save(state,run/'latest.pt');receipt()
        original=(run/'steps.jsonl').read_text()
        (run/'steps.jsonl').write_text(original+' ')
        try:audit_run(t,run,endpoint)
        except AssertionError:pass
        else:raise AssertionError('Hash corruption accepted')
        (run/'steps.jsonl').write_text(original.replace('{"update": 314010, "mean_l1": 0.02}\n',''))
        receipt()
        try:audit_run(t,run,endpoint)
        except AssertionError:pass
        else:raise AssertionError('Journal gap accepted after rehash')
        (run/'steps.jsonl').write_text(original);receipt()
        report['update']=319000;(run/'report.json').write_text(json.dumps(report))
        try:audit_run(t,run,endpoint)
        except AssertionError:pass
        else:raise AssertionError('Mismatched report accepted')
    print('PASS CPU fixture',endpoint,'full state, hashes, history, rejected corruption/gaps/report errors',flush=True)


def main():
    fixture(340000)
    fixture(400000)
    assert t.expected_lr(399999)==1e-4 and t.expected_lr(400000)==5e-5
    print('PASS 400K saved-state LR boundary; no GPU or real training',flush=True)


if __name__=='__main__':main()
