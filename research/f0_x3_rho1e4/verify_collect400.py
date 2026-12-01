"""CPU fixtures for result collection; no server state, GPU or shutdown calls."""
import copy
import json
from pathlib import Path
import tempfile

import collect400_cpu as c


def lr(u): return 2e-4*.5**sum(u>=v for v in (200000,400000,600000,800000))


def rejected(fn):
    try: fn()
    except AssertionError: return
    raise AssertionError('Invalid collector input accepted')


def step(u):
    grad=1.2 if u==371001 else .03
    return dict(update=u,mean_l1=.02,micro_losses=[.02]*4,lr_used=[lr(u-1)],lr_after=[lr(u)],
        gradient_norm_before_clip=grad,gradient_norm_after_clip=.0999999 if grad>.1 else grad,
        clip_applied=grad>.1,preclip_warning=grad>1,fixed_probe_before=.03,fixed_probe_after=.02999,
        caps=[dict(group=n,rho=1e-4,parameter_norm=p,applied_delta_norm=p*1e-4,scale=.5,cap_active=True)
            for n,p in (('conv_1',10.),('block_1',30.))])


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'steps.jsonl'
        with path.open('w') as f:
            for u in range(360001,400001): f.write(json.dumps(step(u))+'\n')
        s=c.step_summary(path,lr)
        assert s['count']==40000 and len(s['bins'])==40 and s['warning_updates']==[371001]
        assert s['lr_used']=={'[0.0001]':40000}
        assert s['lr_after']=={'[0.0001]':39999,'[5e-05]':1}
        assert s['top_preclip'][0][:2]==(1.2,371001)
        assert all(v['count']==40000 and v['active']==40000 for v in s['caps'].values())
        row=step(400000); row['lr_used']=[5e-5]; path.write_text(json.dumps(row)+'\n')
        rejected(lambda:c.step_summary(path,lr,399999,400000))
        row=step(400000); row['caps'][0]['applied_delta_norm']=1.; path.write_text(json.dumps(row)+'\n')
        rejected(lambda:c.step_summary(path,lr,399999,400000))
        path.write_text(json.dumps(step(400000))+'\n')
        rejected(lambda:c.step_summary(path,lr,399998,400000))
    history=[]
    for u in range(360000,400001,1000):
        metrics={name:dict(psnr=30.,ssim=.9) for name in c.LABELS}
        metrics['DIV2K_valid']['psnr']=31. if u in (370000,371000) else 30.
        metrics['Set5_x8']['psnr']=50. if u==399000 else 30.
        history.append(dict(update=u,metrics=metrics))
    assert c.metric_summary(history)['update']==370000
    bad=copy.deepcopy(history); del bad[0]['metrics']['Manga109_x8']
    rejected(lambda:c.metric_summary(bad))
    bad=copy.deepcopy(history); bad[0]['metrics']['Set5']['psnr']='bad'
    rejected(lambda:c.metric_summary(bad))
    print('PASS collector CPU fixtures:40000 steps,400K LR boundary, warning/cap aggregation; reject gaps/badLR/badcap;41 evaluations, earliest DIV tie, ignore conflicting test-set best, reject missing/non-numeric metrics. No GPU or shutdown.',flush=True)


if __name__=='__main__': main()
