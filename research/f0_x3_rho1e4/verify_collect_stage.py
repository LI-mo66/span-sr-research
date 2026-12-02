"""CPU fixtures for500K/550K stage summaries. No real weights or GPU."""
import json
from pathlib import Path
import tempfile

import collect400_cpu as c
import collect_stage_cpu as s


def lr(u): return 2e-4*.5**sum(u>=v for v in (200000,400000,600000,800000))


def record(u):
    pre=1.3 if u==450100 else .03
    return dict(update=u,mean_l1=.02,micro_losses=[.02]*4,lr_used=[lr(u-1)],lr_after=[lr(u)],
        gradient_norm_before_clip=pre,gradient_norm_after_clip=.099999 if pre>.1 else pre,
        preclip_warning=pre>1,clip_applied=pre>.1,fixed_probe_before=.03,fixed_probe_after=.0299,
        caps=[dict(group=n,rho=1e-4,parameter_norm=p,applied_delta_norm=p*1e-4,scale=.7,cap_active=True)
            for n,p in (('conv_1',10.),('block_1',30.))])


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'steps.jsonl'
        with path.open('w') as f:
            for u in range(360001,500001): f.write(json.dumps(record(u))+'\n')
        total=c.step_summary(path,lr,start=360000,end=500000)
        stage=c.summarize_step_records((r for r in c.rows(path) if r['update']>400000),lr,400000,500000)
        assert total['count']==140000 and stage['count']==100000
        assert stage['lr_used']=={'[5e-05]':100000} and stage['warning_updates']==[450100]
        assert total['boundaries'][400000]['lr_used']==[1e-4] and total['boundaries'][400001]['lr_used']==[5e-5]
        assert stage['boundaries'][500000]['lr_after']==[5e-5]
    history=[]
    for u in range(360000,550001,1000):
        metrics={name:dict(psnr=30.,ssim=.9) for name in c.LABELS}
        metrics['DIV2K_valid']['psnr']=31. if u in (392000,490000) else 30.
        metrics['Set5_x8']['psnr']=50. if u==499000 else 30.
        history.append(dict(update=u,metrics=metrics))
    h500=[r for r in history if r['update']<=500000]
    assert c.metric_summary(h500,end=500000)['update']==392000
    assert len(s.stage_windows(h500,400000,500000))==10
    assert len(s.stage_windows(history,500000,550000))==5
    assert c.metric_summary(history,end=550000)['update']==392000
    print('PASS CPU stage fixtures:140K cumulative/100K new records;5e-5 throughout400001-500000; warning filtering;400K boundary;141/191 complete metric rows;10/5 windows; earliest DIV tie and same-weight selection. No GPU or training.',flush=True)


if __name__=='__main__': main()
