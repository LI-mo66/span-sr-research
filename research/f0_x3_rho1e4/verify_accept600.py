"""CPU acceptance and LR boundary fixtures; no training or release."""
import copy
from types import SimpleNamespace
import accept600_continue800 as m
import guarded360 as g
import watch_functional_release as w


def main():
    history=[dict(update=u,metrics={n:dict(psnr=30.+u/1e7,ssim=.9) for n in m.c.LABELS}) for u in range(360000,600001,1000)]
    review=m.quality_review(history)
    assert not review['stops'] and review['selected_update']==600000
    bad=copy.deepcopy(history)
    for row in bad:
        if row['update']>=591000: row['metrics']['Manga109_x8']['psnr']-=.5
    assert any(r['dataset']=='Manga109_x8' for r in m.quality_review(bad)['stops'])
    incomplete=history[:-1]
    try: m.quality_review(incomplete)
    except AssertionError: pass
    else: raise AssertionError('Incomplete600K history accepted')
    state=dict(format=g.FORMAT,fingerprint='fixture',update=600000,epoch=600,
        scheduler=dict(last_epoch=600000,base_lrs=[2e-4],gamma=.5,milestones={200000:1,400000:1,600000:1,800000:1},_last_lr=[2.5e-5]),
        optimizer=dict(param_groups=[dict(lr=2.5e-5)],state={i:dict(step=600000) for i in range(272)}),
        rng={k:None for k in ('python','numpy','torch','cuda')},model={},epoch_record=history[-1])
    t=SimpleNamespace(expected_lr=w.expected_lr,finite=m.c.finite)
    m.check_adam(state,t,g,'fixture')
    bad=copy.deepcopy(state); bad['optimizer']['state'][0]['step']=599999
    try: m.check_adam(bad,t,g,'fixture')
    except AssertionError: pass
    else: raise AssertionError('Stale Adam counter accepted')
    for u,before,after in ((600000,5e-5,2.5e-5),(600001,2.5e-5,2.5e-5),(800000,2.5e-5,1.25e-5)):
        assert w.expected_lr(u-1)==before and w.expected_lr(u)==after
    print('PASS accept600: complete241 evaluations; same-weight selection; reject quality collapse/missing records/stale Adam;600K and800K original LR boundaries. No GPU/release.')


if __name__=='__main__': main()
