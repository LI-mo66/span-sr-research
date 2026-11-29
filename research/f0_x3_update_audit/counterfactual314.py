"""Same-state short counterfactuals: legacy313957 or verified healthy313K; no long training."""
import argparse
import copy
import hashlib
import json
import random
import struct
import subprocess
import sys
from pathlib import Path

PIN='6e71b81cdcb53479233b674d35132f7233f96e64'


def sampling_oracle(train, python_state, updates):
    """Predict the historical sample/augmentation stream without GPU work or global RNG changes."""
    sizes={}
    for hr,lr in train:
        with lr.open('rb') as stream:header=stream.read(24)
        assert header[:8]==b'\x89PNG\r\n\x1a\n'
        w,h=struct.unpack('>II',header[16:24]);assert min(h,w)>=64
        sizes[str(lr)]=(h,w)
    rng=random.Random();rng.setstate(python_state)
    digest=hashlib.sha256()
    for _ in range(updates):
        rows=[]
        for _ in range(64):
            hr,lr=rng.choice(train);h,w=sizes[str(lr)]
            draws=[]
            for maximum in (h-64,w-64):
                draws.append(dict(op='randint',a=0,b=maximum,value=rng.randint(0,maximum)))
            for _ in range(3):draws.append(dict(op='random',value=rng.random()))
            rows.append(dict(hr=str(hr),lr=str(lr),draws=draws))
        digest.update(json.dumps(rows,sort_keys=True).encode())
    return digest.hexdigest(),rng.getstate()


def image_gradients(model, capture):
    """Separate per-image gradient contributions on the ORIGINAL full microbatch graph."""
    import torch
    model.load_state_dict(capture['before']['model'],strict=True);model.train()
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    direction=[capture['gradients_after_clip'][n].cuda() for n,p in named]
    total_norm=torch.stack([g.double().square().sum() for g in direction]).sum().sqrt()
    rows=[]
    count=sum(x.shape[0] for x,y in capture['batches'])
    for micro,(x,y) in enumerate(capture['batches']):
        x,y=x.cuda(),y.cuda()
        prediction=model(x)
        losses=(prediction-y).abs().mean((1,2,3))
        for index in range(len(losses)):
            gradients=torch.autograd.grad(losses[index]/count,[p for n,p in named],
                retain_graph=index+1<len(losses),allow_unused=False)
            size=torch.stack([g.double().square().sum() for g in gradients]).sum().sqrt()
            dot=torch.stack([(g.double()*d.double()).sum() for g,d in zip(gradients,direction)]).sum()
            rows.append(dict(micro=micro,index=index,l1=float(losses[index].detach()),
                gradient_contribution_norm=float(size),projection_on_total_gradient=float(dot/total_norm.clamp_min(1e-30)),
                sample=capture['samples'][micro*len(losses)+index]))
            del gradients
        del prediction,losses
    return dict(update=capture['after']['update'],total_preclip_norm=capture['row']['gradient_norm_before_clip'],
        sum_projection=sum(r['projection_on_total_gradient'] for r in rows),images=rows,
        scope='Per-image loss/64 raw-gradient contributions on full16-image microbatch graphs; signed projection onto actual total gradient. No optimizer update.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--from313k',action='store_true',help='Use verified healthy313K and reuse prior exact native reference')
    args=p.parse_args()
    project,previous,out=args.project.resolve(),args.previous.resolve(),args.output.resolve()
    assert out.is_relative_to(Path('/home/featurize/work').resolve()) and not out.exists()
    out.mkdir(parents=True)
    (out/'counterfactual314-source.py').write_bytes(Path(__file__).read_bytes())
    report=dict(status='INITIALIZING',scope='Same-state short counterfactuals only, not a final fix or long stability claim.')
    try:
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()==PIN
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=project,text=True).strip()
        sys.path.insert(0,str(project/'research/f0_x3_update_audit'))
        import audit as a
        import torch
        from cap_screen import apply_cap
        # Kept next to this delivered script, not substituted into pinned training source.
        from replay314 import equal,load_history
        assert torch.__version__=='2.2.2+cu121' and torch.cuda.is_available()
        assert '4090' in torch.cuda.get_device_name()
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=True
        torch.backends.cuda.matmul.allow_tf32=False
        torch.use_deterministic_algorithms(True)
        old=json.loads((previous/'report.json').read_text())
        assert old['status']=='EXACT_1000_UPDATE_REPLAY_AND_PNG_RECHECK_PASS'
        assert old['maximum_loss_difference']==0 and old['source_checkpoints_unchanged']
        capture_path=previous/'first-gradient.pt'
        input_hash=a.trainer.digest(capture_path)
        capture=torch.load(capture_path,map_location='cpu',weights_only=False)
        run=project/'runs/F0-X3-FRONTCAP5E4-S10-V1'
        if args.from313k:
            seed_path=run/'epoch00313_u313000.pt'
            assert a.trainer.digest(seed_path)=='4caae62a7c0415e232f66e711fc635e1ba5f06221c505ee82a6fd31b34251636'
            seed=torch.load(seed_path,map_location='cpu',weights_only=False)
            assert seed['format']=='F0-X3-frontcap-candidate-v1'
            start_update=313000
        else:
            seed=capture['previous']['before'];start_update=313957
        assert seed['update']==start_update and seed['scheduler']['last_epoch']==start_update
        assert seed['scheduler']['base_lrs']==[2e-4] and seed['scheduler']['_last_lr']==[1e-4]
        assert [g['lr'] for g in seed['optimizer']['param_groups']]==[1e-4]
        protocol=json.loads((run/'protocol.json').read_text())
        if args.from313k:
            assert seed['fingerprint']==hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
        for rel,sha in protocol['code_hashes'].items():assert a.trainer.digest(project/rel)==sha,rel
        cfg=protocol['original_cfg']
        data={name:[(Path(r['hr']),Path(r['lr'])) for r in rows] for name,rows in protocol['data'].items()}
        assert cfg['model']['upscale']==3 and cfg['hr_patch']==192 and len(data['train'])==3450
        a.trainer.SCALE=3
        cache=Path(json.loads((previous/'protocol.json').read_text())['cache'])
        # Previous job generated this cache from SHA-verified originals and exactly reproduced all updates.
        assert cache.is_dir(),'Verified replay cache missing; do not silently replace the data path'
        a.enable_cache({'train':protocol['data']['train']},cache)
        history=load_history(run/'steps.jsonl')
        assert all(u in history for u in range(start_update+1,314001))
        target_path=run/'epoch00314_u314000.pt'
        assert a.trainer.digest(target_path)=='a01f868ab308433e1936d1485ff6a56fc686b113ac7569185618da9630aaf983'
        target=torch.load(target_path,map_location='cpu',weights_only=False)
        arch,metrics=a.fusion.components()
        model=a.fusion.build_model(arch,cfg).cuda().train()
        optimizer=torch.optim.Adam((v for v in model.parameters() if v.requires_grad),lr=cfg['lr'],
                                   betas=tuple(cfg['adam_betas']),eps=cfg['adam_eps'])
        scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,cfg['milestones'],gamma=cfg['gamma'])
        def restore():
            model.load_state_dict(seed['model'],strict=True);model.train()
            optimizer.load_state_dict(copy.deepcopy(seed['optimizer']))
            scheduler.load_state_dict(copy.deepcopy(seed['scheduler']))
            a.restore(seed['rng'])
        restore()
        start_folder=out/'same-start';start_folder.mkdir()
        validation={n:pairs for n,pairs in data.items() if n!='train'}
        start_scores=(copy.deepcopy(seed['epoch_record']['metrics']) if args.from313k else
                      a.trainer.evaluate(model,validation,metrics,cfg,start_folder,313,313957))
        healthy=None
        # Find313K explicitly; do not rely on the position of mutable history rows.
        for line in (run/'epochs.jsonl').read_text().splitlines():
            if line.strip():
                row=json.loads(line)
                if row['update']==313000:healthy=row;break
        assert healthy is not None and healthy['update']==313000
        start_delta={n:start_scores[n]['psnr']-healthy['metrics'][n]['psnr'] for n in start_scores}
        a.write_json(out/'start-scores.json',dict(update=start_update,metrics=start_scores,delta_psnr_vs313k=start_delta,
            source='Verified313K checkpoint metrics; prior GPU job reproduced PNG DIV/Manga plain+x8' if args.from313k else 'Fresh same-start evaluation'))
        if any(v<-.20 for v in start_delta.values()):
            report.update(status='START_ALREADY_DEGRADED_USE_EARLIER_CHECKPOINT',start_delta=start_delta)
            return
        # Highest loss need not be the highest gradient source. Attribute without changing weights.
        attribution=image_gradients(model,capture)
        a.write_json(out/'first-gradient-image-attribution.json',attribution)
        print('FIRST_WARNING_GRADIENT_IMAGES',json.dumps(sorted(attribution['images'],
            key=lambda r:r['projection_on_total_gradient'],reverse=True)[:5]),flush=True)
        print('Gradient attribution sum/actual preclip:',attribution['sum_projection'],attribution['total_preclip_norm'],flush=True)
        plans=[('front1e4',.0001,('conv_1','block_1')),
               ('front_mid5e4',.0005,('conv_1','block_1','block_2','block_3'))]
        if not args.from313k:plans.insert(0,('reference_front5e4',.0005,('conv_1','block_1')))
        results={}
        reference_stream=None
        if args.from313k:
            reference_stream,end_state=sampling_oracle(data['train'],seed['rng']['python'],1000)
            equal(end_state,target['rng']['python'])
            print('PASS CPU sampling oracle ending state matches historical314K; native1000-update reference reused',flush=True)
        a.write_json(out/'protocol.json',dict(start=start_update,stop=314000,updates_per_case=314000-start_update,
            source_capture_sha256=input_hash,training_pin=PIN,lr=1e-4,global_gradient_clip=.1,
            source_checkpoint_sha256=(a.trainer.digest(seed_path) if args.from313k else None),
            adam_reset=False,plans=plans,architecture_changed=False,
            native_reference_replayed_this_job=not args.from313k,previous_exact_reference=str(previous),
            expected_sample_stream_sha256=reference_stream,
            scope='Two mechanistic counterfactuals, not an optimal-rho search. No automatic winner or long training.'))
        for label,rho,groups in plans:
            restore()
            folder=out/label;folder.mkdir()
            batch_stream=hashlib.sha256()
            rows=[];failure=None
            with (folder/'steps.jsonl').open('w',buffering=1) as stream:
                for update in range(start_update+1,314001):
                    before=a.snapshot(model,optimizer,scheduler,update-1,a.rng())
                    trace_rows=[]
                    def draw():
                        for micro in range(4):
                            samples=[]
                            for _ in range(16):
                                pair=random.choice(data['train']);trace=a.RandomTrace(random)
                                samples.append(a.trainer.sample(pair,192,trace))
                                trace_rows.append(dict(hr=str(pair[0]),lr=str(pair[1]),draws=trace.draws))
                            yield tuple(torch.stack([s[k] for s in samples]).cuda() for k in (0,1))
                    try:
                        value=a.step(model,optimizer,scheduler,draw())
                    except Exception:
                        a.trainer.atomic_save(dict(before=before,
                            after=a.snapshot(model,optimizer,scheduler,scheduler.last_epoch,a.rng()),
                            attempted_update=update,samples=trace_rows,diagnostic_only=True),folder/'failure.pt')
                        raise
                    batch_stream.update(json.dumps(trace_rows,sort_keys=True).encode())
                    if value.get('original_loss_guard'):
                        failure=dict(update=update,values=value);break
                    caps=apply_cap(model,before['model'],rho,groups)
                    assert optimizer.param_groups[0]['lr']==1e-4 and scheduler.last_epoch==update
                    diff=abs(value['mean_l1']-history[update]['mean_l1'])
                    if label=='reference_front5e4':assert diff<=1e-7,(update,diff)
                    row=dict(update=update,mean_l1=value['mean_l1'],micro_losses=value['micro_losses'],
                        preclip=value['gradient_norm_before_clip'],postclip=value['gradient_norm_after_clip'],caps=caps)
                    stream.write(json.dumps(row,allow_nan=False)+'\n');rows.append(row)
                    if update%(100 if args.from313k else 10)==0 or update==314000:print('CASE',label,update,'L1',row['mean_l1'],'preclip',row['preclip'],flush=True)
            if label=='reference_front5e4':assert failure is None,('Reference did not reproduce',failure)
            if failure is None:
                if label=='reference_front5e4':
                    for name,param in model.named_parameters():
                        if param.requires_grad:equal(param,target['model'][name])
                    equal(optimizer.state_dict(),target['optimizer']);equal(scheduler.state_dict(),target['scheduler'])
                    equal(a.rng(),target['rng'])
                    reference_stream=batch_stream.hexdigest()
                    print('PASS reference final weights/Adam/scheduler/RNG exact',flush=True)
                else:
                    assert batch_stream.hexdigest()==reference_stream,'Sample stream mismatch'
                    equal(a.rng(),target['rng'])
                a.trainer.atomic_save(a.snapshot(model,optimizer,scheduler,314000,a.rng()),folder/'diagnostic-end.pt')
                scores=a.trainer.evaluate(model,validation,metrics,cfg,folder,314,314000)
                delta={n:scores[n]['psnr']-start_scores[n]['psnr'] for n in scores}
            else:scores=None;delta=None
            result=dict(completed_updates=len(rows),failure=failure,metrics=scores,delta_psnr_vs_same_start=delta,
                delta_psnr_vs_native314k=({n:scores[n]['psnr']-target['epoch_record']['metrics'][n]['psnr'] for n in scores} if scores else None),
                sample_stream_sha256=batch_stream.hexdigest(),maximum_preclip=max((r['preclip'] for r in rows),default=None),
                maximum_mean_l1=max((r['mean_l1'] for r in rows),default=None))
            results[label]=result
            a.write_json(out/'comparison.json',dict(start=start_scores,start_update=start_update,
                native314k=target['epoch_record']['metrics'],start_delta_vs313k=start_delta,results=results))
            print('CASE_FINISHED',label,json.dumps(result),flush=True)
        assert a.trainer.digest(capture_path)==input_hash
        if args.from313k:
            assert a.trainer.digest(seed_path)=='4caae62a7c0415e232f66e711fc635e1ba5f06221c505ee82a6fd31b34251636'
        assert a.trainer.digest(target_path)=='a01f868ab308433e1936d1485ff6a56fc686b113ac7569185618da9630aaf983'
        report.update(status='COUNTERFACTUALS_COMPLETE_REVIEW_REQUIRED',source_unchanged=True,
                      start_update=start_update,reference_exact=True,native_reference_replayed_this_job=not args.from313k,
                      results=results)
    except Exception as error:
        report.update(status='FAILED_REVIEW_REQUIRED',error=repr(error));raise
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print('COUNTERFACTUAL314_REPORT',json.dumps(report),flush=True)


if __name__=='__main__':main()
