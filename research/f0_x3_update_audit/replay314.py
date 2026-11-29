"""One isolated 313K..314K replay; no rescue, parameter intervention or long training."""
import argparse
import copy
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

PIN = '6e71b81cdcb53479233b674d35132f7233f96e64'
START_SHA = '4caae62a7c0415e232f66e711fc635e1ba5f06221c505ee82a6fd31b34251636'
END_SHA = 'a01f868ab308433e1936d1485ff6a56fc686b113ac7569185618da9630aaf983'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_history(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    updates = [r['update'] for r in rows]
    assert updates == sorted(set(updates)), 'Duplicate/unordered history'
    return {r['update']: r for r in rows}


def equal(left, right):
    import numpy as np
    import torch
    if torch.is_tensor(left):
        assert torch.equal(left.detach().cpu(), right.detach().cpu())
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for x, y in zip(left, right):
            equal(x, y)
    else:
        assert left == right


def applied_changes(model, before):
    import torch
    rows = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        delta = p.detach().double() - before[name].double()
        pn = float(before[name].double().norm())
        dn = float(delta.norm())
        rows.append(dict(name=name, parameter_norm=pn, applied_delta_norm=dn,
                         relative_update=dn/max(pn, 1e-30), absmax=float(delta.abs().max())))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    args = p.parse_args()
    project, out = args.project.resolve(), args.output.resolve()
    assert out.is_relative_to(Path('/home/featurize/work').resolve())
    assert not out.exists(), 'Diagnostic output must be new'
    out.mkdir(parents=True)
    (out/'replay314-source.py').write_bytes(Path(__file__).read_bytes())
    status = 'INITIALIZING'
    last = 313000
    report = dict(status=status, start=313000, maximum_stop=314000,
                  scope='Reproduction and frozen-state diagnostics only; no fix or long training.')
    try:
        assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=project, text=True).strip() == PIN
        assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=project, text=True).strip()
        sys.path.insert(0, str(project/'research/f0_x3_update_audit'))
        import audit as a
        import torch
        from cap_screen import apply_cap
        from follow_on import rollback_sweep, batch_score
        assert torch.__version__ == '2.2.2+cu121' and torch.cuda.is_available()
        assert '4090' in torch.cuda.get_device_name()
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        run = project/'runs/F0-X3-FRONTCAP5E4-S10-V1'
        paths = [run/'epoch00313_u313000.pt', run/'epoch00314_u314000.pt']
        expected_hashes = [START_SHA, END_SHA]
        assert shutil.disk_usage(out).free > 3*1024**3
        for path, sha in zip(paths, expected_hashes):
            assert a.trainer.digest(path) == sha, str(path)
        protocol = read(run/'protocol.json')
        assert protocol['rho'] == .0005 and protocol['gradient_clip'] == .1
        assert protocol['groups'] == ['conv_1', 'block_1'] and protocol['optimizer_reset'] is False
        for rel, sha in protocol['code_hashes'].items():
            assert a.trainer.digest(project/rel) == sha, rel
        fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        cfg, manifests = protocol['original_cfg'], protocol['data']
        assert cfg['model']['upscale'] == 3 and cfg['hr_patch'] == 192
        assert cfg['micro_batch'] == 16 and cfg['effective_batch'] == 64 and cfg['loader_workers'] == 0
        history = load_history(run/'steps.jsonl')
        assert all(u in history for u in range(313001, 314001))
        # Frozen manifest order is the exact historical training population.
        data = {name: [(Path(r['hr']), Path(r['lr'])) for r in rows]
                for name, rows in manifests.items()}
        assert len(data['train']) == 3450
        a.trainer.SCALE = 3
        for name, rows in manifests.items():
            if name not in ('train', 'DIV2K_valid', 'Manga109'):
                continue
            for row in rows:
                for side in ('hr', 'lr'):
                    assert a.trainer.digest(Path(row[side])) == row[side+'_sha256']
            print('PASS original PNG hashes', name, len(rows), flush=True)
        states = [torch.load(path, map_location='cpu', weights_only=False) for path in paths]
        for state, u in zip(states, (313000, 314000)):
            assert state['format'] == 'F0-X3-frontcap-candidate-v1'
            assert state['fingerprint'] == fingerprint and state['update'] == u
            assert state['scheduler']['last_epoch'] == u
            assert state['scheduler']['base_lrs'] == [2e-4]
            assert state['scheduler']['_last_lr'] == [1e-4]
            assert [g['lr'] for g in state['optimizer']['param_groups']] == [1e-4]
        arch, metrics = a.fusion.components()
        model = a.fusion.build_model(arch, cfg).cuda().train()
        assert not any(isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout,
                                      torch.nn.Dropout2d, torch.nn.Dropout3d)) for m in model.modules())
        rechecks = {}
        # This process has no enabled cache yet: evaluate directly decoded PNGs.
        for state, label in zip(states, ('healthy313', 'degraded314')):
            model.load_state_dict(state['model'], strict=True)
            folder = out/label
            folder.mkdir()
            observed = a.trainer.evaluate(model, {n: data[n] for n in ('DIV2K_valid', 'Manga109')},
                                          metrics, cfg, folder, state['update']//1000, state['update'])
            rechecks[label] = observed
            differences = {n: {k: observed[n][k]-state['epoch_record']['metrics'][n][k]
                               for k in ('psnr', 'ssim')} for n in observed}
            a.write_json(out/'png-recheck.json', dict(scores=rechecks, last_differences=differences))
            assert all(abs(v) < 2e-6 for d in differences.values() for v in d.values()), (
                'PNG_RECHECK_MISMATCH: inspect evaluation/data before optimizer attribution', differences)
            print('PASS PNG metrics reproduction', label, flush=True)
        # A new cache, built only from the SHA-verified training originals.
        assert not args.cache.exists(), 'Use a new diagnostic cache, do not reuse unverified npy files'
        a.enable_cache({'train': manifests['train']}, args.cache)
        model.load_state_dict(states[0]['model'], strict=True)
        model.train()
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=cfg['lr'],
                                     betas=tuple(cfg['adam_betas']), eps=cfg['adam_eps'])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, cfg['milestones'], gamma=cfg['gamma'])
        optimizer.load_state_dict(states[0]['optimizer'])
        scheduler.load_state_dict(states[0]['scheduler'])
        private = random.Random(12345)
        fixed_samples = [a.trainer.sample(private.choice(data['train']), 192, private) for _ in range(4)]
        fixed = tuple(torch.stack([s[k] for s in fixed_samples]).cuda() for k in (0, 1))
        a.restore(states[0]['rng'])
        a.write_json(out/'protocol.json', dict(training_pin=PIN,
                     diagnostic_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), source_sha256=START_SHA,
                     target_sha256=END_SHA, fingerprint=fingerprint, start=313000, stop=314000,
                     lr=1e-4, clip=.1, rho=.0005, cache=str(args.cache), no_parameter_intervention=True,
                     observation='All proposed/applied updates; per-image actual losses; first-gradient warning and peak-gradient snapshots.'))
        current_target = None
        per_image = []
        def observe(module, inputs, prediction):
            if current_target is not None:
                with torch.no_grad():
                    per_image.append((prediction.detach()-current_target).abs().mean((1, 2, 3)).cpu().tolist())
        handle = model.register_forward_hook(observe)
        captures = {}
        previous = None
        max_difference, peak_gradient = 0., -1.
        with (out/'observations.jsonl').open('w', buffering=1) as stream:
            for update in range(313001, 314001):
                before = a.snapshot(model, optimizer, scheduler, update-1, a.rng())
                batches, samples_log = [], []
                per_image.clear()
                def draw():
                    nonlocal current_target
                    for micro in range(4):
                        samples = []
                        for _ in range(16):
                            pair = random.choice(data['train'])
                            trace = a.RandomTrace(random)
                            samples.append(a.trainer.sample(pair, 192, trace))
                            samples_log.append(dict(micro=micro, hr=str(pair[0]), lr=str(pair[1]), draws=trace.draws))
                        cpu = tuple(torch.stack([s[k] for s in samples]) for k in (0, 1))
                        batches.append(cpu)
                        device = tuple(t.cuda() for t in cpu)
                        current_target = device[1]
                        yield device
                        current_target = None
                probe_before = a.probe(model, fixed)
                value = a.step(model, optimizer, scheduler, draw())
                assert not value.get('original_loss_guard'), value
                caps = apply_cap(model, before['model'], .0005)
                probe_after = a.probe(model, fixed)
                difference = abs(value['mean_l1']-history[update]['mean_l1'])
                max_difference = max(max_difference, difference)
                # Compare existing independent observables before diagnosing newly observed ones.
                if (difference > 1e-7 or abs(probe_before-history[update]['fixed_probe_before']) > 1e-7
                        or abs(probe_after-history[update]['fixed_probe_after']) > 1e-7):
                    a.trainer.atomic_save(dict(before=before,
                        after=a.snapshot(model, optimizer, scheduler, update, a.rng()),
                        batches=batches, samples=samples_log, fixed_probe=fixed), out/'first-divergence.pt')
                assert difference <= 1e-7, ('HISTORY_LOSS_MISMATCH', update, difference)
                assert abs(probe_before-history[update]['fixed_probe_before']) <= 1e-7
                assert abs(probe_after-history[update]['fixed_probe_after']) <= 1e-7
                last = update
                proposed = value.pop('changes')
                gradients = value.pop('gradients_after_clip')
                applied = applied_changes(model, before['model'])
                row = dict(update=update, history_loss_difference=difference, fixed_probe_before=probe_before,
                           fixed_probe_after=probe_after, caps=caps, per_image_l1=copy.deepcopy(per_image),
                           proposed_updates=proposed, applied_updates=applied, **value)
                stream.write(json.dumps(row, allow_nan=False)+'\n')
                gradient = value['gradient_norm_before_clip']
                tags = []
                if gradient > 1. and 'first-gradient' not in captures:
                    tags.append('first-gradient')
                if gradient > peak_gradient and gradient > 1.:
                    tags.append('peak-gradient')
                if tags:
                    frozen = dict(before=before, after=a.snapshot(model, optimizer, scheduler, update, a.rng()),
                                  previous=previous, batches=batches, samples=samples_log, fixed_probe=fixed,
                                  row=row, gradients_after_clip=gradients)
                    for tag in tags:
                        a.trainer.atomic_save(frozen, out/(tag+'.pt'))
                        captures[tag] = update
                peak_gradient = max(peak_gradient, gradient)
                previous = dict(before=before, batches=batches, samples=samples_log, update=update)
                if update % 100 == 0 or tags:
                    print('REPLAY', update, 'loss', value['mean_l1'], 'historical_diff', difference,
                          'preclip', gradient, 'captures', tags, flush=True)
                del value, gradients
        handle.remove()
        expected = states[1]
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                equal(parameter, expected['model'][name])
        equal(optimizer.state_dict(), expected['optimizer'])
        equal(scheduler.state_dict(), expected['scheduler'])
        equal(a.rng(), expected['rng'])
        print('PASS final314K trainable weights, Adam, scheduler and RNG exactly match historical checkpoint', flush=True)
        report.update(status='EXACT_1000_UPDATE_REPLAY_AND_PNG_RECHECK_PASS', last_update=last,
                      maximum_loss_difference=max_difference, captures=captures, peak_preclip_gradient=peak_gradient)
        # Posthoc work begins only after exact trajectory verification. Never feed back into replay.
        groups = ['conv_1']+[f'block_{i}' for i in range(1, 7)]+['conv_2', 'conv_cat', 'upsampler', 'image_residual', 'image_gate']
        sweeps = {}
        hooks = a.FeatureTrace(model)
        for tag in captures:
            capture = torch.load(out/(tag+'.pt'), map_location='cpu', weights_only=False)
            pair = capture['batches']
            sweeps[tag] = dict(update=capture['after']['update'])
            transitions = [('current', capture['before'], capture['after'])]
            if capture['previous'] is not None:
                transitions.append(('preceding', capture['previous']['before'], capture['before']))
            for label, left, right in transitions:
                sweeps[tag][label] = rollback_sweep(model, left['model'], right['model'], pair, groups, 'cuda')
            activations = {}
            for label in ('before', 'after'):
                model.load_state_dict(capture[label]['model'], strict=True)
                hooks.enabled = True
                hooks.rows = []
                score = batch_score(model, pair, 'cuda')
                hooks.enabled = False
                activations[label] = dict(l1=score, features=hooks.rows)
            a.write_json(out/(tag+'-features.json'), activations)
        a.write_json(out/'frozen-rollback.json', sweeps)
        report['rollback_scope'] = 'Frozen dependence/sensitivity only; not proof of a unique cause or training benefit.'
        for path, sha in zip(paths, expected_hashes):
            assert a.trainer.digest(path) == sha
        report['source_checkpoints_unchanged'] = True
    except Exception as error:
        report.update(status='FAILED_REVIEW_REQUIRED', last_update=last, error=repr(error))
        raise
    finally:
        (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print('REPLAY314_REPORT', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
