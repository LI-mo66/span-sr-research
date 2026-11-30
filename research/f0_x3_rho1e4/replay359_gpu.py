"""Isolated 359620 warning replay; never resumes or edits the production run."""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
PIN = '97c6c88045d0f93625fb812b121c614dcdc9e54a'
FAILURE_SHA = '5b2fa19b79239f2ac6a596dacc73606ff14dd26a99f75e6f51c320c0bf5d4ad2'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


def set_status(out, value):
    (out / 'status.txt').write_text(value + '\n', encoding='utf-8')
    print('STATUS', value, flush=True)


def load_native(project):
    spec = importlib.util.spec_from_file_location('pinned_rho_train', project / 'research/f0_x3_rho1e4/train.py')
    t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
    return t


def actual_step(t, model, opt, scheduler, batches):
    before = copy.deepcopy(model.state_dict())
    value = t.a.step(model, opt, scheduler, batches)
    assert not value.get('original_loss_guard'), value
    caps = t.apply_cap(model, before, t.RHO, t.GROUPS)
    return value, caps


def attribution(t, model, batches, clipped, preclip, device):
    """Per-image contributions reconstruct native accumulated gradients, no steps."""
    import torch
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert set(clipped) == {n for n, _ in named}
    count = sum(x.shape[0] for x, _ in batches)
    factor = min(1., .1 / (preclip + 1e-6))
    reference = {n: clipped[n].to(device).double() / factor for n, _ in named}
    total = {n: torch.zeros_like(g) for n, g in reference.items()}
    reference_sq = sum(float(g.square().sum()) for g in reference.values())
    rows = []
    for micro, (x, y) in enumerate(batches):
        prediction = model(x.to(device)); target = y.to(device)
        losses = (prediction - target).abs().mean((1, 2, 3))
        for image in range(x.shape[0]):
            grads = torch.autograd.grad(losses[image] / count, [p for _, p in named],
                                        retain_graph=image + 1 < x.shape[0])
            dot = norm_sq = front_sq = 0.
            for (name, _), grad in zip(named, grads):
                g = grad.detach().double(); total[name].add_(g)
                squared = float(g.square().sum()); norm_sq += squared
                dot += float((g * reference[name]).sum())
                if name.split('.')[0] in t.GROUPS: front_sq += squared
            rows.append(dict(micro=micro, image=image, l1=float(losses[image].detach()),
                accumulated_gradient_norm=math.sqrt(norm_sq), front_gradient_norm=math.sqrt(front_sq),
                signed_contribution_to_total=dot / max(reference_sq, 1e-30)))
        del prediction, target, losses, grads
    error_sq = sum(float((total[n] - reference[n]).square().sum()) for n in total)
    relative_error = math.sqrt(error_sq / max(reference_sq, 1e-30))
    assert relative_error < 2e-3, ('Attribution reconstruction mismatch', relative_error)
    return dict(rows=rows, relative_reconstruction_error=relative_error,
        summed_signed_contributions=sum(r['signed_contribution_to_total'] for r in rows),
        scope='Each per-image gradient includes 1/effective_batch. Signed contributions can be negative; not causal proof.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); project, out = args.project.resolve(), args.output.resolve()
    assert out.is_relative_to(Path('/home/featurize/work').resolve())
    assert not (out / 'protocol.json').exists(), 'Use a new diagnostic output'
    out.mkdir(parents=True, exist_ok=True)
    report = dict(status='INITIALIZING', scope='Diagnostic only; architecture/LR/clip/rho unchanged; gradient>1 is observed, not a production guard change.')
    try:
        import fcntl
        lockpath = Path('/home/featurize/span-x4-runtime/logs/server-gpu.lock')
        lockpath.parent.mkdir(parents=True, exist_ok=True)
        with lockpath.open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
            assert not busy, ('GPU_BUSY', busy)
            assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=project, text=True).strip() == PIN
            assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=project, text=True).strip()
            t = load_native(project); a = t.a
            import torch
            assert torch.__version__ == '2.2.2+cu121' and torch.cuda.is_available()
            assert '4090' in torch.cuda.get_device_name()
            torch.set_num_threads(2)
            torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = True; torch.backends.cuda.matmul.allow_tf32 = False
            torch.use_deterministic_algorithms(True)
            run = project / 'runs/F0-X3-RHO1E4-U320K-01-R1'
            source_paths = [run / n for n in ('failure.pt', 'latest.pt', 'protocol.json', 'epochs.jsonl', 'steps.jsonl', 'ANOMALY.json')]
            source_hashes = {str(path): sha(path) for path in source_paths}
            assert source_hashes[str(run / 'failure.pt')] == FAILURE_SHA
            protocol = read(run / 'protocol.json')
            assert protocol['rho'] == 1e-4 and protocol['groups'] == ['conv_1', 'block_1']
            assert protocol['gradient_clip'] == .1 and protocol['optimizer_reset'] is False
            for name, digest in protocol['code_hashes'].items(): assert sha(project / name) == digest, name
            f = torch.load(run / 'failure.pt', map_location='cpu', weights_only=False)
            assert f['attempted_update'] == 359620 and f['before']['update'] == 359619 and f['after']['update'] == 359620
            cfg, manifests = protocol['original_cfg'], protocol['data']
            assert cfg['arm'] == 'F0' and cfg['model']['upscale'] == 3 and cfg['hr_patch'] == 192
            assert cfg['micro_batch'] == 16 and cfg['effective_batch'] == 64 and cfg['loader_workers'] == 0
            assert cfg['self_ensemble'] is True and cfg['crop_border'] == 3
            assert len(f['batches']) == 4 and len(f['samples']) == 64
            a.trainer.SCALE = 3
            data = {name: [(Path(r['hr']), Path(r['lr'])) for r in rows] for name, rows in manifests.items()}
            assert len(data['train']) == 3450
            set_status(out, 'VERIFYING_ORIGINAL_PNG_HASHES')
            for name, rows in manifests.items():
                for row in rows:
                    for side in ('hr', 'lr'): assert sha(Path(row[side])) == row[side + '_sha256'], row[side]
                print('PASS_ORIGINAL_PNG_SHA', name, len(rows), flush=True)
            # Intentionally do not enable image caches: real PNGs and saved tensors independently agree below.
            write(out / 'protocol.json', dict(training_pin=PIN, source_hashes=source_hashes,
                diagnostic_sha256=sha(Path(__file__)), start=359619, attempted_trigger=359620, stop=360000,
                clip=.1, rho=1e-4, groups=list(t.GROUPS), lr=1e-4, optimizer_reset=False,
                architecture_changed=False, direct_png=True,
                warning='Gradient>1 recorded only in this isolated diagnostic; production sources and guard remain unchanged.'))
            arch, metrics = a.fusion.components()
            model = a.fusion.build_model(arch, cfg).cuda().train()
            assert not any(isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout,
                torch.nn.Dropout2d, torch.nn.Dropout3d)) for m in model.modules())
            opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=cfg['lr'],
                betas=tuple(cfg['adam_betas']), eps=cfg['adam_eps'])
            scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, cfg['milestones'], gamma=cfg['gamma'])
            fixed = tuple(v.cuda() for v in f['fixed_probe'])

            def restore(state):
                model.load_state_dict(state['model'], strict=True); model.train()
                opt.load_state_dict(copy.deepcopy(state['optimizer']))
                scheduler.load_state_dict(copy.deepcopy(state['scheduler'])); a.restore(state['rng'])

            def draw(batches, samples_log):
                for micro in range(4):
                    samples = []
                    for _ in range(16):
                        pair = random.choice(data['train']); trace = a.RandomTrace(random)
                        samples.append(a.trainer.sample(pair, 192, trace))
                        samples_log.append(dict(micro=micro, hr=str(pair[0]), lr=str(pair[1]), draws=trace.draws))
                    batch = tuple(torch.stack([s[k] for s in samples]) for k in (0, 1))
                    batches.append(batch); yield tuple(v.cuda() for v in batch)

            def batch_losses(batches):
                result = []
                with torch.no_grad():
                    for x, y in batches: result.extend((model(x.cuda()) - y.cuda()).abs().mean((1, 2, 3)).cpu().tolist())
                return result

            def evaluate_state(state, label, names):
                restore(state); folder = out / label; folder.mkdir()
                scores = a.trainer.evaluate(model, {n: data[n] for n in names}, metrics, cfg,
                    folder, state['update'] // 1000, state['update'])
                assert t.finite(scores)
                for name, param in model.named_parameters():
                    if param.requires_grad: t.equal(param, state['model'][name])
                t.equal(opt.state_dict(), state['optimizer']); t.equal(scheduler.state_dict(), state['scheduler'])
                restore(state)
                write(folder / 'scores.json', scores)
                return scores

            set_status(out, 'EXACT_TRIGGER_REPLAY')
            restore(f['before']); batches = []; samples_log = []
            value, caps = actual_step(t, model, opt, scheduler, draw(batches, samples_log))
            t.equal(batches, f['batches']); t.equal(samples_log, f['samples'])
            t.equal(model.state_dict(), f['after']['model']); t.equal(opt.state_dict(), f['after']['optimizer'])
            t.equal(scheduler.state_dict(), f['after']['scheduler']); t.equal(a.rng(), f['after']['rng'])
            t.equal(value, f['values']); t.equal(caps, f['caps'])
            report['exact_trigger_replay'] = True
            print('PASS_EXACT_TRIGGER model/Adam/scheduler/RNG/batches/gradients/caps all exact', flush=True)
            set_status(out, 'FROZEN_BEFORE_AFTER_AND_PER_IMAGE_ATTRIBUTION')
            frozen = {}
            for name in ('before', 'after'):
                restore(f[name]); losses = batch_losses(f['batches'])
                frozen[name] = dict(mean_l1=statistics.mean(losses), per_image_l1=losses, fixed_probe=a.probe(model, fixed))
            write(out / 'frozen-batch.json', frozen); report['frozen_batch'] = frozen
            print('FROZEN_BATCH', json.dumps(frozen), flush=True)
            restore(f['before'])
            attributed = attribution(t, model, f['batches'], f['values']['gradients_after_clip'],
                f['values']['gradient_norm_before_clip'], 'cuda')
            for row in attributed['rows']:
                row['sample'] = f['samples'][row['micro'] * 16 + row['image']]
            write(out / 'per-image-gradients.json', attributed)
            report['attribution_reconstruction_error'] = attributed['relative_reconstruction_error']
            report['top_gradient_samples'] = sorted(attributed['rows'],
                key=lambda r: r['signed_contribution_to_total'], reverse=True)[:8]
            print('PER_IMAGE_GRADIENT_TOP8', json.dumps(report['top_gradient_samples']), flush=True)
            for name in ('before', 'after'):
                set_status(out, 'EVALUATING_FROZEN_' + name.upper())
                report[name + '_metrics'] = evaluate_state(f[name], 'frozen-' + name, ('DIV2K_valid', 'Manga109'))
            delta = {name: report['after_metrics'][name]['psnr'] - score['psnr'] for name, score in report['before_metrics'].items()}
            report['single_step_delta_psnr'] = delta
            write(out / 'frozen-report.json', report)
            print('SINGLE_STEP_DELTA_PSNR', json.dumps(delta), flush=True)
            if any(delta[n] < (-.10 if n.startswith('Manga') else -.05) for n in delta):
                report['status'] = 'SINGLE_STEP_QUALITY_DAMAGE_REVIEW_REQUIRED'
                report['update'] = 359620
            else:
                set_status(out, 'ISOLATED_UNCHANGED_UPDATES_359621_TO_360000')
                restore(f['after']); update = 359620
                losses = []
                with (run / 'steps.jsonl').open() as stream:
                    for line in stream:
                        if line.strip():
                            row = json.loads(line)
                            if row['update'] > 358619: losses.append(row['mean_l1'])
                losses = (losses + [f['values']['mean_l1']])[-1000:]
                warnings = []; stop_reason = None
                with (out / 'steps.jsonl').open('w', buffering=1) as journal:
                    while update < 360000:
                        before = a.snapshot(model, opt, scheduler, update, a.rng())
                        pb = a.probe(model, fixed); sampled = []; traces = []
                        value = None
                        try:
                            value, caps = actual_step(t, model, opt, scheduler, draw(sampled, traces))
                            pa = a.probe(model, fixed)
                            assert value['mean_l1'] <= max(.1, 4 * statistics.median(losses)), 'whole-step loss jump'
                            assert not (pa > 2 * pb and pa - pb > .001), 'fixed probe jump'
                            assert not (pa > 2 * frozen['before']['fixed_probe'] and pa - frozen['before']['fixed_probe'] > .001), 'probe drift from warning start'
                            assert t.finite(model.state_dict()) and t.finite(opt.state_dict()), 'nonfinite state'
                            assert [g['lr'] for g in opt.param_groups] == [1e-4]
                            assert scheduler.last_epoch == update + 1
                        except Exception as error:
                            stop_reason = repr(error)
                            a.trainer.atomic_save(dict(before=before, after=a.snapshot(model, opt, scheduler,
                                scheduler.last_epoch, a.rng()), batches=sampled, samples=traces, values=value,
                                diagnostic_only=True), out / 'diagnostic-failure.pt')
                            # Keep the exported endpoint coherent; the failed candidate stays in diagnostic-failure.pt.
                            restore(before)
                            break
                        update += 1
                        row = {k: v for k, v in value.items() if k not in ('changes', 'gradients_after_clip')}
                        row.update(update=update, caps=caps, fixed_probe_before=pb, fixed_probe_after=pa, lr=[1e-4])
                        if value['gradient_norm_before_clip'] > 1: warnings.append(update)
                        journal.write(json.dumps(row, allow_nan=False) + '\n')
                        losses = (losses + [value['mean_l1']])[-1000:]
                        if update % 25 == 0: print('DIAGNOSTIC_STEP', update, json.dumps(row), flush=True)
                endpoint = a.snapshot(model, opt, scheduler, update, a.rng()); endpoint['diagnostic_only'] = True
                a.trainer.atomic_save(endpoint, out / 'diagnostic-end.pt')
                report.update(update=update, continuation_completed_updates=update - 359620,
                    additional_preclip_over1_updates=warnings, stop_reason=stop_reason)
                if stop_reason is None:
                    set_status(out, 'EVALUATING_DIAGNOSTIC_360K')
                    report['end_metrics'] = evaluate_state(endpoint, 'diagnostic-360k', tuple(n for n in data if n != 'train'))
                    history = [json.loads(line) for line in (run / 'epochs.jsonl').read_text().splitlines() if line.strip()]
                    baseline = history[-1]; assert baseline['update'] == 359000
                    report['end_delta_psnr_vs359k'] = {n: s['psnr'] - baseline['metrics'][n]['psnr'] for n, s in report['end_metrics'].items()}
                    ref = read(run / 'reference295k.json')
                    report['existing_quality_gate'] = t.quality_stop(history + [dict(update=360000, metrics=report['end_metrics'])], ref)
                    report['status'] = 'DIAGNOSTIC_360K_COMPLETE_REVIEW_REQUIRED'
                else: report['status'] = 'DIAGNOSTIC_FUNCTIONAL_GUARD_STOP_REVIEW_REQUIRED'
            report['source_unchanged'] = all(sha(Path(path)) == digest for path, digest in source_hashes.items())
            assert report['source_unchanged']
            report['scope'] += ' No promotion or permission to relax a production guard follows automatically.'
            write(out / 'report.json', report); set_status(out, report['status'])
            print('FINAL_REPORT', json.dumps(report), flush=True)
    except Exception as error:
        report.update(status='FAILED_REVIEW_REQUIRED_NO_SHUTDOWN', error=repr(error))
        write(out / 'report.json', report); set_status(out, report['status'])
        raise


if __name__ == '__main__': main()
