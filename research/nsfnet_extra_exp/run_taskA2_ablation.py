"""Task A2: Unified 50K protocol interface ablation (Full NSFNet, w/o Fourier L1-Norm, w/o RMS s(X), aligned with w/o C_8).

Protocol (identical to historical 50K ablations):
  - DF2K x4 (DIV2K_train 800 + Flickr2K 2650 = 3,450 pairs)
  - 64x64 LR / 256x256 HR random crop + random H/V flip + transpose
  - effective_batch=64 (micro_batch=16 x 4 grad accum), Adam(lr=2e-4, betas=(0.9, 0.999), eps=1e-8), L1 loss, seed=10
  - DIV2K_valid evaluated every 1,000 updates (saves best_div2k.pt); full 5 benchmarks evaluated at best_div2k.pt
  - Full divergence telemetry: per-step grad_norm, rolling last-100-step max_abs_delta at SLCA@2/PCWA@3/SLCA@4/LKSA@5.
    If NaN/Inf or loss explosion occurs, gracefully records divergence_report.json and evaluates pre-divergence best.
"""
import argparse
from collections import deque
import csv
import functools
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from taskA_models import (
    BASE,
    BOUND8_PATH,
    HIST_50K_F0_RUN,
    NODES,
    OUT,
    PROJECT,
    VARIANT_DISPLAY,
    build_interface_variant,
    default_50k_config,
    deployed_param_count,
)


def discover_df2k_and_benchmarks():
    """Auto-discover DF2K train + DIV2K_valid + 5 benchmarks on the server."""
    div2k = Path('/home/featurize/datasets/DIV2K')
    flickr_cands = [
        Path('/home/featurize/datasets/Flickr2K'),
        Path('/home/featurize/datasets/downloads/Flickr2K'),
    ]
    flickr = next((p for p in flickr_cands if (p / 'Flickr2K_HR').is_dir()), None)
    if not (div2k / 'DIV2K_train_HR').is_dir() or flickr is None:
        raise FileNotFoundError(f'Missing DIV2K ({div2k}) or Flickr2K ({flickr_cands})')

    def pair_dir(hr_dir: Path, lr_dir: Path, suffix: str = 'x4'):
        low = {p.stem: p for p in lr_dir.iterdir() if p.suffix.lower() in ('.png', '.bmp', '.jpg', '.jpeg')}
        res = []
        for p in sorted(hr_dir.iterdir()):
            if p.suffix.lower() not in ('.png', '.bmp', '.jpg', '.jpeg'):
                continue
            k = p.stem + suffix
            if k not in low:
                raise ValueError(f'Unpaired HR {p} (missing {k} in {lr_dir})')
            res.append((p, low[k]))
        return res

    train_pairs = (
        pair_dir(div2k / 'DIV2K_train_HR', div2k / 'DIV2K_train_LR_bicubic/X4', 'x4')
        + pair_dir(flickr / 'Flickr2K_HR', flickr / 'Flickr2K_LR_bicubic/X4', 'x4')
    )
    div2k_valid = pair_dir(div2k / 'DIV2K_valid_HR', div2k / 'DIV2K_valid_LR_bicubic/X4', 'x4')

    bench_root = Path('/home/featurize/datasets/benchmark')
    benchmarks = {}
    for name in ['Set5', 'Set14', 'B100', 'Urban100', 'Manga109']:
        hits = [p for p in bench_root.iterdir() if p.is_dir() and p.name.casefold() == name.casefold()]
        if len(hits) != 1:
            raise FileNotFoundError(f'Missing benchmark {name} under {bench_root}')
        benchmarks[name] = pair_dir(hits[0] / 'HR', hits[0] / 'LR_bicubic/X4', 'x4')
    return train_pairs, div2k_valid, benchmarks


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build_mmap_pairs(pairs_list, cache_root: Path, map_file: Path):
    """Map (hr_png, lr_png) -> existing pre-decoded <sha256>.npy in PROJECT/datasets/image_cache for 10x faster reads."""
    if not cache_root.is_dir():
        return [(str(hp), str(lp), False) for hp, lp in pairs_list]
    if map_file.is_file():
        cached = json.loads(map_file.read_text(encoding='utf-8'))
        if len(cached) == len(pairs_list):
            hits = sum(1 for r in cached if r[2])
            print(f'A2_MMAP_CACHE loaded from {map_file}: {hits}/{len(cached)} pairs hit npy_mmap', flush=True)
            return cached
    t0 = time.monotonic()
    mapped = []
    hits = 0
    for hp, lp in pairs_list:
        h_npy = cache_root / (_sha256_file(hp) + '.npy')
        l_npy = cache_root / (_sha256_file(lp) + '.npy')
        if h_npy.is_file() and l_npy.is_file():
            mapped.append((str(h_npy), str(l_npy), True))
            hits += 1
        else:
            mapped.append((str(hp), str(lp), False))
    map_file.parent.mkdir(parents=True, exist_ok=True)
    map_file.write_text(json.dumps(mapped), encoding='utf-8')
    print(f'A2_MMAP_CACHE indexed {hits}/{len(mapped)} pairs in {time.monotonic()-t0:.1f}s', flush=True)
    return mapped


@functools.lru_cache(maxsize=512)
def _load_npy_mmap(path_str: str):
    return np.load(path_str, mmap_mode='r', allow_pickle=False)


def read_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f'Failed to read image: {path}')
    return img


def bgr_to_tensor(bgr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))).float() / 255.0


def aligned_bgr(hp: Path, lp: Path):
    hr, lr = read_bgr(hp), read_bgr(lp)
    h, w = lr.shape[0] * 4, lr.shape[1] * 4
    return hr[:h, :w], lr


class DF2KPatchDataset(torch.utils.data.Dataset):
    def __init__(self, mmap_pairs, hr_patch: int = 256, epoch_len: int = 64000):
        self.pairs = mmap_pairs
        self.hr_patch = hr_patch
        self.lr_patch = hr_patch // 4
        self.epoch_len = epoch_len

    def __len__(self):
        return self.epoch_len

    def __getitem__(self, idx):
        hp, lp, is_npy = self.pairs[random.randrange(len(self.pairs))]
        if is_npy:
            hr = _load_npy_mmap(hp)
            lr = _load_npy_mmap(lp)
        else:
            hr, lr = aligned_bgr(Path(hp), Path(lp))
        n = self.lr_patch
        y = random.randint(0, lr.shape[0] - n)
        x = random.randint(0, lr.shape[1] - n)
        lr_c = np.array(lr[y:y + n, x:x + n], copy=True)
        hr_c = np.array(hr[y * 4:y * 4 + self.hr_patch, x * 4:x * 4 + self.hr_patch], copy=True)
        if random.random() < 0.5:
            lr_c, hr_c = lr_c[:, ::-1], hr_c[:, ::-1]
        if random.random() < 0.5:
            lr_c, hr_c = lr_c[::-1], hr_c[::-1]
        if random.random() < 0.5:
            lr_c, hr_c = lr_c.transpose(1, 0, 2), hr_c.transpose(1, 0, 2)
        return bgr_to_tensor(lr_c), bgr_to_tensor(hr_c)


@torch.no_grad()
def evaluate_dataset(model, pair_list, metrics_mod, crop_border: int = 4):
    model.eval()
    psnrs, ssims = [], []
    for hp, lp in pair_list:
        hr_bgr, lr_bgr = aligned_bgr(hp, lp)
        pred = model(bgr_to_tensor(lr_bgr).unsqueeze(0).cuda())[0]
        if not torch.isfinite(pred).all():
            return dict(psnr=float('nan'), ssim=float('nan'))
        sr_bgr = pred.clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)[:, :, ::-1]
        sr_bgr = np.rint(sr_bgr * 255.0).astype(np.uint8)
        psnrs.append(float(metrics_mod.calculate_psnr(sr_bgr, hr_bgr, crop_border=crop_border, test_y_channel=True)))
        ssims.append(float(metrics_mod.calculate_ssim(sr_bgr, hr_bgr, crop_border=crop_border, test_y_channel=True)))
    model.train()
    return dict(psnr=float(np.mean(psnrs)), ssim=float(np.mean(ssims)))


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_variant(variant: str, total_updates: int, val_every: int, num_workers: int, out_dir: Path):
    run_dir = out_dir / 'runs' / variant
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / 'train_logs' / f'{variant}_summary.json'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_path.is_file():
        print(f'A2_SKIP_COMPLETED {variant}: {summary_path}', flush=True)
        return

    cfg = default_50k_config(PROJECT)
    seed = int(cfg['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    train_pairs, div2k_valid, benchmarks = discover_df2k_and_benchmarks()
    print(f'A2_START variant={variant} ({VARIANT_DISPLAY[variant]}) train_pairs={len(train_pairs)} '
          f'total_updates={total_updates} val_every={val_every}', flush=True)

    model, arch, metrics_mod, _ = build_interface_variant(variant, cfg, PROJECT, BOUND8_PATH)
    dep_params = deployed_param_count(model, arch)
    model = model.cuda().train()

    opt = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=float(cfg['lr']),
        betas=tuple(cfg['adam_betas']),
        eps=float(cfg['adam_eps']),
    )

    # Lightweight per-step max_abs_delta monitor across the 4 interface nodes (rolling last 100 steps)
    step_node_max = {n: 0.0 for n, _ in NODES}
    last100_act = {n: deque(maxlen=100) for n, _ in NODES}
    monitor_handles = []

    def make_mon(node_name: str):
        def _hk(module, inputs, outputs):
            if not model.training:
                return
            x = inputs[0].detach()
            out = (outputs[0] if isinstance(outputs, tuple) else outputs).detach()
            v = float((out - x).abs().max().item())
            if v > step_node_max[node_name] or math.isnan(v):
                step_node_max[node_name] = v
        return _hk

    for node_name, blk_name in NODES:
        monitor_handles.append(getattr(model, blk_name).adapter.register_forward_hook(make_mon(node_name)))

    start_update = 0
    best_div2k = -1.0
    best_update = 0
    max_grad_norm = 0.0
    curves = []
    latest_pt = run_dir / 'latest.pt'
    curves_jsonl = run_dir / 'epochs.jsonl'

    if latest_pt.is_file():
        st = torch.load(latest_pt, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'], strict=True)
        opt.load_state_dict(st['optimizer'])
        start_update = int(st['update'])
        best_div2k = float(st.get('best_div2k', -1.0))
        best_update = int(st.get('best_update', 0))
        max_grad_norm = float(st.get('max_grad_norm', 0.0))
        if curves_jsonl.is_file():
            for line in curves_jsonl.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    r = json.loads(line)
                    if int(r['update']) <= start_update:
                        curves.append(r)
        print(f'A2_RESUME {variant} from update={start_update} best_div2k={best_div2k:.4f}@{best_update}', flush=True)

    # Use micro_batch=32 x accum=2 (= exact effective_batch=64) to halve kernel launches on RTX 4090
    micro_bs = 32 if int(cfg['effective_batch']) % 32 == 0 else int(cfg['micro_batch'])
    accum = int(cfg['effective_batch']) // micro_bs
    cv2.setNumThreads(1)
    torch.set_num_threads(4)

    cache_root = PROJECT / 'datasets/image_cache'
    mmap_pairs = build_mmap_pairs(train_pairs, cache_root, out_dir / 'df2k_mmap_map.json')

    def _seed_worker(wid):
        s = seed + wid + start_update
        random.seed(s)
        np.random.seed(s % (2 ** 32 - 1))

    ds = DF2KPatchDataset(mmap_pairs, hr_patch=int(cfg['hr_patch']), epoch_len=max(total_updates * int(cfg['effective_batch']), 100000))
    loader = torch.utils.data.DataLoader(
        ds, batch_size=micro_bs, shuffle=False, num_workers=num_workers,
        pin_memory=True, persistent_workers=(num_workers > 0), prefetch_factor=(4 if num_workers > 0 else None),
        worker_init_fn=_seed_worker,
    )
    data_iter = iter(loader)

    diverged = False
    diverge_step = None
    diverge_reason = None
    loss_spike_streak = 0
    t_run_start = time.monotonic()
    update = start_update

    try:
        while update < total_updates:
            t_step = time.monotonic()
            opt.zero_grad(set_to_none=True)
            for n in step_node_max:
                step_node_max[n] = 0.0
            loss_val = 0.0
            nonfinite = False
            for _ in range(accum):
                try:
                    lr_b, hr_b = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    lr_b, hr_b = next(data_iter)
                lr_b = lr_b.cuda(non_blocking=True)
                hr_b = hr_b.cuda(non_blocking=True)
                pred = model(lr_b)
                loss = torch.nn.functional.l1_loss(pred, hr_b) / float(accum)
                if not torch.isfinite(loss):
                    nonfinite = True
                    diverge_reason = f'Non-finite L1 loss at update {update + 1}'
                    break
                loss.backward()
                loss_val += float(loss.item())

            if nonfinite:
                diverged = True
                diverge_step = update + 1
                print(f'A2_DIVERGED {variant} step={diverge_step} reason={diverge_reason}', flush=True)
                break

            # Compute total L2 grad norm across all trainable params (no clipping, faithful to 50K protocol!)
            gn_sq = 0.0
            grad_nonfinite = False
            for p in model.parameters():
                if p.grad is not None:
                    if not torch.isfinite(p.grad).all():
                        grad_nonfinite = True
                        break
                    gn_sq += float(p.grad.detach().float().norm(2).item() ** 2)
            if grad_nonfinite or not math.isfinite(gn_sq):
                diverged = True
                diverge_step = update + 1
                diverge_reason = f'Non-finite gradient at update {diverge_step}'
                print(f'A2_DIVERGED {variant} step={diverge_step} reason={diverge_reason}', flush=True)
                break

            grad_norm = math.sqrt(gn_sq)
            if grad_norm > max_grad_norm:
                max_grad_norm = grad_norm

            if loss_val > 10.0:
                loss_spike_streak += 1
                if loss_spike_streak >= 3:
                    diverged = True
                    diverge_step = update + 1
                    diverge_reason = f'Sustained loss explosion (L1={loss_val:.4f} > 10.0) at update {diverge_step}'
                    print(f'A2_DIVERGED {variant} step={diverge_step} reason={diverge_reason}', flush=True)
                    break
            else:
                loss_spike_streak = 0

            opt.step()
            update += 1

            for n in step_node_max:
                last100_act[n].append(step_node_max[n])

            if update == start_update + 1 or update % 250 == 0:
                el = time.monotonic() - t_run_start
                done_now = max(update - start_update, 1)
                eta_min = (el / done_now * (total_updates - update)) / 60.0
                max_act_now = max(step_node_max.values())
                print(
                    f'A2_TRAIN {variant:14s} u={update:5d}/{total_updates} ({100*update/total_updates:5.1f}%) '
                    f'L1={loss_val:.6f} gnorm={grad_norm:.3f} max_act={max_act_now:.2f} '
                    f'step={time.monotonic()-t_step:.3f}s ETA={eta_min:.1f}m',
                    flush=True,
                )

            if update % val_every == 0 or update == total_updates:
                val_res = evaluate_dataset(model, div2k_valid, metrics_mod)
                if not math.isfinite(val_res['psnr']):
                    diverged = True
                    diverge_step = update
                    diverge_reason = f'Non-finite validation PSNR at update {update}'
                    print(f'A2_DIVERGED {variant} step={diverge_step} reason={diverge_reason}', flush=True)
                    break
                row = dict(
                    update=update,
                    div2k_psnr=val_res['psnr'],
                    div2k_ssim=val_res['ssim'],
                    train_l1=loss_val,
                    max_grad_norm_so_far=max_grad_norm,
                )
                curves.append(row)
                with curves_jsonl.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(row) + '\n')
                is_best = val_res['psnr'] > best_div2k
                if is_best:
                    best_div2k = val_res['psnr']
                    best_update = update
                    atomic_save(dict(update=update, model=model.state_dict(), div2k_psnr=best_div2k), run_dir / 'best_div2k.pt')
                atomic_save(
                    dict(
                        update=update,
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        best_div2k=best_div2k,
                        best_update=best_update,
                        max_grad_norm=max_grad_norm,
                    ),
                    latest_pt,
                )
                print(
                    f'A2_VAL   {variant:14s} u={update:5d} DIV2K={val_res["psnr"]:.4f}/{val_res["ssim"]:.5f} '
                    f'best={best_div2k:.4f}@{best_update} max_gnorm={max_grad_norm:.3f}',
                    flush=True,
                )
    finally:
        for h in monitor_handles:
            h.remove()

    # Evaluate best_div2k.pt (or current weights if diverged before first val) on all 5 benchmarks
    best_ckpt = run_dir / 'best_div2k.pt'
    if best_ckpt.is_file():
        st = torch.load(best_ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'], strict=True)
        eval_update = int(st['update'])
    else:
        eval_update = update

    bench_scores = {}
    for bname, b_pairs in benchmarks.items():
        bench_scores[bname] = evaluate_dataset(model, b_pairs, metrics_mod)
        print(f'A2_BENCH {variant:14s} {bname:8s} PSNR={bench_scores[bname]["psnr"]:.4f} SSIM={bench_scores[bname]["ssim"]:.6f}', flush=True)

    avg5_psnr = float(np.mean([bench_scores[b]['psnr'] for b in ['Set5', 'Set14', 'B100', 'Urban100', 'Manga109']]))
    avg5_ssim = float(np.mean([bench_scores[b]['ssim'] for b in ['Set5', 'Set14', 'B100', 'Urban100', 'Manga109']]))
    last100_max = {
        n: (float(max(v)) if len(v) > 0 else float('nan'))
        for n, v in last100_act.items()
    }

    summary = dict(
        variant_key=variant,
        variant=VARIANT_DISPLAY[variant],
        deployed_params=dep_params,
        params_k=round(dep_params / 1000.0, 2),
        total_updates_target=total_updates,
        completed_updates=update,
        selected_update=eval_update,
        best_div2k_psnr=best_div2k,
        diverged=diverged,
        diverge_step=diverge_step,
        diverge_reason=diverge_reason,
        max_grad_norm=max_grad_norm,
        last_100_steps_max_abs_delta=last100_max,
        elapsed_minutes=round((time.monotonic() - t_run_start) / 60.0, 2),
        benchmarks=bench_scores,
        avg5_psnr=avg5_psnr,
        avg5_ssim=avg5_ssim,
        curves=curves,
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'A2_DONE {variant} Avg5={avg5_psnr:.4f}/{avg5_ssim:.6f} diverged={diverged} saved={summary_path}', flush=True)


def load_historical_wo_c8(out_dir: Path) -> dict:
    """Read exact historical identical-protocol 50K F0 run (= w/o C_8, with Fourier L1-Norm + RMS s(X))."""
    ep_file = HIST_50K_F0_RUN / 'epochs.jsonl'
    rows = [json.loads(line) for line in ep_file.read_text(encoding='utf-8').splitlines() if line.strip()]
    eligible = sorted([r for r in rows if 1000 <= int(r['update']) <= 50000], key=lambda r: int(r['update']))
    best_row = min(eligible, key=lambda r: (-r['metrics']['DIV2K_valid']['psnr'], int(r['update'])))
    bench_scores = {
        b: dict(psnr=float(best_row['metrics'][b]['psnr']), ssim=float(best_row['metrics'][b]['ssim']))
        for b in ['Set5', 'Set14', 'B100', 'Urban100', 'Manga109']
    }
    avg5_psnr = float(np.mean([bench_scores[b]['psnr'] for b in bench_scores]))
    avg5_ssim = float(np.mean([bench_scores[b]['ssim'] for b in bench_scores]))
    curves = [
        dict(
            update=int(r['update']),
            div2k_psnr=float(r['metrics']['DIV2K_valid']['psnr']),
            div2k_ssim=float(r['metrics']['DIV2K_valid']['ssim']),
            train_l1=float(r.get('train_l1_mean', 0.0)),
        )
        for r in eligible
    ]
    summary = dict(
        variant_key='wo_c8',
        variant='w/o C_8',
        deployed_params=569895,
        params_k=569.90,
        total_updates_target=50000,
        completed_updates=50000,
        selected_update=int(best_row['update']),
        best_div2k_psnr=float(best_row['metrics']['DIV2K_valid']['psnr']),
        diverged=False,
        diverge_step=None,
        diverge_reason=None,
        max_grad_norm='N/A (historical 50K run; no NaN/Inf across 50K)',
        last_100_steps_max_abs_delta={},
        benchmarks=bench_scores,
        avg5_psnr=avg5_psnr,
        avg5_ssim=avg5_ssim,
        curves=curves,
        source=str(HIST_50K_F0_RUN),
    )
    out_p = out_dir / 'train_logs/wo_c8_summary.json'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return summary


def summarize_all(out_dir: Path):
    summaries = {}
    summaries['wo_c8'] = load_historical_wo_c8(out_dir)
    for key in ['full_nsfnet', 'wo_rms_scale', 'wo_fourier_l1']:
        p = out_dir / 'train_logs' / f'{key}_summary.json'
        if p.is_file():
            summaries[key] = json.loads(p.read_text(encoding='utf-8'))

    order = ['full_nsfnet', 'wo_c8', 'wo_fourier_l1', 'wo_rms_scale']
    table_rows = []
    for key in order:
        if key not in summaries:
            continue
        s = summaries[key]
        b = s['benchmarks']
        table_rows.append(dict(
            Variant=s['variant'],
            Params_K=s['params_k'],
            Selected_Update=s['selected_update'],
            DIV2K_PSNR=round(float(s['best_div2k_psnr']), 4),
            Set5_PSNR=round(b['Set5']['psnr'], 4), Set5_SSIM=round(b['Set5']['ssim'], 4),
            Set14_PSNR=round(b['Set14']['psnr'], 4), Set14_SSIM=round(b['Set14']['ssim'], 4),
            B100_PSNR=round(b['B100']['psnr'], 4), B100_SSIM=round(b['B100']['ssim'], 4),
            Urban100_PSNR=round(b['Urban100']['psnr'], 4), Urban100_SSIM=round(b['Urban100']['ssim'], 4),
            Manga109_PSNR=round(b['Manga109']['psnr'], 4), Manga109_SSIM=round(b['Manga109']['ssim'], 4),
            Avg5_PSNR=round(float(s['avg5_psnr']), 4), Avg5_SSIM=round(float(s['avg5_ssim']), 4),
            Diverged=s['diverged'],
            Diverge_Step=s['diverge_step'] if s['diverged'] else '',
            Max_Grad_Norm=(round(float(s['max_grad_norm']), 4) if isinstance(s['max_grad_norm'], (int, float)) else s['max_grad_norm']),
        ))

    ablation_csv = out_dir / 'interface_ablation_50k.csv'
    with ablation_csv.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        w.writeheader()
        w.writerows(table_rows)

    # Validation PSNR curves CSV (update, Full NSFNet, w/o C_8, w/o Fourier L1-Norm, w/o RMS s(X))
    all_updates = sorted({int(r['update']) for s in summaries.values() for r in s.get('curves', [])})
    curve_maps = {
        key: {int(r['update']): float(r['div2k_psnr']) for r in summaries[key].get('curves', [])}
        for key in order if key in summaries
    }
    curves_csv = out_dir / 'interface_ablation_curves.csv'
    cols = ['update'] + [VARIANT_DISPLAY[k] for k in order if k in summaries]
    with curves_csv.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for u in all_updates:
            w.writerow([u] + [f'{curve_maps[k][u]:.6f}' if u in curve_maps[k] else '' for k in order if k in summaries])

    print(f'A2_SUMMARIZE_COMPLETE ablation={ablation_csv} curves={curves_csv}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=['full_nsfnet', 'wo_rms_scale', 'wo_fourier_l1'], default=None)
    p.add_argument('--summarize', action='store_true')
    p.add_argument('--total-updates', type=int, default=50000)
    p.add_argument('--val-every', type=int, default=1000)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--out-dir', type=Path, default=OUT / 'taskA_interface')
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize_all(args.out_dir)
    elif args.variant:
        train_variant(args.variant, args.total_updates, args.val_every, args.num_workers, args.out_dir)
    else:
        raise ValueError('Specify --variant <name> or --summarize')


if __name__ == '__main__':
    main()
