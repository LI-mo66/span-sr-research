"""Task A1: Cross-resolution forward scale mismatch diagnostic across 5 resolutions and 4 interface nodes.

Records at SLCA@2, PCWA@3, SLCA@4, LKSA@5:
  - delta_rms     : RMS of adapter writeback Delta = out - X
  - x_rms         : RMS of backbone feature X entering the adapter
  - rms_ratio     : delta_rms / x_rms (stability across resolutions)
  - max_abs_delta : max(|Delta|)
  - pct_gt_8      : percentage of elements with |Delta| > 8.0
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from taskA_models import (
    BASE,
    BOUND8_PATH,
    FINAL_CKPT,
    HIST_50K_F0_RUN,
    NODES,
    OUT,
    PROJECT,
    VARIANT_DISPLAY,
    build_interface_variant,
    default_50k_config,
)


RESOLUTIONS = [
    ('64x64', 64, 64),
    ('128x128', 128, 128),
    ('256x256', 256, 256),
    ('180x320', 180, 320),
    ('360x640', 360, 640),
]


def load_real_images(n_images: int = 10) -> list[tuple[str, np.ndarray]]:
    """Load 10 real high-resolution natural RGB images from DIV2K_valid (or Urban100 fallback)."""
    candidates = [
        Path('/home/featurize/datasets/DIV2K/DIV2K_valid_HR'),
        Path('/home/featurize/datasets/benchmark/Urban100/HR'),
    ]
    img_dir = None
    for d in candidates:
        if d.is_dir() and len(list(d.glob('*.png'))) >= n_images:
            img_dir = d
            break
    if img_dir is None:
        raise FileNotFoundError(f'No DIV2K_valid_HR or Urban100/HR directory with >= {n_images} PNGs found')
    paths = sorted(img_dir.glob('*.png'))[:n_images]
    imgs = []
    for p in paths:
        # Downsample HR by 4x (bicubic) to get realistic x4 LR input domain, preserving natural frequency distribution
        hr = np.array(Image.open(p).convert('RGB'))
        lr = cv2.resize(hr, (hr.shape[1] // 4, hr.shape[0] // 4), interpolation=cv2.INTER_CUBIC)
        imgs.append((p.name, lr))
    return imgs


def make_resolution_tensor(lr_rgb: np.ndarray, h: int, w: int, device: str) -> torch.Tensor:
    ih, iw = lr_rgb.shape[:2]
    if ih >= h and iw >= w:
        y0 = (ih - h) // 2
        x0 = (iw - w) // 2
        patch = lr_rgb[y0:y0 + h, x0:x0 + w]
    else:
        patch = cv2.resize(lr_rgb, (w, h), interpolation=cv2.INTER_CUBIC)
    t = torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1))).float().unsqueeze(0) / 255.0
    return t.to(device)


def diagnose_model(label: str, model: torch.nn.Module, images: list[tuple[str, np.ndarray]], device: str) -> list[dict]:
    model = model.to(device).eval()
    captured = {}
    handles = []

    def make_hook(node_name: str):
        def _hook(module, inputs, outputs):
            x = inputs[0].detach().float()
            out = (outputs[0] if isinstance(outputs, tuple) else outputs).detach().float()
            delta = out - x
            x_rms = float(torch.sqrt(torch.mean(x.double() ** 2)).item())
            d_rms = float(torch.sqrt(torch.mean(delta.double() ** 2)).item())
            ratio = d_rms / max(x_rms, 1e-12)
            abs_d = delta.abs()
            max_d = float(abs_d.max().item())
            pct8 = float((abs_d > 8.0).float().mean().item() * 100.0)
            captured[node_name] = dict(
                delta_rms=d_rms,
                x_rms=x_rms,
                rms_ratio=ratio,
                max_abs_delta=max_d,
                pct_gt_8=pct8,
            )
        return _hook

    # Register AFTER Bound8 hooks so LKSA@5 captures actual post-C_8 writeback when C_8 is active
    for node_name, blk_name in NODES:
        adapter = getattr(model, blk_name).adapter
        handles.append(adapter.register_forward_hook(make_hook(node_name)))

    rows = []
    try:
        with torch.no_grad():
            for res_name, rh, rw in RESOLUTIONS:
                acc = {node_name: [] for node_name, _ in NODES}
                for _, lr_rgb in images:
                    captured.clear()
                    x = make_resolution_tensor(lr_rgb, rh, rw, device)
                    y = model(x)
                    if not torch.isfinite(y).all():
                        print(f'WARN_NONFINITE {label} {res_name}', flush=True)
                    for node_name, _ in NODES:
                        acc[node_name].append(captured[node_name])
                for node_name, _ in NODES:
                    items = acc[node_name]
                    rec = dict(
                        variant=label,
                        resolution=res_name,
                        node=node_name,
                        delta_rms=round(float(np.mean([r['delta_rms'] for r in items])), 6),
                        x_rms=round(float(np.mean([r['x_rms'] for r in items])), 6),
                        rms_ratio=round(float(np.mean([r['rms_ratio'] for r in items])), 6),
                        max_abs_delta=round(float(np.max([r['max_abs_delta'] for r in items])), 6),
                        pct_gt_8=round(float(np.mean([r['pct_gt_8'] for r in items])), 6),
                    )
                    rows.append(rec)
                print(
                    f'A1_DIAG {label:28s} {res_name:8s} '
                    + ' | '.join(
                        f"{r['node']}: ratio={r['rms_ratio']:.4f} max={r['max_abs_delta']:.2f}"
                        for r in rows[-len(NODES):]
                    ),
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()
    return rows


def load_ckpt_state(path: Path) -> dict:
    raw = torch.load(path, map_location='cpu', weights_only=False)
    return raw['model'] if isinstance(raw, dict) and 'model' in raw else raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['pre', 'full'], default='full')
    p.add_argument('--n-images', type=int, default=10)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out-dir', type=Path, default=OUT / 'taskA_interface')
    args = p.parse_args()

    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = default_50k_config(PROJECT)
    images = load_real_images(args.n_images)
    print(f'A1 loaded {len(images)} real natural images for 5 resolutions', flush=True)

    all_rows = []
    # 1. Converged 1M+FT2 NSFNet (Full vs eval-time w/o C_8)
    for tag, var_key in [('NSFNet (1M+FT2, Full)', 'full_nsfnet'), ('NSFNet (1M+FT2, w/o C_8)', 'wo_c8')]:
        model, _, _, _ = build_interface_variant(var_key, cfg, PROJECT, BOUND8_PATH)
        model.load_state_dict(load_ckpt_state(FINAL_CKPT), strict=True)
        all_rows.extend(diagnose_model(tag, model, images, args.device))
        del model
        torch.cuda.empty_cache()

    # 2. Historical 50K w/o C_8 (exact 48K checkpoint)
    hist_ckpt = HIST_50K_F0_RUN / 'epoch00048_u48000.pt'
    if hist_ckpt.is_file():
        model, _, _, _ = build_interface_variant('wo_c8', cfg, PROJECT, BOUND8_PATH)
        model.load_state_dict(load_ckpt_state(hist_ckpt), strict=True)
        all_rows.extend(diagnose_model('w/o C_8 (50K)', model, images, args.device))
        del model
        torch.cuda.empty_cache()

    # 3. In 'full' stage, diagnose all newly trained 50K variants from Task A2
    if args.stage == 'full':
        for var_key in ['full_nsfnet', 'wo_rms_scale', 'wo_fourier_l1']:
            run_dir = args.out_dir / 'runs' / var_key
            ckpt = run_dir / 'best_div2k.pt'
            if not ckpt.is_file():
                ckpt = run_dir / 'latest.pt'
            if not ckpt.is_file():
                print(f'A1_SKIP_MISSING_CKPT {var_key}: {run_dir}', flush=True)
                continue
            model, _, _, _ = build_interface_variant(var_key, cfg, PROJECT, BOUND8_PATH)
            model.load_state_dict(load_ckpt_state(ckpt), strict=True)
            all_rows.extend(diagnose_model(f'{VARIANT_DISPLAY[var_key]} (50K)', model, images, args.device))
            del model
            torch.cuda.empty_cache()

    csv_name = 'interface_scale_diag_pre.csv' if args.stage == 'pre' else 'interface_scale_diag.csv'
    csv_path = args.out_dir / csv_name
    cols = ['variant', 'resolution', 'node', 'delta_rms', 'x_rms', 'rms_ratio', 'max_abs_delta', 'pct_gt_8']
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)

    meta = dict(
        stage=args.stage,
        n_images=len(images),
        image_names=[n for n, _ in images],
        resolutions=[r[0] for r in RESOLUTIONS],
        rows=len(all_rows),
        csv=str(csv_path),
    )
    (args.out_dir / (Path(csv_name).stem + '.json')).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print(f'A1_COMPLETE rows={len(all_rows)} csv={csv_path}', flush=True)


if __name__ == '__main__':
    main()
