"""Exact NSFNet model & interface ablation factory (strictly aligned with paper terminology).

Variants:
  - full_nsfnet   : Full NSFNet (Fourier L1-Norm + RMS s(X) + Smooth Saturation C_8)
  - wo_c8         : w/o C_8 (Fourier L1-Norm + RMS s(X), no Bound8)
  - wo_fourier_l1 : w/o Fourier L1-Norm (source_signed Fourier, keeps RMS s(X) + C_8)
  - wo_rms_scale  : w/o RMS s(X) (direct residual X + Delta in SLCA@2/4 & LKSA@5, keeps Fourier L1-Norm + C_8)
"""
import copy
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import torch
from torch import nn


BASE = Path(os.environ.get('PAPER_BASE', '/home/featurize/work/span-x4-research'))
PROJECT = Path(os.environ.get('PAPER_PROJECT', str(BASE / 'code/span-sg6-f0-long-x8-1m')))
OUT = Path(os.environ.get('EXTRA_EXP_OUT', str(BASE / 'records/nsfnet-extra-exp-20261130')))
FINAL_CKPT = BASE / 'records/F0-X4-FT2-20K-FINAL-ARCHIVE-01/assets/F0-x4-FT2-20K-full.pt'
BOUND8_PATH = BASE / 'records/F0-FEATURE-BOUND8-1M-FINAL-01/candidate/feature_bound.py'
HIST_50K_F0_RUN = (
    BASE / 'records/FEAT-SG6-W-UCAN-P24-LKSA5-FUSION-V1-50K-01-1793142163941762977'
    / 'runs/FEAT-SG6-W-UCAN-P24-LKSA5-FUSION-V1-50K-01'
)

VARIANT_DISPLAY = {
    'full_nsfnet': 'Full NSFNet',
    'wo_rms_scale': 'w/o RMS s(X)',
    'wo_fourier_l1': 'w/o Fourier L1-Norm',
    'wo_c8': 'w/o C_8',
}

NODES = [
    ('SLCA@2', 'block_2'),
    ('PCWA@3', 'block_3'),
    ('SLCA@4', 'block_4'),
    ('LKSA@5', 'block_5'),
]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_runtime(project: Path = PROJECT):
    return load_module('nsfnet_runtime', project / 'research/runtime.py').components()


def default_50k_config(project: Path = PROJECT) -> dict:
    """Load exact frozen 50K F0 config (or FT2 config) matching the historical 50K ablation protocol."""
    for cand in [
        HIST_50K_F0_RUN / 'manifest.json',
        project / 'logs/f0-finetune-five-01/FT2/config.json',
    ]:
        if cand.is_file():
            raw = json.loads(cand.read_text(encoding='utf-8-sig'))
            cfg = raw['config'] if 'config' in raw else raw
            cfg = copy.deepcopy(cfg)
            # Enforce exact 50K protocol hyperparameters
            cfg['seed'] = 10
            cfg['hr_patch'] = 256
            cfg['effective_batch'] = 64
            cfg['micro_batch'] = 16
            cfg['lr'] = 2e-4
            cfg['adam_betas'] = [0.9, 0.999]
            cfg['adam_eps'] = 1e-8
            cfg['crop_border'] = 4
            cfg['test_y_channel'] = True
            cfg['self_ensemble'] = False
            return cfg
    raise FileNotFoundError('Could not locate historical 50K or FT2 config.json')


def fused_copy(model: nn.Module, conv_type):
    result = copy.deepcopy(model).eval()

    def visit(parent):
        for name, child in list(parent.named_children()):
            if isinstance(child, conv_type):
                child.update_params()
                if child.has_relu:
                    raise ValueError('Conv3XC with has_relu=True requires explicit activation handling')
                setattr(parent, name, copy.deepcopy(child.eval_conv))
            else:
                visit(child)

    visit(result)
    return result


def deployed_param_count(model: nn.Module, arch) -> int:
    folded = fused_copy(model, arch.Conv3XC)
    return int(sum(p.numel() for p in folded.parameters()))


def build_interface_variant(variant: str, cfg: dict, project: Path = PROJECT, bound_path: Path = BOUND8_PATH):
    """Build exact NSFNet architecture with controlled interface ablation."""
    if variant not in VARIANT_DISPLAY:
        raise ValueError(f'Unknown variant: {variant}')
    arch, metrics = load_runtime(project)
    fusion = load_module('nsfnet_fusion_mod', project / 'research/fusion_wu/fusion.py')
    model = fusion.build_model(arch, cfg)

    # 1. Fourier L1-Norm ablation: switch SLCA@2 & SLCA@4 FourierEmbedding from 'abs_sum' to 'source_signed'
    if variant == 'wo_fourier_l1':
        for blk_name in ('block_2', 'block_4'):
            pos_emb = getattr(model, blk_name).adapter.core.pos_emb
            pos_emb.normalization = 'source_signed'

    # 2. RMS s(X) ablation: disable image-level RMS scaling in SLCA@2, SLCA@4, and LKSA@5
    if variant == 'wo_rms_scale':
        for blk_name in ('block_2', 'block_4'):
            getattr(model, blk_name).adapter.scale_writes = False
        lksa_adapter = model.block_5.adapter

        def _lksa_no_rms_forward(self, x):
            return x + self.project(self.core(x))

        lksa_adapter.forward = types.MethodType(_lksa_no_rms_forward, lksa_adapter)

    # 3. Smooth saturation C_8 (Bound8): installed for all variants EXCEPT 'wo_c8'
    bound_handles = []
    if variant != 'wo_c8':
        bound_mod = load_module('nsfnet_bound8_mod', bound_path)
        bound_handles = bound_mod.install(model, 8.0)

    return model, arch, metrics, bound_handles
