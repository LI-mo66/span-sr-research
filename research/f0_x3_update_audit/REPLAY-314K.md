# Isolated313K to314K root-cause capture

CPU evidence2026-11-29:313K checkpoint and metrics readable/healthy;314K severely
degraded.4000 step records continuous/finite.313901..314000 is the main observed
escalation bin;313989 preclip719.3372803 ->postclip0.10000000149, both group
caps active.Whole-step loss0.06327694 and maximum adjacent fixed-probe ratio1.2004
did not trigger the existing0.1 /2x guards.Thus clipping executed; the guard
coverage is insufficient, but the underlying parameter/path cause remains unknown.

This job uses two-stage verification before attribution:
1. Strictly load313K and314K, reproduceDIV2K_valid/Manga109 plain+x8 directly from
   SHA-verified PNGs; fail if any score differs by2e-6.
2. Rebuild a new training cache; restore313K complete model/Adam/scheduler/RNG.
   Execute exactly1000 historical updates, nativeclip0.1 and frontcap0.0005.
   Match every historical mean loss and fixed probe within1e-7; end-state
   trainable weights, Adam, scheduler and RNG must be bitwise equal to314K.

No architecture, forward, LR, optimization or training-data intervention occurs.
All proposed/applied tensor deltas and per-image losses are persisted.
Capturefirst preclip>1 and peak preclip transitions, plus preceding transition,
actual batches/crop augment traces/postclip gradients and complete snapshots.
Frozen feature statistics/rollback sweeps are posthoc ONLY, do not feed into replay,
and show sensitivity/dependence, not a unique cause or independent training benefit.

No continued training beyond314K, no rescue or automatic release.Original files
are read-only. Use a fresh persistent output and fresh temporary cache directory.
Outputreport statusPASS means reproduction succeeded, NOT stability repaired.
Local synthetic actualF0 CUDA observer-vs-no-observer test passed2026-11-29 on
torch2.9.1/RTX4060Laptop; identical test reruns on4090torch2.2.2 before real work.
