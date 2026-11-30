# 359620: controlled gradient warning versus functional instability

User CPU evidence identifies the exact attempted update as 359620.
Whole-step RGB L1 is 0.022577472496777773; four micro losses are
0.026348307728767395, 0.01891268603503704, 0.02498469687998295,
0.020064199343323708. Preclip norm is 1.0891730785369873;
postclip norm 0.09999991208314896 (independent reconstruction
0.09999991554421388). Model and Adam states before/after are finite.
LR remains 1e-4, scheduler counters 359619/359620.

Actual relative front-group deltas are conv_1=0.00010000028582467524
and block_1=0.00009999997376313821, within the native projection's
floating-point allowance. Both caps operate correctly. Their combined
postclip squared-gradient fraction is 0.997815403248146, so the warning
is predominantly front-end sensitivity. This does not identify its unique
cause or show whether a future update would damage validation quality.
Uncapped groups retain their normal Adam update rules; small current
gradient norms alone do not imply small actual Adam deltas.

The preceding 1000 steps are finite, median L1 0.02022053045220673,
max mean L1 0.02788819931447506, max preclip norm 0.1538788229227066.
359K metrics are intact. The complete 359K checkpoint, immutable weight,
protocol and reference314k hashes match their receipt. Steps 359001-359619
are post-checkpoint records; their existence does not corrupt the 359K
checkpoint and legitimately changes whole-journal hashes.

replay359_gpu.py runs in a separate records directory, against unchanged
97c6c88 production sources. It acquires the shared GPU lock, verifies code
and original PNG hashes, and recreates the exact trigger using actual
manifest sampling and saved RNG. Batches, sample traces, model, Adam,
scheduler, RNG, postclip gradients and caps must match the saved snapshot
exactly. PNG input is used directly; no cached image is read or altered.

It measures frozen before/after fixed-probe and per-image batch L1,
reconstructs native gradients from 64 per-image contributions, and reports
the largest signed contributions with original sample paths. Attribution
is descriptive; a dominating sample is not automatically corrupt data.
It evaluates frozen before/after weights on DIV2K and Manga, plain+x8.
Single-step drops over 0.05 dB DIV or 0.10 dB Manga stop this diagnostic.
These are engineering screening thresholds, not significance claims.

If frozen checks pass, it restores the exact saved after-state and performs
380 more unchanged updates through 360K. The gradient>1 abort is observed
as a warning only in this isolated diagnostic; production guard remains
unchanged. Original micro-loss, whole-step loss, finite-state, postclip,
cap, LR, scheduler, fixed-probe jump and additional cumulative probe-drift
checks remain. This tests whether clipping/projection control this warning,
not an automatic decision to relax the production guard. A failure saves
both sides in diagnostic-failure.pt and restores the last healthy state
before exporting diagnostic-end.pt. No malformed endpoint counter is used.

At 360K all six datasets receive plain+x8 evaluation. Results are compared
against the native 359K row and the existing quality gate. Native artifacts
are rehashed to prove they were not changed. Exported state is explicitly
diagnostic-only; no formal checkpoint promotion, long training, LR change,
architecture change, automatic retry or shutdown is performed.

Local actual-F0 CUDA integration test passed on RTX4060 Laptop 8GB,
PyTorch2.9.1+cu128: exact repeated step with full model/Adam/scheduler/RNG,
per-image gradient reconstruction (relative error 8.870688974796237e-08),
plain+x8 PNG evaluation and invariant trainable parameters/optimizer.
Small synthetic batch only. Server requires the original4090/torch2.2.2
environment and must pass the exact real-state reproduction before replay.
Real359620 frozen metrics and continuation remain pending until user runs it.
