# Conditional600K acceptance and continuation to800K

2026-12-03 user says600K finished and authorizes CPU verification followed by
direct continuation to800K if checks pass. Actual600K results have not yet been
received locally; do not describe them as accepted before server execution.
Previous instruction remains: no automatic shutdown at either endpoint.

accept600_continue800.py uses the pinned native97c6c88 worktree and unchanged
reviewed guarded360 controller with the8bd43c5 streaming recovery overlay.
No architecture, loss, data order, batch/precision, Adam state, clip/rho, training
guard or evaluation changes. Original mathematical protocol is preserved;
execution tooling/provenance is explicitly additional, in a new stage directory.

CPU gate before training: no active trainer; cancel scoped release watchers
through their CANCEL marker and wait for exit; clean/pinned source; successful
native600K status/report and noANOMALY; original protocol/controller/overlay;
torch2.2.2+cu121; full model/Adam/scheduler/RNG;272 Adam counters at600000;
all receipt SHA, contiguous240000 updates and241 evaluations since360K; code
and frozen input hashes; per-step LR, finite losses, postclip and rho bounds;
warning consistency/captures;240 quality gates clear; same-weight selected/final
metrics match report; original data paths available. Large journals are streamed.

Pre-continuation quality screen only: compute541-550K,581-590K,591-600K PSNR
means for all six datasets, plain andx8. Require no drop over0.20dB for latest10
versus either earlier window or fixed600K versus550K. This is a conservative
engineering review threshold, not statistical significance or proof of benefit.
It does not alter training-time numerical/quality guards. Any triggered review
stops before submitting800K. acceptance-600k.json retains complete metrics and
comparisons even when disk/quality prevents continuation. No promise that every
dataset improves is made.

Disk estimate takes the larger observed historical/current bytes per update,
projects200K journals plus203 checkpoint slots, multiplies by1.5 and adds3GiB.
Insufficient space fails closed; no automatic deletion or reduced retention.
Before training preserve source600 report/protocol/receipt/gate/parent-best and
receipt-file prefix hashes. Resume latest600K full state, not selected-best weight.

Original LR:600000 state already stores2.5e-5; updates600001 through800000
use2.5e-5. scheduler.step after800000 stores1.25e-5 for800001. Target800K is
only this stage's stop, not the scheduler horizon. Existing1K full checkpoint,
six-set plain+x8 evaluation, functional and quality protections remain active.
No release watcher is launched. Failure retains the instance.800K outcome and
PSNR improvements remain pending.

Local verify_accept600.py CPU fixtures pass complete metric history/selection,
quality-collapse and missing-history rejection,272 Adam counters and rejection
of a stale counter, original600K/800K LR boundary convention. Reused streaming
and actual-F0 CUDA resume equality checks were already tested in8bd43c5; no
new optimizer/model implementation is introduced here.
