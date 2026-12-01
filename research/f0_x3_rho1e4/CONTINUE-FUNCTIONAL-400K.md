# Reviewed x3 360K promotion and functional guard continuation

The real359620 GPU diagnostic passed. Exact input tensors, traces, gradients,
caps, full model/Adam/scheduler/RNG matched the saved failure. Gradient
attribution reconstruction relative error: 3.3643104915049983e-06.
Flickr2K001569 crop (LR y229,x411, size64; flip H/V and transpose) has signed
contribution to total-gradient direction 0.9984376657780479. Its L1 improved
0.021433701738715172 ->0.009877649135887623. This is not evidence of corrupted
training data and does not justify deleting or suppressing the sample.

Whole-batch frozen L1:0.022577473346245824 ->0.022398423259801348.
Fixed probe:0.030795224010944366 ->0.030779127031564713.
Single-step PSNR differences: DIV plain+0.00455284,x8+0.00804352;
Manga plain-0.00726245,x8-0.00151119. No engineering quality threshold fired.
380 subsequent unchanged updates reached360K without another preclip>1
warning or functional guard. Existing validation quality gate passed.

360K x8 PSNR and difference versus359K, same weight for all sets:

| Dataset | PSNR | Delta |
| --- | ---: | ---: |
| DIV2K_valid | 32.55329276241449 | +0.01663211385226049 |
| Set5 | 34.597886618281954 | +0.006334937866064649 |
| Set14 | 30.501959264044405 | +0.005511153123972434 |
| B100 | 29.214414602209818 | +0.010007271757430658 |
| Urban100 | 28.49939311177462 | +0.0279680067323973 |
| Manga109 | 34.203040082577346 | +0.012122704694732533 |

Conclusion limited to this event: preclip>1 was a conservative warning,
not observed optimizer/quality failure under the existing clip/projection.
Neither every future gradient warning nor permanent stability is established.
The sample-related front-end sensitivity is localized; the unique internal
Jacobian mechanism is not established. Do not claim an architecture repair.

guarded360.py is a new external full-state controller, not a patch or dynamic
rewrite of train.py. Production source97c6c88, all model/helper bytes and old
run remain fixed. New independent run receives format
F0-X3-rho1e4-functional-guard-v3 and a new documented protocol fingerprint.
Original native a.step and apply_cap perform exactly the same sampling,
four micro16 L1 accumulations, global clip0.1, Adam, MultiStep and two-group
rho1e-4 projection. No skipped updates, resets, new loss/normalization/EMA,
LR change, model mapping or architecture change.

Only guard handling changes: preclip>1 logs a warning; continuation requires
original finite gradient/postclip norm, actual cap bounds, finite parameters,
micro-loss, rolling mean-loss, one-step fixed-probe and evaluation quality
checks. Cumulative probe drift versus the reviewed warning is also checked.
Every warning is logged; a complete before/after/batch snapshot is saved at
the first warning, at least1000 updates since last capture, or a new norm
over twice the largest captured norm. Otherwise warning metadata remains.
Any functional failure saves the exact failure and stops with no rescue.

Promotion checks before new training:

1. Verify reviewed diagnostic tool SHA, report, source hashes,380-step journal,
   native code and complete360K model/Adam/scheduler/RNG state.
2. Check original PNG SHA and compare every cached image's decoded pixels
   against its original. Rebuild absent cache through the unchanged cache API;
   reject existing pixel mismatch. No training-data path rewriting.
3. Recreate359621-360000 using the original native update and verified cache.
   Every step record and final full model/Adam/scheduler/RNG must exactly equal
   the direct-PNG diagnostic trajectory. These are verification computations,
   not additional accepted global training steps.
4. Re-evaluate the360K source on all six datasets plain+x8; require metrics
   within2e-6 of the reviewed report and trainable parameters/Adam unchanged.
5. Restore RNG, create the new formal360K checkpoint and prove disk roundtrip.
6. Continue from360001, evaluate/save every1K; stop at400000. The400000th step
   uses1e-4 and the completed400K checkpoint stores5e-5, ready for400001.
7. Audit final hashes, full state, contiguous step/update/evaluation journals,
   actual LR boundaries and unchanged source records. No automatic shutdown.

New history starts360K; prior ordinary-DIV selected351K and its same-weight
metrics/weight pointer are retained in parent-best.json. Do not report a reset
best as a new global best. Model weights stay the same at the promotion point;
the new protocol records the guard-policy change rather than claiming the
unmodified original safety logic. A new from-zero architecture screen is not
required to assess a monitoring-policy change; continuation behavior still
requires the server checks and ongoing quality review.

Local testing uses small actual-F0 CUDA synthetic cases on4060Laptop,
torch2.9.1+cu128. It checks full-state disk2+2 vs direct4, a genuine amplified
finite-gradient warning still clipped/projected, rejection of nonfinite,
postclip/cap/probe damage,400K LR metadata and final artifact integrity.
Server360K promotion and long continuation remain pending. Do not extrapolate
local tests or the380-step diagnostic into guaranteed future PSNR/stability.

2026-12-01: collect400_cpu.py provides read-only post-release collection.
It repeats the native CPU artifact audit, checks actual400K used/after LR,
four-microbatch and cap bounds, warning consistency, same-weight selection
including the archived parent best, four10K windows, per1K x8 scores and
informational original-data/cache availability. It does not decode images,
use GPU, train, release or edit existing artifacts. Missing ephemeral datasets
do not invalidate persistent result collection. Numerical/metric results and
any decision to continue remain pending the user's actual server output.
CPU fixtures cover40000 updates, LR boundary and warning/cap aggregation,
gap/bad-LR/bad-cap rejection, complete metric groups, earliest DIV tie and
same-weight selection despite contradictory individual-test peaks.
