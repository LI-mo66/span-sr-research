# x3: verified 340K to 400K continuation

The user's 340K server audit passed: both manager and native run report
COMPLETE_340K_REVIEW_REQUIRED_NO_SHUTDOWN, child exit 0, no ANOMALY.
All seven receipt hashes, 20,000 continuous finite step/update records,
model/Adam/RNG/scheduler, and front-group bounds passed. Server source remains
97c6c88045d0f93625fb812b121c614dcdc9e54a, clean.

Source latest.pt SHA256:
b0ba5f0d8da80607c32808965a773a6eb7d6ac9361e4591b87373f87947cf35b

Source epoch00340_u340000.pt SHA256:
0c9ade82dab3c4845db3beb39ee616da612433fa5716f532d12fa40954f2976e

Protocol fingerprint:
5ec9f46c035af6d9de8f01c03dff23054e07299dd9983b9c88b8359d234b6381

The 320001-340000 phase had maximum whole-step L1 0.030816680751740932
at 326465 and maximum preclip gradient norm 0.22549095749855042 at 336718.
All twelve plain/x8 PSNR means improved in 331-340K versus 321-330K.
For x8, differences are DIV +0.00868247, Set5 +0.01353825,
Set14 +0.00659966, B100 +0.00530261, Urban +0.04060066,
Manga +0.02021176 dB. Unified ordinary-DIV selected weight is 337K.
These are within-run trends, not gains over a matched baseline.

The conv_1 and block_1 projections were active on every step; mean scales
0.53270059537962 and 0.2723880095316113. They continuously constrain actual
Adam updates. These means are not fixed effective learning rates and do not
prove that optimization quality is unaffected. Keep rho and clip fixed.

continue400.py is an external supervisor derived from continue340.py.
It verifies the exact supplied 340K hashes/fingerprint, immutable source
artifacts, code/data paths, native report/history, GPU lock and GPU occupancy.
It preserves source340 metadata, estimates disk needs using observed journal
growth and checkpoint sizes with margin, then invokes the unchanged pinned
trainer with --resume --until-update 400000. It uses full Adam/scheduler/RNG,
rho=1e-4 on conv_1/block_1, global clip=0.1, and original guards/quality gates.
It retains the historical run directory F0-X3-RHO1E4-U320K-01-R1.

Step 400000 uses LR 1e-4; the scheduler advances after that optimizer step,
so the completed-400K checkpoint stores LR 5e-5. Step 400001 would first use
5e-5, but is not executed in this stage. No scheduler reset or early reduction.

The supervisor runs from /tmp, keeps a provenance copy in ignored stage logs,
passes the GPU lock descriptor to its child, audits final artifacts and writes
stage status from the native result. No automatic retries, rescue, optimizer
reset, architecture change, or shutdown. A quality stop retains all evidence.
This avoids the old post-training shell status-copy step, without claiming to
repair the underlying network filesystem or to guarantee future stability.

Local verification: verify_manager400.py uses CPU-only synthetic 340K/400K
fixtures; valid full-state artifacts pass and hash corruption, committed log
gaps, mismatched reports and wrong 400K LR are rejected. Syntax checks pass.
Native GPU numerical/resume/milestone checks were previously passed on the
actual server; native training/model code is unchanged in this delivery.
