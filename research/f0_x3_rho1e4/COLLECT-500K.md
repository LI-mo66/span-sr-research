# Read-only500K acceptance before a possible additional50K

User reported500K training finished on2026-12-02 and requested acceptance
before continuing50K. No500K measurements are known yet. Do not start550K
or declare a quality/stability pass before reviewing the server output.

collect_stage_cpu.py, with collect400_cpu.py as its downloaded helper, runs
CPU-only against the existing guarded360.py copy from the actual500K stage.
It verifies controller provenance, complete checkpoints, receipt hashes,
native code/source inputs, LR/milestones, all Adam step counters and RNG.
It verifies cumulative360001-500000 records separately from current-stage
400001-500000 records, front caps, postclip norms and warning consistency.
It reports fixed500K, prior400K-stage best, current same-weight best and all
ordinary/x8 metrics,10K windows and per1K x8 points. No image decoding or
cache/data recovery is required; availability is reported separately.

Local CPU fixtures cover140K cumulative and100K new records, the400K LR
boundary,5e-5 over400001-500000, warning filtering,141 metrics,500K/550K
window boundaries and earliest-DIV tie selection. Existing400K fixtures also
pass after factoring the shared streaming summary. No production trainer,
optimizer, loss, architecture, guard or evaluation code is changed.

The new collector only prints output. The launcher writes its own downloaded
files to/tmp and a separate collection log to persistent records. It does
not train, resume, alter artifacts, use GPU or request platform release.
At500K the scheduler/optimizer should still store5e-5; it remains5e-5 if the
next stage is500001-550000. The next scheduled reduction is at600K.
