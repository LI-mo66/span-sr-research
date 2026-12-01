# Actual400K acceptance and unchanged400K->500K continuation

User's2026-12-01 CPU output verifies complete400K state,40,000 continuous
updates and41 evaluations from360K. No ANOMALY;40 quality gates present,
all null. Model and all272 Adam states finite; every Adam step counter400000.
RNG includes Python/NumPy/torch/CUDA. Source97c6c88 clean and unchanged.

Latest checkpoint SHA256:
9a0d983b69f7d7cc6addf255dbe13c7b84c80687be8a97e39042f595d3cce762

Immutable epoch00400_u400000.pt SHA256:
e804461a7f6c413e86cfd04948237d72a95daf72aebe93866ba770d620c1b6be

Protocol fingerprint:
d8bdae2c4e660a174bca5de4bd98ea2b583f44095a30488d6e1a13fb27147035

The400000th update used1e-4. Scheduler after400K stores5e-5, base2e-4,
milestones200/400/600/800K, gamma0.5. Future400001 starts5e-5.

Two gradient warnings:360264 preclip1.2891631126403809 and393698
preclip2.4774389266967773. Postclip norms0.09999992698431015 and
0.09999996423721313; fixed-probe changes small, losses0.02512224/0.02245034.
Both full warning captures exist. All front delta bounds pass.
Projection active40,000/40,000 for each group, mean scalesconv1
0.5415472450282278 andblock1 0.27999195635338775. These are continuous
update constraints, not fixed effective learning rates. Do not loosen them
solely because current metrics appear to plateau.

Unified ordinary-DIV selected checkpoint392K, also beats archived351K
ordinary-DIV best.392K SHA:
fd61d76936a02238a04c23268af0e8b153532a89bd9664a4b52ef912fb3df8eb

Same392K weight x8 PSNR/SSIM:

| Dataset | PSNR | SSIM |
| --- | ---: | ---: |
| DIV2K_valid |32.569558034309004|0.889839920544722|
| Set5 |34.62186819767832|0.9288178422242733|
| Set14 |30.515559339635665|0.8449584230092961|
| B100 |29.21909894001382|0.8078895281507694|
| Urban100 |28.555737925869302|0.8594386010666878|
| Manga109 |34.220833095326675|0.9481387297265417|

Recent391-400K vs381-390K x8 means:DIV-0.00066457,Set5-0.00914071,
Set14-0.00252701,B100-0.00292661,Urban-0.00134557,Manga+0.01114959.
This is mixed/near-flat behavior, not a broad continuing improvement or
evidence of collapse.400K scores predate any update made using5e-5.

Decision: support another stage to500K under the original LR plan, with the
same model, loss,16x4 accumulation, clip0.1,rho1e-4 and functional guards.
Resume latest400K full state, not the reporting-only392K selection. No
from-zero screen or speed changes. No claim of permanent stability or of
future PSNR improvement.500K continuation remains pending user execution.

The fixed52e3caa guarded360.py already implements --resume and a stage
limit excluded from the protocol fingerprint; no trainer change is needed.
The historical run ID endingU400K remains its identifier, not its stage cap.
Before starting, preserve400K status/report and400K receipt metadata under a
new stage log directory, because the live report will describe the later stage.

The external watch_functional_release.py generalizes only the release target
gate. It waits for the matching trainer, accepts only the requested stage's
exact success/count/LR/full-state/persistent-storage checks, then requests
platform release. The user's latest auto-shutdown preference is retained.
Old400K watcher is not restarted or reused. All local platform calls in
verify_functional_release.py are mocked; actual500K release remains pending.

The observed400K release logs endREQUESTING_PLATFORM_RELEASE while the user
observed the instance shut down. Host termination can prevent writing the
response; it does not contradict passed training/artifact checks. Original
data path counts are all present and the cache directory exists in the user's
current environment; runtime SHA/pixel validation still runs before resume.
