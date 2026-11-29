# External320K to340K supervisor

Source97c6c88045d0f93625fb812b121c614dcdc9e54a remains fixed/clean on server.
Do not checkout this manager commit into the training tree: train.py/helper
hashes are part of the saved protocol. Extractmanager bygit show to/tmp and
save a provenance copy under the newignored logs stage.

User CPU acceptance:320K run/checkpoint,7artifactSHA,6000continuous finite
step/parameter-update rows, model/Adam/RNG/scheduler passed. Oldmanager status
FAILED after final shell I/O remains as forensic record; native run is verified
COMPLETE320K. Numerical stage passed, not a global stability guarantee.

Both front caps active6000/6000, mean scalesconv1=.5242753913,block1=.2752108028.
This continuously changes updates, not a rarely-used safeguard; averagedscale
is not a fixed effectiveLR or proof of no convergence effect. Keep settings
unchanged now to avoid confounding. Recent3-vs3 x8means:DIV+.00020141,
Set5+.01570286,Set14+.00054995,B100+.00117352,Urban-.00636233,Manga-.00554628.
No clear general sustained growth; do not loosenrho based on this alone.

Manager directly runsPython subprocess without a post-training shell statuscopy.
This removes that orchestration step, not a claim of repairing NFS/storage.
It CPU-verifies full source artifacts/data paths before takingfcntl GPUlock,
rechecks checkpointSHA after lock, resumes originaltrain.py to340K with no
model/rho/LR/loss/guard changes. All native1Keval/checkpoint/current-best and
failure captures remain. It audits final artifacts, writes atomicstage status
from actual native report. Nonzerochild orfailedaudit retains instance.
No automatic release/retry/backtrack/optimizer reset or source status overwrite.
