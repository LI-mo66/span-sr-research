# 550K startup: bounded-memory journal recovery

2026-12-02 user server evidence: no trainer/monitor/GPU process, no accepted
500001 update, status still CHECKING_ORIGINAL_PNG_AND_CACHE_PIXELS, previous
accepted500K report intact. Parameter journal9.397GiB, steps0.112GiB; host54GiB
RAM. PNG hashes passed and cache pixel checks printed through7750/7756.
Kernel logs unavailable, so OOM termination is not kernel-confirmed. Simultaneous
monitor disappearance also remains unexplained; do not label it proved OOM.

Proven code defect: native train.committed reads the entire journal as bytes,
decoded lines, parsed dictionaries and canonical encoded output simultaneously.
The parameter journal return is discarded by the controller. Memory scales with
all historical per-parameter dictionaries and can exceed available RAM. This is
a journal-recovery implementation defect, not new evidence of model divergence.

Fix: resume_streaming.py imports the exact reviewed guarded360 controller, then
installs a read-only replacement for its native committed function. It validates
every record, ordering, count and finite value, without retaining parameter rows.
Epoch records remain a small list. Step records are reiterable; the controller
consumes the same complete sequence of loss values and final rolling1000 values.
Clean file bytes are unchanged. Partial tails, forward gaps, duplicates, extra
updates and invalid values stop recovery and preserve evidence. No auto-trimming
or history reconstruction is performed. An8MiB per-line I/O safety bound limits
malformed-file allocation; it is not a gradient/loss/model constraint.

Original controller SHA:
f8866629c543c74db425de5d2cbe198912626139c07df94d34e785141dcbfb67

Native pinned worktree97c6c88045d0f93625fb812b121c614dcdc9e54a and original
mathematical protocol remain unchanged. The overlay is a real implementation
change and is separately recorded by execution-overlay.json and continuation
plan, including its own SHA. Do not claim all execution code stayed unchanged.
No network, optimizer update, Adam moments, LR schedule, clip/rho, data order,
batch, precision, RNG or evaluation changes are introduced.

launch550_streaming_server.sh creates a new stage:
FEAT-X3-FUNCTIONAL-500K-550K-06-R1. It accepts only the observed stale startup
status or successful500K status, then independently requires accepted500K report,
known full/immutable checkpoint hashes, all10 exact500K receipt file hashes,
finite full state,272 Adam counters, LR5e-5, source pin and clean worktree. Any
new history changes block this recovery. Failed-stage logs are preserved; source
status is not overwritten merely to bypass preflight. Backup metadata is copied
into R1 before training. Full PNG/cache checks still run in the original trainer.

Wrapper OS argv includes --controller guarded360.py and --output RUN, allowing
the existing release watcher to recognize the active trainer. After550K the
unchanged watcher requires successful report, full-state/hash/journal/LR audit,
persistent work storage, no active trainer and no unrelated GPU computation,
then requests Featurize instance release. Failure retains instance. Platform
release request acceptance is not independent proof of final power-off.

Local verification:
- verify_resume_streaming.py: clean rows/reiteration/rolling1000 match; epochs
  list unchanged; Python RNG and file bytes unchanged; reject gap, duplicate,
  nonfinite, malformed/partial/tail and changed files without altering evidence.
-12000-row fixture54,168,894 bytes, tracemalloc peak89,038 bytes; no retained
  parameter list. This is Python allocation on this fixture, not server RSS.
- verify_streaming_f0.py: actual F0 CUDA direct4 exactly equals disk2 + recovery
  overlay +2 for full model/Adam/scheduler/Python/NumPy/torch/CUDA RNG. Legacy
  and new committed rows/loss window equal. Local4060Laptop,torch2.9.1+cu128;
  small synthetic integration, not a real server500K replay or long stability proof.
- verify_functional_release.py:550K success checks and failed-state rejection,
  platform calls mocked. No actual local shutdown.
- Bash syntax and embedded Python preflight compile passed.

Server acceptance still required: PASS_500K_ALL_RECEIPT_SHA,
JOURNAL_STREAM_PASS parameter-updates.jsonl140000,
TRAINING_500000_TO_550000 and first GUARDED_RHO1E4 update500001 at5e-5.
This removes whole-journal memory growth in the reviewed resume path; it does
not guarantee absence of unrelated process/storage/hardware failures or PSNR gain.
