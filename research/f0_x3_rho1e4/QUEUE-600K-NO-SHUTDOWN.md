# Queue550K to600K without shutdown

2026-12-03 user explicitly revoked automatic release at550K and600K and
authorized another50K after the currently running500K-to550K stage.

queue600_no_shutdown.py waits without taking the GPU lock, discovers only
watch_functional_release.py processes with matching --run and a watcher output
under this project's logs, and writes their documented CANCEL marker. It never
signals a trainer or another job. The server bootstrap also immediately writes
CANCEL into both known550K watcher directories before fetching any tools.

After no trainer remains, require successful550K report/status and no ANOMALY.
Wait for cancelled watcher processes to exit. Under the shared GPU lock, require
idle GPU, clean native97c6c88 source, unchanged protocol/controller/streaming
overlay provenance, torch2.2.2+cu121, full550K state/Adam counters, all receipt
hashes and contiguous finite journals, plus enough disk for another50K. Preserve
source550K report/protocol/receipt/gate/parent-best and journal prefix hashes.
Failures retain instance and do not automatically rescue, roll back or change LR.

Launch the same resume_streaming.py and original guarded360.py in a child
process using --until-update600000 --resume. Restore the existing full model,
Adam, scheduler and RNG; do not reset or add optimizer interventions. Wrapper
OS args remain recognizable as a trainer; queue parent is not mistaken for one.
There is a small lock handoff between preflight and the child's own GPU lock;
an intervening unrelated job causes safe refusal, never forced termination.

Original MultiStep:550001 through600000 updates use5e-5; scheduler.step after
update600000 sets the saved LR to2.5e-5 for update600001. This is the original
600K milestone, not an early change. Other model/data/loss/batch/precision and
six-set plain+x8 evaluation settings remain unchanged. Native functional guards
and1K full checkpoints/receipts remain active. No watcher or release command is
started. Final queue status is COMPLETE_600K_NO_SHUTDOWN_REVIEW_REQUIRED.

verify_queue600.py CPU fixtures pass: watcher scoping, no cancellation of
unrelated processes, successful550K/600K report requirements, anomaly rejection,
600K LR convention, parent/trainer distinction, no signal/release calls. Existing
streaming/F0 CUDA equality tests belong to8bd43c5; their code is reused unchanged.
Real550K and600K outcome remains pending; this scheduling change implies no PSNR
gain or permanent numerical stability guarantee.
