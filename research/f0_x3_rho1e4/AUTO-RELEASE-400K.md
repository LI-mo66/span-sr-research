# Optional external release watcher for the already-running400K job

User explicitly requested automatic shutdown after completion on2026-11-30.
This opt-in watcher overrides no trainer flags and does not restart training.
The native report still correctly says automatic_shutdown=false; the external
watcher alone owns the release request.

watch400_release.py polls the exact guarded360.py --output run process, with
no GPU use and no GPU lock during training. It checks the platform release
CLI at startup. After the trainer exits it requires the exact successful400K
status/report, no anomaly or quality stop, and the existing final audit.
It then acquires the shared GPU lock, verifies controller provenance, repeats
the actual CPU full-state/hash/journal/LR audit, verifies source input hashes
and persistent work paths, flushes owned artifacts and records the selected
weight hash. Run/code/results already reside on work; no redundant run copy.

It waits30 seconds with a CANCEL marker, rechecks trainer/GPU inactivity and
success, persists release intent, then runs featurize instance release once.
It never issues kill signals, modifies training files, deletes data or invokes
global sync. A new queued GPU task, artifact failure, training failure or CLI
failure prevents an unchecked release. Response timeout is recorded as unknown,
not blindly retried. API return0 means command accepted, not independent proof
of platform power-off. Runtime datasets/cache outside work are not archived.

Local tests are CPU-only with every release call mocked: reject partial,
quality-stop, anomaly, incorrect LR and source-status cases; test exact process
matching, intent-before-command, failed API and timeout recording. No actual
instance has been released by local tests. Server CLI/auth/power-off are pending.
