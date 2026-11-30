# x3: abort after the 359K evaluation

User log: QUALITY_GATE 359000 null. Logged updates 359100 through 359600
had mean L1 around 0.019-0.023, preclip norm around 0.027-0.040,
fixed probe around 0.0305-0.0306 and LR 1e-4. Later train.py stopped on
the explicit preclip gradient-shock assertion: 1.0891730785369873 > 1.
The exact attempted update and other measurements require failure.pt.

This is not evidence of postclip >0.1, a quality gate failure, or a scheduler
milestone. Actual step() checks postclip norm <=0.1+5e-6 before Adam.step;
the separate preclip shock guard runs after Adam.step and front projection.
Thus the diagnostic after-state has an attempted optimizer update, while
the formal latest checkpoint remains the last completed evaluation.
The candidate after-state must not be silently promoted to a valid resume.

The cause of the gradient increase, probe behavior at that exact step, actual
uncapped-group updates, and any evaluation damage are not yet established.
Existing two-group caps bound their actual delta norms, not full-network
input sensitivity or every uncapped parameter group. Do not lift the shock
guard, lower LR or change architecture based on this log alone.

inspect_abort_cpu.py only reads artifacts on CPU: before/after finite states,
losses, postclip gradients, actual named-parameter deltas grouped by module,
batch ranges, immutable/unchanged checkpoint receipt hashes, recent steps
and evaluations. It does not verify old whole-journal hashes after appends,
which legitimately differ from the last evaluation receipt. No GPU, model
forward, updates, source edits or artifact writes. Synthetic CPU fixture passed;
real server collection and any GPU replay remain pending.
