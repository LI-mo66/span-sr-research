# Two short mechanistic counterfactuals, not a long-training fix

User evidence2026-11-29: first-gradient313959 loss0.024392->0.024981 after
current update; frozen rollbackblock1 reduces postloss0.0002969, conv1 reduces
0.0001919. At peak313989 the update improves batchloss0.063277->0.062652;
rolling back front groups worsens loss. Midblock2/3 updates grow, block3 raw
product reaches3.85e6 while main reaches16. This is amplification/saturation
evidence, not proof that the largest midblock update caused onset.

Use saved previous.before at313957, check its all-six-set plain/x8 scores first.
If any is>0.20dB below313K, stop and request earlier start rather than testing
an already-damaged start. Perform per-image gradient attribution at313959 on
the ORIGINAL16-image microbatch graphs; highest loss is not assumed to be the
highest gradient contributor. No optimizer updates occur in attribution.

All arms use same model/Adam/scheduler/RNG and43 sampled updates313958..314000:
reference existingfrontcap0.0005; candidatefrontcap0.0001; candidateoriginal
frontcap plus block2/3cap0.0005. Globalclip0.1, LR1e-4, architecture unchanged,
Adam moments preserved. Tighterfront value is a diagnostic intervention, not
a proven optimum. Candidate2 tests whether limiting the observed mid updates
is sufficient; it does not assume midblocks are the sole cause.

Reference must reproduce final weights/Adam/scheduler/RNG exactly; candidates
must use identical sample/augmentation traces. Evaluate all6sets plain+x8 for
same starting state and each completed endpoint. No automatic winner, rescue,
long training, or shutdown. Diagnostic endpoint format is not a candidate
training-resume checkpoint. Compare numerics AND full metrics before follow-up.

Local actualF0 CUDA synthetic checks passed for group bounds, unchanged
untouched params/Adam moments/LR/shape and per-image projected-gradient sum
reconstructing native total preclip norm. Rerun checks on server first.
