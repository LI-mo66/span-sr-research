# Move the start earlier instead of accepting an already-degraded start

User2026-11-29: same-start313957 evaluation stopped as designed before any43-step
trial: Manga plain-0.49527147dB, x8-0.33576889dB vs313K. DIV plain-0.18500745,
x8-0.10341848. This confirmsfirst-gradient313959 is later than quality damage;
it is not a healthy start or the unique causal onset. Keep the failed-start report.

New mode --from313k loads immutableepoch00313_u313000.pt with verifiedSHA
4caae62a7c0415e232f66e711fc635e1ba5f06221c505ee82a6fd31b34251636.
Two candidates each313001..314000(1000updates): front rho0.0001, or existing
front rho0.0005 plusblock2/3rho0.0005. Original model, fullAdam/scheduler/RNG,
loss, nominalLR1e-4 andclip0.1 remain unchanged. Actual update rules differ.

Reuse previous EXACT_1000_UPDATE_REPLAY_AND_PNG_RECHECK_PASS reference and
immutable314K metrics; no native reference training repeated. The independent
CPU sampling oracle predicts all64-per-update sample/crop/augmentation records
from313K PythonRNG and actual PNG dimensions; its final RNG must equal native314K.
Each candidate's traceSHA and all4ending RNG states must match native reference.
Oracle checked against actual officialsample() including64x64 zero-margin crops.

313K checkpoint metrics are reused as baseline (previous GPU job reproduced
itsDIV/Manga plain+x8 directly fromPNG); both candidate endpoints freshly evaluated
on all6sets plain+x8. Per-image gradient attribution at313959 remains diagnostic.
No automatic winner, long training, resume conversion or release. Reports must
distinguish reused native reference from a freshly replayed native reference.

PASS means controlled experiment completed, not a final root-cause/stability fix.
