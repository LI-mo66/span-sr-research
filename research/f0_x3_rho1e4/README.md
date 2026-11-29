# F0 x3 front-rho1e-4 independent continuation

This is an optimization-only continuation branch of the verified F0 toolchain,
not a new architecture experiment. Existing SG6/SPAN/F0 and native helpers remain
unchanged from6e71b81. Promote the successful front1e4 diagnostic314K model,
Adam,scheduler and RNG into explicitformat F0-X3-frontcap-rho1e4-v2.
Never hand a rawdiagnostic-end.pt to the original trainer.

## Evidence and choice

Native313K->314K was exactly reproduced. First-gradient313959 is later than
quality damage:313957 alreadyManga plain-0.49527,x8-0.33577dB vs313K.
Two from313K interventions used identical sample traces/end RNG:
front-rho1e-4 maxpregrad0.1707576, meanL1max0.0280046; front/mid-rho5e-4
maxpregrad0.4529826. Front-rho1e-4 was higher onall6datasets PSNR/SSIM plain+x8
in this1000-update test. It doesnot establish permanent stability or optimalrho.
First warning gradient almost entirely came fromone002205Flickr patch,
not the highest-loss image; do not delete it or label the dataset corrupt.

## Promotion and protocol

Source branch research/f0-x3-frontcap-replay-v1; successful source report has
start313000,1000updates front1e4,no failure. Sourcepoint is its
front1e4/diagnostic-end.pt. Source SHA/report/protocol/steps are recorded and
must stay unchanged. Strict model/Adam/scheduler loading, no optimizer reset,
six-set plain+x8 metric reproduction<2e-6, and saved/reloaded full state/RNG
checks must pass before update314001. Only frozen inference caches may refresh
during metric reproduction; trainable params and optimizer states are unchanged.

DF2K3450 pairs, LR64/HR192, batch64/micro16/accum4, RGBL1,FP32, saved seed10stream.
Native Adam thenproject conv_1/block_1 actualdelta withrho0.0001;
globalclip0.1. No midblock cap. NominalLR1e-4 throughupdate400000, then5e-5.
Original200/400/600/800Kmilestones,gamma0.5 remain. All original data SHA,
geometry and train/eval separation checked. Cache may be regenerated.

Every1K checkpoint and6sets plain+x8. Current/best table reportsbestPSNR and
same-weightSSIM/epoch/update for each dataset; formal selected weight uses
ordinaryDIV2K_valid. New best history starts atpromoted314K, not original1K.
steps.jsonl contains4micro-losses, actualLR, globalpre/postgrad, probe andcaps;
parameter-updates.jsonl containsall proposed/applied tensor delta summaries.

## Stop and failure handling

Keep original microL1>1/nonfinite, wholeL1>max(.1,4*median), probe2x+0.001
guards. Additionally preclip>1 is abort-only: savecomplete before/after,
previous transition, actualbatches/sampletraces/gradients andANOMALY; don't
silently accept/retry/backtrack/skip/reset/decayLR. This guard is a protection,
not the claimed mechanism fix. Existing295K evaluation quality gates retained.
FilesCOMPLETE only meansverified writes, not numerical/quality stability proof.
No automatic shutdown, no training beyondexplicitstage320K.

## Resume

After review, use train.py --resume withsame source/diagnostic/cache/output
and explicit aligned until-update. Protocol fingerprint includes data, source
artifact hashes, model/trainer/helper/newtrainer hashes andenvironment;
stagecap is excluded so it cannot reset LR. Strict committed journals:
epochs314K..current, steps/parameter updates314001..current. Uncommitted
partial tail is backed up before truncation; committedgaps/NaN rejected.
ANOMALY requires review, never silently delete or bypass.

LocalactualF0 CUDA synthetic2+2 diskresume vsdirect4, activecap, unaffected
groups/moments, inference-cache refresh, schema/log recovery and400KAdam/
MultiStep boundary tested. Real314K weights/data/metrics are server-only checks.
