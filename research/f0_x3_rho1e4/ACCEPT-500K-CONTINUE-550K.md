# Actual500K acceptance and unchanged additional50K

User's2026-12-02 repeated CPU collection finished exit0, ARTIFACT_ACCEPTANCE
passed=true.141 complete evaluations,140,000 continuous updates since360K,
including100,000 updates in400001-500000. No ANOMALY and no quality-gate
stops. Native97c6c88 source clean; original controller and protocol unchanged.

latest.pt SHA256:
d76337d6372307dd9ca9be99a5c7a884f282b287dd69c0fe0aeccc766a0778d1

epoch00500_u500000.pt SHA256:
ad021be6a60515dea06c8b7dd1ea3a69dc8390fad9bb1bda6e9615ca08fd132f

Protocol fingerprint remains:
d8bdae2c4e660a174bca5de4bd98ea2b583f44095a30488d6e1a13fb27147035

500K model and272 Adam entries finite; all Adam step counters500000,
scheduler last_epoch500000, base2e-4, current5e-5, original milestones
200/400/600/800K, gamma0.5. Python/NumPy/torch/CUDA RNG all present.
400001-500000 used5e-5 throughout.500001-550000 should also use5e-5.

Four new preclip>1 warnings at445860,474072,482904,483531; maximum
3.760523796081543. Postclip never exceeds0.09999997913837433; losses and
fixed probes remained controlled. All front actual-delta bounds pass.
conv_1 projection active40.014%, mean scale0.9520568886473353;
block_1 active100%, mean scale0.5502358777705588. These averages do not
define a fixed effective learning rate or prove constraints have no effect.

Ordinary-DIV-selected486K is the unified best across retained parent/history.
Same486K weight x8 PSNR/SSIM:

| Dataset | PSNR | SSIM |
| --- | ---: | ---: |
| DIV2K_valid |32.582926119506986|0.8900712466489972|
| Set5 |34.610961340641175|0.9288457469805886|
| Set14 |30.5169160258449|0.8452906398434408|
| B100 |29.224341747305|0.8081267662468838|
| Urban100 |28.578472294425055|0.8596682147556913|
| Manga109 |34.24143589531662|0.9483101174237213|

486K weight SHA:
36d6346af679541ce6aaa1be99dffee55d67303f47436d68400ed0542dcb3949

486K vs392K x8 PSNR: Set5-0.01090686,Set14+0.00135669,
B100+0.00524281,Urban+0.02273437,Manga+0.02060280 dB. Not a universal
improvement. Latest491-500K vs481-490K x8 means:DIV+0.00171571,
Set5+0.00328601,Set14-0.00184157,B100+0.00002282,
Urban+0.00157445,Manga+0.00536385. Slow/mixed gains, no observed collapse.

Decision: support the user's requested additional50K to550K without changing
model,16x4 accumulation, loss, clip0.1,rho1e-4, guard policy or LR schedule.
Resume the complete500K state, not reporting-selected486K. Do not claim
permanent stability or guaranteed further gains.550K results remain pending.

launch550_server.sh is a reviewed launch500 derivative: pins accepted500K
SHA/state, preserves source500 reports/receipt metadata, targets550000 and
estimates disk for50K plus53 checkpoint slots/margin. It reuses the exact
unchanged guarded360.py. Generic release watcher explicitly targets550K,
expects190K records/191 evaluations since360K and unchanged5e-5 LR. The
user's automatic-release preference is retained; failures retain the instance.
Local550K watcher tests use mocked release only; server execution pending.

The attached output also contains a Featurize Rust dataset.rs archive-header
panic before the later completed CPU audit. The read-only collector does not
invoke platform dataset extraction. Do not label this as a model failure or
invent its archive-format cause. All original paths now exist; cachedir is
absent. The unchanged trainer will verify every PNG hash, regenerate cache
with its own space check, and verify cached pixels before accepted updates.
No blind download, archive rewrite or dataset replacement is introduced.
