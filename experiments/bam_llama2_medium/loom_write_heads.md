# Independent write-head counts on linear serial H

Parent LoomFormerMediumRoPEOverwriteSerialFFNMLinear (3f4085c) has 16 heads
on all paths. These controls keep attention, attention writes and read ports
at 16 heads, width 75, M at 32 slots, R256, overwrite, serial timing, and
the original embedding divisor. Each head adds one outer product. The initial
matrix rank is at most min(32, write heads). Unchanged per-head initializers
and gates mean total write energy may also change.

Each added head costs 1200×75 + (256+1)×32 + (1200+1) = 99,425 parameters.
Only FFN_x pays the difference (3,600 per unit). The embedding charge occurs
once and is spread across the first 17 layers. FFN_m charges occur on all
17 write layers. The last vector FFN absorbs integer rounding. No change to
Pallas kernels. The native/full-model interpreted gradient check also covers
different attention and FFN_m write head counts.

| RUN | TPU ID (v5p-16) | M writer heads (FFN, embedding) | FFN_x (body, tail) | Parameter delta | Prior gap | Prior steps/s |
|---|---|---|---|---:|---:|---:|
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearWrite8 | xd-v5p-16-whf8-1224-maxtext | 8, 16 | 3459, 3903 | -200 | +.003 | 0.72 |
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearWrite24 | xd-v5p-16-whf24-1224-maxtext | 24, 16 | 3017, 3905 | 200 | -.001 | 0.7 |
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearEmbedWrite24 | xd-v5p-16-whe24-1224-maxtext | 16, 24 | 3225, 3904 | -200 | -.001 | 0.72 |
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearEmbedWrite32 | xd-v5p-16-whe32-1224-maxtext | 16, 32 | 3212, 3904 | -400 | -.0015 | 0.72 |

Runtime fb589a8 in codex/loom-write-heads at /home/xd/.codex/worktrees/loom-write-heads/maxtext.
Main snapshot 8b7d5cb6. See /data0/xd/bam_diagnostics/loom-write-heads-1224 for the AOT and validation logs.
All runs use s13500, TruePile 4096, tuned Splash, Pallas, full remat, UE5a
primary and UC1a backup. Group loom-write-heads-1224 reports the four curves
together every 4000 steps with no planned eliminations. Common gain reference
BamMHAMediumPropC256TruePile.

## Completed comparison

Final five matched windows, 12,600 through 13,400 against 16/16.
The medium parent averaged 2.245690 at .71775 steps/s. The speed comparison
uses steps 20–99 and is not paired on the same TPU.

| Variant | Loss | Gap | Multiplier | Throughput delta |
|---|---:|---:|---:|---:|
| FFN_m 8 | 2.246447 | +.000758 | .99573 | +3.86% |
| FFN_m 24 | 2.243988 | −.001702 | 1.00964 | +2.20% |
| Embedding 24 | 2.244621 | −.001068 | 1.00604 | −.26% |
| Embedding 32 | 2.248531 | +.002842 | .98396 | −.23% |

FFN_m 24 beat embedding 24 in all 37 available aligned windows from 6k.
The windows are correlated and the study uses one seed. The embedding 32
prior was wrong. More rank capacity alone did not predict lower loss.
An untested 24/24 combination would use body width 3004 and last width
3905 at the exact parent budget. All four runs completed without preemptions.
Resource and checkpoint closeout verified. See r13.json and leases.json
in the artifact directory above.

## Joint 24/24 follow-up

LoomFormerMediumRoPEOverwriteSerialFFNMLinearWrite24EmbedWrite24,
commit 605dc7c, codex/loom-write-heads, xd-v5p-16-whboth-1224-maxtext.
The only main changes since the original fork were ledger entries in exp.py.
Uses 3004 / 3905 vector widths. Extra charge 18 × 8 × 99,425 = 14,317,200
is paid by (17 × 234 − 1) × 3600, leaving 432,132,628 parameters.
Formal budget, shape, full gradient and summary writer tests passed.
Both direct 16/16 and stronger 24/16 controls are registered.
The study-specific combo_metrics.py in the artifact directory measures
(16/16 loss minus joint loss) divided by the sum of both standalone loss
reductions over five common windows. Predicted retention 80%, reduction
.00222 vs 16/16 and .00051 vs 24/16, speed .73 steps/s. Report every 4k
in loom-write-combo-1224, no scheduled early elimination.

## 32 FFN_m heads only

LoomFormerMediumRoPEOverwriteSerialFFNMLinearWrite32 uses commit 3b48d58,
codex/loom-write-heads, xd-v5p-16-whf32-1224-maxtext. It leaves embedding
and attention writes at 16 heads and raises the linear write width to 2400.
Body FFN_x 2796 and final width 3906 leave +400 parameters vs 16/16.
No training infrastructure changes since the original fork. Sealed config,
summary writer tests, native and fused loss/gradient checks passed. The prior
was −.001 vs 16/16, +.0007 vs 24/16 at .72 steps/s. Included in the same
report group, excluded from the 24/24 additivity calculation.

## Follow-up outcomes

The joint arm stopped at checkpoint 9816 on user request. Last five aligned
windows 8600–9400 gave reductions +.001761 (24/16), +.000576 (16/24)
and −.001573 (24/24) relative to 16/16. Retention was −67.3% and the
shortfall vs additivity was .003910. The joint arm lost .003334 to 24/16
on those same windows. See combostop.json and combo_metrics.py.

32/16 completed 13,500. The initial lead reversed by 1.4k. Final five gaps
were +.009577 vs 16/16 and +.011279 vs 24/16, missing the expected small
improvement vs 16/16. See ff32_13.json. Both runs finished without preemption,
with verified checkpoints and resource release. At this budget 24/16 remains
the best tested point. Width, update energy and head counts change together.
