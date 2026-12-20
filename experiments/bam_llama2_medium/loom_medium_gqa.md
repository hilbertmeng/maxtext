# LoomFormer Medium grouped-query comparison

The control is LoomFormerMediumRoPEOverwrite (b7724d4, 13,500 steps).
All four runs keep D=1200, d=75, 57 NoPE + 18 RoPE, M=75×32, R=256,
18 layers and T=4096. The direct loss comparison uses aligned training windows.
BamMHAMediumPropC256TruePile supplies the common reference for gain multipliers.

| RUN | Q/KV | Q per KV | FFN x / m / final x | Parameters | KV bytes vs control | Predicted final loss gap | Predicted steps/s |
|---|---|---|---|---:|---:|---:|---:|
| LoomFormerMediumRoPEOverwrite | 16/16 | 1 | 2510/1128/3904 | 432112228 | 100% | 0 | .7244 observed |
| LoomFormerMediumGQA6 | 18/6 | 3 | 2537/1141/3952 | 432113574 | 37.5% | −.0015 [−.005,+.003] | .68 |
| LoomFormerMediumGQA4 | 20/4 | 5 | 2500/1123/3898 | 432113624 | 25% | +.003 [−.003,+.009] | .65 |
| LoomFormerMediumGQA8 | 24/8 | 3 | 2363/1054/3705 | 432112428 | 50% | +.004 | .63 |

The ordinary FFN to complete memory FFN parameter ratio is
3600 x / (3600 m + 458000) in the first 17 layers. The final layer omits
both writes. Only Q, local O and attention writes grow with query count.
Embedding and memory FFN writes keep 16 heads. Each V up projection starts
from the first local O up projection of its group and trains independently.
The Pallas read uses temporary padding internally. Splash consumes compact KV.
The cache ratios count K and V only. Training still pays for additional queries.

The hypothesis is that more query and local O heads can offset moderate KV
sharing, while five queries per V may constrain content diversity. The two
points jointly vary Q, KV and FFN widths, so their difference measures the
budget tradeoff, not a pure KV effect.

Implementation in codex/loom-medium-gqa at 7e00475, worktree
/home/xd/.codex/worktrees/loom-medium-dme/maxtext. TPU names are
xd-v5p-16-gqa6-1219-maxtext and xd-v5p-16-gqa4-1219-maxtext. Registry
group loom-medium-gqa-1219 reports together every 4000 steps with no early
elimination. Both use the 13,500 step TruePile schedule, full remat and tuned Splash.


The 24Q/8KV follow-up (bea4dbb) uses xd-v5p-16-gqa8-1219-maxtext.
It matches the group size of 18Q/6KV and exchanges 14,241,600 FFN parameters for
14,241,800 attention parameters compared with the 16Q/16KV control.

LoomFormerMediumGQA8Q32 (edb0e25 on codex/loom-medium-gqa, xd-v5p-16-gqa8q32-1219-maxtext)
tests four queries per KV head at the same 8KV cache footprint. Widths
2152/949/3404 give 432111332 parameters, 896 fewer than the control.
Pre-run prediction was +.003 loss against 24Q/8KV and .54 steps/s.

## Handoff after training

All four GQA runs completed 13,500 steps and released their resources.
The group is archived. No follow-up launch is pending. The main branch
records the classes in MaxText/exp.py. The implementation lives in
codex/loom-medium-gqa, including the 32Q variant at edb0e25.
The final plot and source reports are in /data0/xd/bam_diagnostics/loom-gqa-1219/
(training-progress-20261219-220152-885739.png, r13.json, r20.json, r24.json, clean.json).

Final five aligned train-loss windows through 13,400 vs 16Q/16KV overwrite,
with BamMHAMediumPropC256TruePile as the gain reference:

| Q/KV | Loss gap | Gain multiplier | Approx. steps/s |
|---|---:|---:|---:|
| 18/6 | +.00565 | .9664 | .690 |
| 20/4 | +.01073 | .9362 | .672 |
| 24/8 | +.00146 | .9913 | .622 |
| 32/8 | −.00417 | 1.0248 | .540 |

At fixed 8KV, 32Q beat 24Q by .00563 (1.0338×), reversing the prediction.
It still trailed full-NoPE LoomFormerMedium by .00186. The open question is
whether a standard Transformer benefits as much from 24Q to 32Q. A proposed
comparison would hold KV=8, d=75 and total parameters fixed, and subtract
the Transformer loss improvement from LoomFormer's .00563. More Q heads in
LoomFormer also increase local O and write heads. Equal parameters do not
imply equal compute. Neither the Transformer pair nor full-NoPE 32Q/8KV
was authorized or launched in this experiment.
