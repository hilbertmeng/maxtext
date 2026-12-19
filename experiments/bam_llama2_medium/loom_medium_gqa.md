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
