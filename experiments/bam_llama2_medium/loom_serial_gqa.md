# GQA and context mixing on serial linear H

Runs use codex/loom-serial-gqa, /home/xd/.codex/worktrees/loom-serial-gqa/maxtext, 8044138.
The base is main ae207fb7, with the context mixer and scoped replication
check from 95786cb and compact GQA support from 7e00475.
LoomFormerMediumRoPEOverwriteSerialFFNMLinear is the shared baseline and LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWO is the
matched 16Q/16KV WO control. No results from the earlier parallel FFN study
enter the additivity denominator.

| RUN | TPU | body/final FFN_x | Params | Gap prior | Speed prior |
|---|---|---|---:|---:|---:|
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearGQA8Q32 | xd-v5p-16-sgqag-1227-maxtext | 2701/3404 | 432131732 | −.0045 | .54 |
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearGQA8Q32CtxHeadMixWO | xd-v5p-16-sgqab-1227-maxtext | 2606/3319 | 432132308 | −.0105 | .50 |

All arms use T4096, TruePile, overwrite, D1200, d75, M32×75 and R256.
The 32Q variants use 32 local O and attention write heads. The two residual
writers (embedding and FFN_m) retain 16 heads each. Only the combined arm
mixes 32 context heads before the vector output projection. Attention writes
use the original context plus local O in both. Temporary KV padding for
Pallas is removed before grouped Splash. KV cache is half the 16/16 parent.
The GQA attention delta is 34,663,504 and the 32-head mixer adds another
6,120,576 parameters. FFN_x pays 3600 parameters per unit.
The measured interaction includes the additional FFN_x charge for expanding
the mixer. It is an equal-parameter comparison, not equal training compute.

Group loom-serial-gqa-1227. UE5a primary, UC1a backup. Scheduled 13,500 steps.
Native vs fused gradient tests, shape, budget, sharding guard, summary writer
and sealed config checks passed. Window data, AOT logs and addition.py in
/data0/xd/bam_diagnostics/loom-serial-gqa-1227. The latter reports the ratio of combined loss reduction to
the sum of both single reductions on five common windows. Prior 92%.
