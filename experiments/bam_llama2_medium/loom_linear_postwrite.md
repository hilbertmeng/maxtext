# Post-attention write controls without context head mixing

LoomFormerMediumRoPEOverwriteSerialFFNMLinearPostAttnWrite directly inherits LoomFormerMediumRoPEOverwriteSerialFFNMLinear.
The only architecture flag changed is loom_post_attn_write=True. Both run
serial linear FFN_m, 3238/3904 FFN_x, overwrite and no context mixer.
Use ln_2(x + dx) to generate attention memory addresses and write gates.
The content remains normalized context + local O (normalized after addition).
The fixed embedding divisor, FFN_m writer and 16/16 heads remain unchanged.

Runtime aa93aca in codex/loom-linear-postwrite at /home/xd/.codex/worktrees/loom-linear-postwrite/maxtext, derived
from fed7e6a for the exact historical PostAttnWrite path. Main 87a212f2
has no new applicable training, optimizer, summary writer or checkpoint fixes.
The guard differences cover unrelated low-rank projections. Sealed config,
formal parameter/WD and native vs fused gradients passed (432132628 params).
xd-v5p-16-linpost-1228-maxtext, UE5a primary / UC1a backup, TruePile 4096,
13500 steps, group loom-linear-post-1228. Artifacts: /data0/xd/bam_diagnostics/loom-sym-pre-1228/post*.
Prior −.0015 vs the unmixed parent, .71 steps/s.

The separate historical WO pair used 95786cb and fed7e6a. Compare the two
within-parent gaps at identical steps. The full WO pair improved .000195.

## FFN_m controls from the pre-FFN residual

LoomFormerMediumRoPEOverwriteSerialFFNMLinearPreFFNWriteControls is an independent child of LoomFormerMediumRoPEOverwriteSerialFFNMLinear.
Its content stays on ln_m(x_mid + df_x) while the FFN_m gate and address
use ln_2(x_mid). The attention writer does not change. Total parameters
432132628, same as parent. Native and fused loss/gradient checks passed.
A single-layer probe verified unchanged content and changes to both controls.
Runtime aa0a791, xd-v5p-16-linfc-1228-maxtext, same branch and report group.
Pre-run prediction +.0035 loss gap and .72 steps/s. See fcprobe.py, fcgrad.log
and fcaot.log in the same diagnostics directory.

## Matched outcomes

All five runs completed 13,500 steps. Loss means use the last five
aligned windows from 12,600 through 13,400.

| Architecture | Default attention control | PostAttnWrite | Post minus default |
|---|---:|---:|---:|
| Serial linear | 2.245690 | 2.243519 | −.002171 |
| Serial linear with WO | 2.238718 | 2.238524 | −.000195 |

The improvement from the post-attention controls is .001976 smaller on WO.
This interaction is descriptive, based on one training trajectory per arm.
The independent pre-FFN control variant ended at 2.249081, +.003392 vs the
unmixed parent. Every final window favored keeping the post-FFN write
controls. The test cannot separate the gate from the address contribution
or the effect of using ln_2's scale from that of the earlier residual.
See post13.json and matched-post.json for measurements.
