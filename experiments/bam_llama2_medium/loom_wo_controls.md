# WO follow-ups

Reporting group loom-qr-1227 includes five independent changes to 16Q/16KV
LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWO (95786cb). The older narrow groups
loom-predc-1227 and loom-postwrite-1227 have their public cadences disabled.
Use the latest five common 200-step windows at the end of the 13,500-step
schedule to compare train loss. The ranking prediction was locked before
reading the new loss curves. Evaluate all ten pairwise orderings.

| Predicted order | Configuration suffix | Gap vs WO | Predicted steps/s | v5p-16 ID |
|---|---|---:|---:|---|
| 1 | PreDCG2 | −.005 | .52 | xd-v5p-16-predcg2-1227-maxtext |
| 2 | PreDCG4 | −.003 | .60 | xd-v5p-16-predcg4-1227-maxtext |
| 3 | PostAttnWrite | −.0025 | .68 | xd-v5p-16-ctxpost-1227-maxtext |
| 4 | QRHeadMix | −.002 | .67 | xd-v5p-16-qrom-1227-maxtext |
| 5 | QRScale | −.0005 | .685 | xd-v5p-16-qros-1227-maxtext |

PreDC (a1f6f63) and PostAttnWrite (fed7e6a) use codex/loom-kronecker-wo,
/home/xd/.codex/worktrees/loom-kronecker-wo/maxtext, with supplied AOTs. PreDC groups have width 8 and 4
respectively. The post-attention option uses ln_2 of the updated residual
for write address and gate, preserving attention write content. QR controls
use 1d964cb on codex/loom-serial-gqa in /home/xd/.codex/worktrees/loom-serial-gqa/maxtext.
All plans use TruePile 4096 on v5p-16 with UE5a primary, UC1a backup.

## Separate DeltaWrite group

Both runs use 0ff0a11, codex/loom-kronecker-wo, same worktree and plan.
XW (xd-v5p-16-dwritew-1227-maxtext) generates the erase gate from the write
address bottleneck. X (xd-v5p-16-dwritex-1227-maxtext) uses the normalized
residual. Group loom-delta-write-1227 has its own clock. Initial predictions
relative to WO were −.002 and −.001 respectively, both .65 steps/s.
The expanded ranking, before reading either Delta loss trajectory, is
G2 > XW > G4 > X > PostAttnWrite > QRHeadMix > QRScale. The other five
arms already had early observations, so this is a prospective insertion
into the previously locked ordering. Check all 21 pairs at completion.
