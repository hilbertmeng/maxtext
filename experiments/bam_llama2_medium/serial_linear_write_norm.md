# Serial Linear write normalization

Group sw-norm-1229. Runtime codex/loom-serial-width in /home/xd/.codex/worktrees/loom-serial-width/maxtext.
All use Medium TruePile4096 with overwrite, FFN_x width 3238, a serial linear FFN_m and unchanged attention write RMSNorm. New runs target 13500 steps each on UC1a after UE5a queueing.

| RUN | Embedding | FFN_m | Runtime | TPU |
|---|---|---|---|---|
| LoomFormerMediumRoPEOverwriteSerialFFNMLinear | fixed divisor .0016052833 | raw | 3f4085c | xd-v5p-16-swlinear-1222-maxtext |
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearWriteNorm | fixed divisor .0016052833 | per-head RMS | ec213d6 | xd-v5p-16-swln-1222-maxtext |
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearEmbedNorm | per-head RMS | raw | 1f6aca5 | xd-v5p-16-swemb-1229-maxtext |
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNorm | per-head RMS | per-head RMS | 27092a1 | xd-v5p-16-swnorm-1229-maxtext |

Estimate the embedding effect conditional on each FFN_m treatment, and their difference at matched steps. Before training I predicted loss gaps +.002 and +.003 for embedding only and both, respectively. Reports in /data0/xd/bam_diagnostics/mha-compose-1229/norm.

Group sw-post-1229 compares LoomFormerMediumRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWrite (a37a88a, UE5a xd-v5p-16-swpost-1229-maxtext) with dual RMSNorm, and compares the incremental gain with the original LoomFormerMediumRoPEOverwriteSerialFFNMLinearPostAttnWrite over its linear parent. Only the attention write key and gate see ln_2(x + dx). Predicted -.004 over dual RMSNorm.

Group sw-full-1229, same branch commit 96bfcb8, both starting in UE5a. LoomFormerMediumSerialFFNMLinearEmbedAndFFNMNorm (xd-v5p-16-swfn-1229-maxtext) and LoomFormerMediumSerialFFNMLinearEmbedAndFFNMNormPostAttnWrite (xd-v5p-16-swfp-1229-maxtext) use 75+18 rather than 57+18 Q/K. Compare with both matched overwrite variants. Predicted -.006 for full NoPE and an additional -.003 for PostAttnWrite.
