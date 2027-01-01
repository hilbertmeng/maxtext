# XL dual write normalization and Q/K geometry

Branch codex/loom-serial-width in /home/xd/.codex/worktrees/loom-serial-width/maxtext, runtime c01102c52ca42aaab3f91611b008f55e16f34d5c, group xl-dual-write-1230. Local logs and checks under /data0/xd/bam_diagnostics/xl-dual-write-1230. Each v5p-32 RUN targets 50,000 steps of 128 x 4,096 TruePile tokens. UE5a primary, UC1a backup. Report together every 5k. No elimination.

| RUN | TPU | Q/K | FFN_x | FFN_m |
|---|---|---|---:|---|
| LoomFormerXLRoPEOverwriteEmbedAndFFNMNorm | xd-v5p-32-xlwno-1230-maxtext | 72+24 | 4048 | parallel SwiGLU 1827 |
| LoomFormerXLRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNorm | xd-v5p-32-xlwns-1230-maxtext | 72+24 | 5235 | serial linear 1920 |
| LoomFormerXLSerialFFNMLinearEmbedAndFFNMNorm | xd-v5p-32-xlwnf-1230-maxtext | 96+24 | 5235 | serial linear 1920 |

All runs normalize each head's embedding and FFN write values, with ordinary pre-attention write controls. Final FFN_x stays 6277. Serial variants reinvest 1827 minus 1920/3 = 1187 per writing layer and add 27 x 1920 norm parameters. Total 1,432,396,996 parallel and 1,432,448,836 serial. Tuned Splash and Pallas reads/writes with full remat. Unit checks cover full-size parameter counts plus interpreted Pallas and native forward/gradients on reduced shapes.

Matched comparisons measure the joint effect of serial linear writing and FFN_x expansion under overwrite, then full NoPE vs overwrite under serial linear writing. Compare gain ratios against Llama2XLPropTruePileMHA. BamXLPropV5SwiGLUWriteVNorm is an approximate full-NoPE parallel reference only, with a different implementation. No direct causal claim for the full interaction. Prior estimated gains .006 then .001, startup .52/.53/.52 steps/s.

At step 17162 serial overwrite moved from the slow UC1a lease to xd-v5p-32-xlwnsr-1230-maxtext with the same AOT. First resumed step 17163. The original machine was released after progress confirmation. Transfer logs on tpu-ag in logs/xlwnsr-1230.

Additional paired group xl-post-write-1230 uses LoomFormerXLRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWrite on xd-v5p-32-xlwnp-1230-maxtext, same branch, runtime 403aedf. Only the attention write key and gate take ln_2(x + dx). Direct comparator is serial linear overwrite. Prior loss gap -.003 and .56 step/s.

Group xl-xw-1231 tests LoomFormerXLRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWriteSharedXW on xd-v5p-32-xlxw-1231-maxtext, same branch at c3ff4d6. Reuse the post-attention address features for both writes, retaining separate final address projections and the original post-FFN value and gate. Return 133 FFN_x units per writing layer for a width of 5368. Total 1,432,396,996. Predicted -.004 vs the direct PostAttnWrite parent at .56 steps/s.

Shared XW transferred xd-v5p-32-xlxw-1231-maxtext at CP21993 to LoomFormerXLRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWriteSymPreDCG4, group xl-sym-0101. Fresh 50k run from 738d58ba2c49a18b2fe9b9d692f114b9025c6868 on codex/loom-xl-sym4 in /home/xd/.codex/worktrees/loom-xl-sym4/maxtext. Compare directly with independent PostAttnWrite. Four pre groups of five, one post group of twenty, .9 diagonal and .05 dynamic gates, unmodified write content. Prior -.013 and .46 step/s. FFN widths 5174/6202 for a total of 1,432,447,156.
