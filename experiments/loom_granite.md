# Granite 3.1 Base adaptation with Loom attention

**Design review. No training RUN or assigned training TPU.** Wait for explicit
confirmation before launching. The implementation lives in
`/home/xd/.codex/worktrees/loom-granite/maxtext` on `codex/loom-granite`,
branched from `219bb322`. Current draft `3c466a20`. See the five classes at the end of `MaxText/exp.py`.
The model is in `MaxText/layers/granite_loom.py`. The local training stack uses
Linen, JAX 0.8.1 and the existing checkpoint and AOT infrastructure.

## Architecture confirmed on 2026-12-20

All four students use M = **64 × 32** (content × slots), stored as
`[batch, time, 32, 64]`, R = **256**, and **48 NoPE + 16 RoPE** by overwrite.
16 Q heads and 8 KV heads give the same 1024 KV elements per layer per token
as Granite. This excludes M state. Granite has 24 layers, width 1024,
32 experts of width 512 and top-8 routing. The original attention is used
only in the control and teacher. New Loom attention has strict causal
horizontal reads plus local O. The teacher uses inclusive causal attention.
Teacher and student share embedding, experts, primary router and RMS scales
during distillation. The 75,497,472 original attention parameters stay in
the training checkpoint for resume and are excluded from student counts.

| Class | Writer in layers 1–23 | Inference params incl. IA³ | Extra in 1024² units |
|---|---|---:|---:|
| Granite31Base10B | Original full continuation | 1,334,625,280 | 0 |
| LoomGranite31A10B | Parallel new SwiGLU, width 352 | 1,358,270,752 | 22.5501 |
| LoomGranite31B10B | New SwiGLU after MoE residual and RMS | 1,358,270,752 | 22.5501 |
| LoomGranite31D10B | Second router reweights main eight | 1,358,647,584 | 22.9095 |
| LoomGranite31E10B | Second router chooses two of 32 with overlap allowed | 1,358,647,584 | 22.9095 |

The larger R increases total parameters by 1.77–1.80% versus Granite including
adapters. A/B have 3×1024×352 parameters per content writer. D/E have
1024×32 plus 1024². D shares gate and up results and repeats down in stage 2.
E computes ten assignments, retaining the destination of overlapping choices.
Extra down projections in D and extra expert calls in E affect compute.
The last layer omits both writes. C is excluded.

## Other choices pending review

- Draft schedule uses 38,147 updates of 64×4096 targets, 10,000,007,168 per run.
  Stage 1 lasts 9,537 updates. Its objective is (1−α)CE + α KL + β feature.
  Online KL uses all 49,152 logits, T=1. α decays from 0.8 to 0.2, β from 1 to 0
  over the first 80% of the stage. Feature is the mean across 24 layers of
  squared error of attention output before residual scaling divided by mean
  squared teacher output. Reported learning loss is always raw token CE.
- Stage 2 disables teacher execution and distillation. Base expert matrices,
  primary router and embedding remain frozen. Learn per-layer per-expert
  scales 1+α after SwiGLU, zero initialized. D/E have independent M scales.
  Base RMS gains open at 0.15×, IA³ at 1× with 100-step ramp, both without WD.
  Main auxiliary balance loss uses 0.001 and the M3 global normalization
  (uniform = 8). No separate M balance penalty.
- Student peak LR 3e-4, full continuation peak LR 4.5e-5, AdamW 0.9/0.95,
  WD 0.1 with masks, clip 1, warmup 1%, cosine to 10%. Dropout disabled.
  New weights use std 0.006, dynamic read gate 0.05, static 0.99 (effective
  multiplier 1), key scale 0.1, key epsilon 1e-4, write 0.1, shift 0.5.
  V up starts at its group's first O up. The embedding write uses RMS.
- Data VM `xd-granite-dolmino-1220` in us-east5-c, raw mirror under
  `gs://newproject-1-data-xm4d5/datasets/dolma3_dolmino_mix-100B-1125/`.
  The training pack is `gs://newproject-1-data-xm4d5/datasets/granite31-dolmino1125-i1-seed1125-v1/`.
  Use only ingredient1, seeded shard order, exact stripped-text deduplication,
  document-level validation holdout, non-repeated target positions. No near-duplicate guarantee.
  VM jobs mirror, pack1 and finish publish evidence in
  `gs://newproject-1-data-xm4d5/diagnostics/loom-granite-1220/data-3536520007792619089/`.
  Check pack-ok.json and complete.json separately. The tpu-ag tmux session
  `granite-1220-release` releases that specific VM after verification.
- Same-token CE cannot establish 2× equivalent compute. Before interpreting
  results, calibrate a matched loss-versus-compute curve with sufficient range
  and account for teacher forward, rematerialization and arm-specific MoE work.

## MoE microbenchmark

Commit `1e342ebc71a98f0fb86ef2538f79d152034f5a45` on spot
`xd-v5p-8-granite-moe1220-ue` in us-east5-a, one v5p chip. Backup queues
`xd-v5p-8-granite-moe1220` (us-central1-a) and
`xd-v5p-8-granite-moe1220-ew` (europe-west4-b) did not run.
Run `PYTHONPATH=MaxText python scripts/granite/bench_moe.py`. The raw log is
`/data0/xd/bam_diagnostics/loom-granite/bench.log` and
`gs://newproject-1-data-xm4d5/diagnostics/loom-granite-1220/1e342ebc/bench.log`.

All arms use the same synthetic inputs, FP32 router, BF16 expert weights and
32,768 local tokens. Each cell is the median of 60 synchronized calls in ms,
four alternating rounds after three warmups each. Frozen computes forward
and input VJP, full also computes weight VJPs. No optimizer, adapters, expert
parallelism, inter-chip communication, or whole-model rematerialization.

| Local path | Forward | Frozen | Full |
|---|---:|---:|---:|
| M3 Granite local ragged_dot | 13.633 | 38.120 | 42.431 |
| Initial fused Megablox | 12.390 | 29.481 | 32.188 |
| Fused Megablox + M3 inverse VJP | 10.965 | 22.143 | 24.898 |
| Fused ragged_dot + M3 inverse VJP | 10.684 | 21.737 | 24.310 |
| Megablox tile 256 + M3 inverse VJP | 11.749 | 23.834 | 27.224 |

Keep Megablox tile 512 with the inverse VJP for now. Compiled frozen temporary
storage is 1,618,663,008 bytes vs 2,153,207,712 for fused ragged_dot.
The frozen input VJP differs from the original by 0.278% relative L2 in BF16
due to summation order. The tiny FP32 test agrees within 2.3e-7 relative L2.
Only the pinned [M3 Granite local routine](https://github.com/AI-Hypercomputer/maxtext/blob/ba1f5ecc715c9ee922909cd51be42cb6d24a9d5d/src/maxtext/m3/models/granitemoe/modeling_granitemoe.py#L650)
was the upstream timing reference. [Core permutation VJPs](https://github.com/AI-Hypercomputer/maxtext/blob/ba1f5ecc715c9ee922909cd51be42cb6d24a9d5d/src/maxtext/m3/core/moe.py#L347)
and [loss helpers](https://github.com/AI-Hypercomputer/maxtext/blob/ba1f5ecc715c9ee922909cd51be42cb6d24a9d5d/src/maxtext/trainers/post_train/distillation/distillation_utils.py#L468)
were extracted for the Linen stack. Tokamax and GMM v2 remain unmeasured.

## Validation

Local compile-only checks passed on the v5p-16 topology for all five draft
classes. Recompile from a sealed commit before training. FP32 HF parity on 16
tokens gave max logit error 4.15e-5 and 16/16 matching top-1 predictions.
Full-width GQA at length 128 with the approved M, R and RoPE matched the
native path in a CPU Pallas interpreter test (max absolute gradient error
2.98e-8, Splash disabled). The existing LoomPythia2p8B overwrite test fails
on the same 2 of 8,192 embedding gradient elements on both the unmodified
parent and this worktree (max 3.986e-7). No tolerance changes were made.
