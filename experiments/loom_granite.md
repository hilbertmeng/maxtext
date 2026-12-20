# Granite 3.1 Base adaptation with Loom attention

**Read-only diagnostics. No training RUN or assigned training TPU.** Wait for explicit
confirmation before launching. The implementation lives in
`/home/xd/.codex/worktrees/loom-granite/maxtext` on `codex/loom-granite`,
branched from `219bb322`. Current implementation `674e9364`. See the five classes at the end of `MaxText/exp.py`.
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
| LoomGranite31A10B | Parallel new SwiGLU, width 1024 | 1,405,751,584 | 67.8313 |
| LoomGranite31B10B | Serial SwiGLU after MoE, reusing post-attention RMS gain, width 1024 | 1,405,751,584 | 67.8313 |
| LoomGranite31D10B | Second router reweights main eight | 1,358,647,584 | 22.9095 |
| LoomGranite31E10B | Second router chooses two of 32 with overlap allowed | 1,358,647,584 | 22.9095 |

Including adapters, A/B are 5.33% larger than Granite and D/E are 1.80% larger.
The approved change from 352 to 1024 adds 47,480,832 parameters (45.28125
units of 1024²) across the 23 A/B writers. A/B have 3×1024² parameters per content writer. D/E have
1024×32 plus 1024². D shares gate and up results and repeats down in stage 2.
E computes ten assignments, retaining the destination of overlapping choices.
Extra down projections in D and extra expert calls in E affect compute.
The last layer omits both writes. C is excluded.

## Recipe and stage switching

- The schedule uses 38,147 updates of 64×4096 targets, 10,000,007,168 per run.
  Stage 1 lasts until recovery and the KL fade complete. Its objective is (1−α)CE + α KL + β feature.
  Online KL uses all 49,152 logits, T=1. α decays from 0.8 to 0.2, β from 1 to 0
  over the first 80% of recovery progress. Feature is the mean across 24 layers of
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
  The pack passed the 151-shard size and CRC check. Manifest SHA256
  `d4067f80eade1625a489d3872c4a6402e69a198870ee8e0ee491692f7e3c355b`.
  The complete raw mirror has a separate complete.json marker. The tpu-ag tmux session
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

Local compile-only checks passed on the v5p-16 topology for all five initial
classes with the earlier A/B width of 352. Recompile from a sealed commit before training. FP32 HF parity on 16
tokens gave max logit error 4.15e-5 and 16/16 matching top-1 predictions.
Full-width GQA at length 128 with the approved M, R and RoPE matched the
native path in a CPU Pallas interpreter test (max absolute gradient error
2.98e-8, Splash disabled). The existing LoomPythia2p8B overwrite test fails
on the same 2 of 8,192 embedding gradient elements on both the unmodified
parent and this worktree (max 3.986e-7). No tolerance changes were made.

## Recovery trigger

The schedule is shared across the two stages, with a 381-step linear warmup
then cosine decay from 3e-4 to 3e-5. Full continuation has the same shape
and a 4.5e-5 peak. The prior fixed cut at 9,537 steps was removed.

Each arm tracks the student minus frozen teacher CE on exactly the same
training targets in non-overlapping, token-weighted 100-step windows (26.21M
targets). Require three consecutive windows at or below +0.02 nats/target,
a 2.02% perplexity difference. No validation check is involved in switching.
The first, periodic and final evaluations remain independent of the trigger.
The moving full continuation baseline is used for comparisons only.

Use the best completed log-gap progress from the initial gap to the threshold,
clipped to [0,1]. This determines cosine annealing of KL 0.8→0.2 and feature
1→0. After confirmation, the last 0.2 KL weight fades linearly over 100 steps.
Then the teacher shuts off and IA³ (1×) and RMS gains (0.15×) start fresh Adam
moments with their own 100-step linear ramp times the current global LR.
Both groups have zero decay. The recovery state and optimizer counts live
in the same checkpoint. If the threshold is never reached, stage 1 can last
the full budget. Review a plateau rather than silently imposing a time cap.
There is no estimate of the actual recovery time without a training run.

## Read-only initialization probes, 2026-12-20

Checkpoint before any updates, Granite Base revision
`408b6e90baab8cf24f4aa9f8e19703ffa0a53b29` under
`gs://newproject-1-data-xm4d5/models/ibm-granite/granite-3.1-1b-a400m-base/`.
Both shards passed SHA-256 checks. Validation file `validation/pile.tfrecord.b0`
has SHA-256 `d56a291ed971e613cfde4221737f19f853e19dbcba9ae8aab845b78285e2d239`.
NumPy permutation seed 1125 selects 32 of 1024 sequences, 4096 targets each.
Input SHA-256 `3b3d5ec9ddcd25769c5a5afe29dea77ba64d81aea3856113b72a5fad83d2781a`.
No optimizer or gradient step. A separate synthetic Optax test checked
nonzero adapter values under zero gradients and a 100-step ramp.

One spot v6e-1, `xd-v6e-1-granite-scale-1220-europe-west4-a`, JAX 0.8.1,
BF16, full-width fused Pallas and Splash, only_eval, one row at a time.
Backup queues in us-central1-a and us-east5-a were cancelled after the first
forward. The worker bootstrap used 3843fd42. Probe source was updated to
77351b717b5e02b085a3b62eb428a62b7474335e before execution. The worker gsutil
lacked compiled CRC support for composite objects, so use the Google Cloud
Storage Python client with CRC32C to stage inputs.

Run each arm with `PYTHONPATH=MaxText:MaxText/tests python scripts/granite/probe_scale.py --data INPUT --base BASE --arm ARM --out ARM.json --verify`.
Rebuild layer CSVs and the figure with `python scripts/granite/report_scale.py DIRECTORY`.
Local artifacts are in `/data0/xd/bam_diagnostics/loom-granite/scale/paired`.
GCS output prefixes under `gs://newproject-1-data-xm4d5/diagnostics/loom-granite-1220/`
are `scale-77351b71`, `direct-39d3e98e`, and `bgain-a3270e5f`. Each series
retains per-sequence data. The first coefficient took 25–26 s per arm including
a reference check after initialization, subsequent coefficients 4.8–5.6 s each.

Only student attention-to-x scaling changes. Both MoE residuals and teacher
attention retain 0.22. Teacher CE was 1.5018. Pooled RMS is computed by
averaging squared per-sequence RMS values before taking the square root.
M writes are reconstructed from the fused gate, address and content factors.
The last layer has no writes. Exclude it from the two medians below.
CE and teacher-route overlap are averages over all positions.

| Class | CE at 0.11 | CE at 0.22 | CE at 0.44 | CE at 1.0 | Median M attention at 0.22 | Median M FFN at 0.22 |
|---|---:|---:|---:|---:|---:|---:|
| LoomGranite31A10B | 12.3193 | 12.2248 | 12.2069 | 12.4209 | 0.6110 | 0.05119 |
| LoomGranite31B10B (prior unit RMS) | 12.3204 | 12.2242 | 12.2022 | 12.3531 | 0.6123 | 0.00145 |
| LoomGranite31B10B (gain probe) | — | 12.2344 | — | — | 0.6114 | 0.05066 |
| LoomGranite31D10B | 12.3173 | 12.2256 | 12.2147 | 12.3570 | 0.6139 | 0.06494 |
| LoomGranite31E10B | 12.3176 | 12.2292 | 12.2116 | 12.3061 | 0.6141 | 0.12363 |

Small differences at initialization cannot establish an adaptation ranking.
The CE effect of 0.44 versus 0.22 was −0.011 to −0.022, below each arm's
paired standard error of 0.027 to 0.037. The BF16 reference check on the
first row yielded absolute student CE differences of up to 0.0283 between
the instrumented and normal scan. All passed the 0.5% relative check.

In A at 0.22, after dropping positions 1–16, the teacher's first two attention
outputs had cosine −0.523 and −0.683 with the incoming residual. The student's
were −0.010 and −0.005. Layer 2 block output RMS was 0.081 vs 0.401. Layer 6
teacher output RMS was 1.451 globally but 0.149 in the tail. Prefix outliers
matter. Student layer 24 tail RMS was 0.785 before MoE and 9.942 afterwards.
Keeping the same residual multiplier also preserves consistency with the
unscaled feature-matching target when the student eventually matches it.


### Follow-ups and decisions

- Keep **0.22**. Cross-check `39d3e98e` with arm A and
  `--direct-seeds 9876 9877 9878 --scales .22 .44 .11 1` in place of
  `--verify`. This calls the ordinary decoder, rescaling only the new W_o
  outside the model. The 0.11 and 0.44 adjustments are powers of two.
  At 1.0 weight rounding can differ from a residual multiplier change.
  The three paired mean CE changes for 0.44 versus 0.22 were −0.0196,
  +0.1461 and −0.1009. The sign is sensitive to initialization. The tests
  measure initial behavior, without any claim about eventual loss.
- For A, seed 9876, final block RMS was 9.926, but the median token RMS
  was 0.927 (teacher 0.899). Only 1,391 of 131,072 tokens exceeded 10
  and they contributed 98.46% of squared output magnitude. All selected
  zero-based expert 21, versus 15.86% of all tokens. In the fixed-routing
  subtraction probe `df797187` (`--direct-seeds 9876 --scales .22`), the
  same graph measured 9.925 before and 1.217 after subtracting expert 21's
  weighted output. It does not reroute, renormalize or suppress any expert
  in the model. BF16 graph changes slightly perturb individual outliers.
  Track the tail when reviewing recovery. No evidence yet for removing an expert.
- For B, `a3270e5f --arm B --b-gain --scales .22 --verify` folded the
  pretrained RMS gain into input weight rows for a read-only check. The
  median of layerwise FFN M-write RMS rose from 0.00145 to 0.05066, close
  to 0.05119 in A. The production B implementation applies the shared ln2
  directly to the post-MoE residual, leaving A parallel. These are equivalent
  in real arithmetic but can round differently in BF16. The short CPU
  comparison of the updated B model and probe passed. No loss improvement
  is inferred from changing the initial amplitude.
- Local files under `/data0/xd/bam_diagnostics/loom-granite/scale` include
  `direct/direct.npz`, `sub/sub.npz`, `bgain/bg.json`, and `paired/layers.csv`.
  The separate GCS prefix `sub-df797187` holds the subtraction results.
  The A/B/D/E local compile-only checks for the CE-triggered models use
  the v5p-16 topology. A small CPU Orbax round trip preserved a partially
  completed window and the optimizer state. The diagnostic TPU and both
  backup queues were verified absent. There is no active training job.
