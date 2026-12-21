# Granite 3.1 Base adaptation with Loom attention

**Five RUNs launched on 2026-12-20.** See the launch and recovery notes below. The implementation lives in
`/home/xd/.codex/worktrees/loom-granite/maxtext` on `codex/loom-granite`,
branched from `219bb322`. Initial implementation `674e9364`. See the five classes at the end of `MaxText/exp.py`.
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
  The final mirror check counted 142,252 files and 339,878,765,610 bytes.
  See `/data0/xd/bam_diagnostics/loom-granite/data-final/complete.json`.
  The guarded release removed the data VM at 17:12:36 UTC on 2026-12-20.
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
  backup queues were verified absent. These probes preceded the authorized training launch.

## Five-way launch, 2026-12-20

Authorized for 38,147 steps each. Base, A, B and E runtime `0352fa2abe09e1338547ae19fade72f423c651c0`
on `codex/loom-granite` in `/home/xd/.codex/worktrees/loom-granite/maxtext`.
Audit against main e9e75e48 found only the experiment ledger, documentation
and an AGENTS change since 219bb322. No missing operational fixes. All five
use the pinned JAX 0.8.1 environment, TB rotation every 500 steps and the
existing rotating writer. Health metrics are enabled throughout.
Use UE5a first with a UC1a backup after 300 seconds per recent GQA leases
and station policy. The explicitly registered ingredient1 path is common
to both zones. Each v5p-16 uses eight chips times eight 4096-token rows
with no accumulation. This halves the previous Medium batch to allow
for dropless top-8 (up to ten slots in E) and teacher memory. No batch sweep.
The tied embedding has 50,331,648 parameters. Excluding it, the control
uses 1,284,293,632 parameters, A/B 1,355,419,936 and D/E 1,308,315,936.
The frozen Granite teacher is the paired recovery target on the same labels.
The full continuation control is the moving equal-token comparison.

| EXP and RUN | TPU | Predicted stage 1 steps/s | First 3 passing windows by step | Final validation CE gap vs continuation |
|---|---|---:|---:|---:|
| Granite31Base10B | xd-v5p-16-granite-base-1220-maxtext | 0.95 | 0 | 0 |
| LoomGranite31A10B | xd-v5p-16-granite-a-1220-maxtext | 0.70 | 6000 | 0.00 |
| LoomGranite31B10B | xd-v5p-16-granite-b-1220-maxtext | 0.68 | 7000 | +0.01 |
| LoomGranite31D10B | xd-v5p-16-granite-d-1220-maxtext | 0.72 | 3500 | −0.02 |
| LoomGranite31E10B | xd-v5p-16-granite-e-1220-maxtext | 0.62 | 4500 | −0.01 |

D starts with the same eight experts and aligned mixture. E has a narrower
memory selection and two more assignments. A and B learn their content
writers from scratch. Recovery time is the third passing window, followed
by the 100-step KL fade. Report as a group every 500 steps in stage 1.
Measure the fraction of pre-final-norm token RMS above 10, its energy share,
expert 21 routing and RMS of the residual with its weighted output subtracted
at fixed top-8. Compare with the control and the initial anomaly. Use
the same definitions through stage 2.

### Larger frozen anchor

The larger reference is IBM Granite 3.1 3B-A800M Base revision
`d4dd87aa3a6c201bc374851d7d7ff4cf39a0b82a` under
`gs://newproject-1-data-xm4d5/models/ibm-granite/granite-3.1-3b-a800m-base/`.
Both HF weight shards were verified by SHA-256 and GCS CRC32C. Tokenizer JSON
matches 1B byte for byte. The 3B model has 32 layers, width 1536, 24 query
heads, eight KV heads, 40 experts, top-8 and RoPE theta 1e7.
Read-only MaxText evaluator `scripts/granite/eval_reference.py` at 0378a114
checks both models against the 16-token HF golden. Max absolute logit
error was 4.15e-5 and 3.81e-5 respectively, with every top-1 matching.

Prior prediction for the mean 1B CE minus 3B CE was +0.09 nats per token.
With torch 2.8.0, Transformers 4.55.4, SDPA and float32, eval-only HF on
the identical permutation of 32 × 4096 validation targets gave 1.501639
and 1.392568 nats. The paired difference is 0.109071 (3B wins all 32,
sequence bootstrap 95% interval 0.09616–0.12204, 20,000 draws, seed 1125).
The 1B BF16 teacher probe on those rows measured 1.50180. Keep the full
1024-row evaluation distinct from this subset. Artifacts including
`granite31-paired32.csv`, row inputs, runner and per-model results live in
`/data0/xd/bam_diagnostics/loom-granite/ref/`.

On the full 1,024-row holdout, FP32 HF CE is 1.510206 vs 1.400891.
The paired difference is 0.109315 and 3B wins all 1,024 rows. The
95% paired sequence bootstrap interval is 0.107116–0.111569 using
20,480 draws and seed 1125. The six-thread rerun of the original 32
examples reproduced their 28-thread means to within 0.000002 and individual
losses to within 0.000045. See `cpu-run.sh`, `holdout.py`,
`combine_holdout.py`, and `granite31-paired1024.{json,csv}` in the same
directory. In TPU BF16, frozen 1B measures 1.510801 and continued 1B
measures 1.395655 after 10,000 updates. In-domain adaptation alone thus
closes the entire frozen comparison gap to within about 0.005.
Use the continuation as a direct control even after reaching frozen 3B.

For the two Granite models, the leading token projection + causal attention
FLOPs at length T are 2 times the active matrix entries including the tied
vocabulary projection, plus 2 (T+1) L D. For T=4096 the ratio is 2.0483.
This is a single-context forward proxy, without kernels, optimizer, distillation
or the long-context training schedule. A matched held-out CE is an ability
anchor for this distribution. Do not extrapolate to a universal compute gain.


### First step and diagnostic collection

All five RUNs acquired UE5a v5p-16. A is the clock for group
`loom-granite31-1220`, cadence 500 in stage 1. Training health snapshots live
on tpu-ag in `~/xd/projects/logs/granite-1220/`. Local copies and plots are
under `/data0/xd/bam_diagnostics/loom-granite/train/`.
The observed 10–14 step throughputs are Base 0.640, A 0.428, B 0.426,
D 0.394, E 0.365 steps/s. All are below the predictions. The control
also missed the prediction, so isolate shared runtime overhead before
attributing performance to any one MoE design. Generic dense model TFLOPs
from the launcher do not account for the online teacher.

D stalled before the first Orbax submission on both hosts with 0352fa2
twice and d29bf98 once. Both Python threads were awaiting the checkpoint
status all-gather, downstream of asynchronous accelerator dispatch. A
separate three-round distributed matmul and all-gather completed on that
same TPU. Runtime `45c38644e7cc2e54be0cd977aee6492f9a9aa223` on
`codex/loom-granite-d`, worktree `/home/xd/.codex/worktrees/loom-granite-d/maxtext`,
succeeded on the same hosts. The only change relative to 0352fa2 selects
XLA ragged_dot for D, keeping shared down projection in stage 1. The
backend is a timing and rounding confound. All five loaded their pinned
base checkpoint and exact AOT with 262,144 valid targets per update.

### Paired CE and generalization check

First 500-update report artifacts are in
`/data0/xd/bam_diagnostics/loom-granite/train/granite-500-1220-152933/`.
Compute teacher CE from student CE minus the recorded full 100-step gap.
This is a paired statistic because every batch has 262,144 valid targets.
A/B/E inferred teacher means agreed within 1.5e-6 on common complete windows.
Frozen 1B minus continuing 1B CE by window was +0.06719, +0.10411, +0.10417,
+0.09560, +0.08750. The apparent early gain leveled off and narrowed.

For an independent check, snapshot the committed control checkpoint 600
(state step 601) under `gs://newproject-1-data-xm4d5/diagnostics/loom-granite-1220/reference-cpt600/600/`.
The CPU helper `ref/eval600.py` loaded the OCDBT parameter arrays with
TensorStore on the data VM and reconstructed the tied HF weights, checking
all keys. Same 32 rows and FP32 settings. CE 1.426199, a reduction of
0.075440 versus frozen 1B, but only 19/32 improved. Paired bootstrap 95%
interval [−0.00617, +0.15222]. The difference versus frozen 3B was +0.03363.
The 17 rows with at least 6 EOS targets improved by 0.17365 on average,
whereas the other 15 deteriorated by 0.03587. This split is exploratory.
The distribution-specific improvement does not establish compute equivalence.
See `ref/granite31-paired32-cpt600.csv` and `ref/coverage32-cpt600.png`.

### Main router supervision, B and E

Add two independent 10B runs on user instruction. Same inputs, seeds, masks,
LR and recovery criterion as their respective parents. Use full main router
KL at T=1 before top-8 selection with a stop-gradient teacher. The main
router weights remain frozen and the gradient reaches the student through
the input to that projection. No explicit target is applied to router_m.
Average KL across all tokens and layers, with initial coefficient 1.0 and
the same decay as the feature loss. No new parameters. The initial four
128-token CPU probes gave 0.55738 and 0.55674. On the first row the new loss
matched independent SciPy evaluation of saved logits (0.550988 and 0.551554).

| EXP and RUN | TPU | Direct parent | Predicted recovery by step |
|---|---|---|---:|
| LoomGranite31BRouterKL10B | xd-v5p-16-granite-br-1220-maxtext | LoomGranite31B10B | 5500 |
| LoomGranite31ERouterKL10B | xd-v5p-16-granite-er-1220-maxtext | LoomGranite31E10B | 3500 |

Runtime `a105cffe547816bd04f75b18f37693b8fe910a89` on `codex/loom-granite`.
Compared with main 4f352fd8, no post-219bb322 operational fixes were missing.
The additional eval-only A800M loader keeps the original A400M default. Use
UE5a and UC1a, target throughput within 3% of the direct parent. The paired
CE recovery curve, then CE after distillation, decide success. A rise in
top-8 overlap alone cannot demonstrate better adaptation.

Group `loom-granite31-router-1220` has a separate 500-step phase clock.
Both new runs loaded their exact compiled steps, verified the pinned Base
and started on UE5a. Step-zero CE and initial fixed-set CE reproduced
the parents. Router KL was 0.53723 / 0.53659, weight 1.0. B+KL measured
0.4234 steps/s and E+KL 0.3628 on steps 10–14, within 1% of the parents.

## D pause and diagnosis

User paused LoomGranite31D10B at committed checkpoint 1055, global cursor
2×512 + 32 = 1056 updates, 2026-12-20. UE5a only, one service preemption.
The two READY leases in UTC were 15:04:22–15:30:00 and 15:44:44–16:30:06.
After the pause helper verified worker exit, the release guard could not
find the already paused RUN in active status. Independently verified the
saved cursor and exclusive ownership and released the TPU and queue with
delete_tpu_xd.sh. Release verified at 16:33:45 UTC. The other six continue.

Provisional gaps from the last mature D window at 1,000 were +1.898 vs
continuing Base and +1.464 vs A. At 600 those were +0.765 and +0.063.
Snapshots 600 and 800 are in `gs://newproject-1-data-xm4d5/diagnostics/loom-granite-1220/d-instability/`.
E snapshots 1200 and 1400 are in the adjacent `e-instability/` prefix.
Read-only CPU replay artifacts under `/data0/xd/bam_diagnostics/loom-granite/train/`
include `d-instability/{replay,capture,who,trigger,exact,chain}.py`, captured
residuals, `counterfactuals.csv`, `exact.log`, and E's equivalent captures.
Use the original Granite weights plus only the 98,749,728 new parameters,
zero IA³ and frozen gains. D is still in stage 1 and the representations
are BF16, with CPU-native attention and top-8 replay. Expert IDs and
channels use zero-based indices. Block numbers start at one.

In D, expert 21 output RMS increased from 4.68 at step 640 to 7.84 at 660
before a recorded raw gradient norm of 24.71 at 670 (clipped to 1). The large
early-layer gradients were concentrated at embedding write and the first
few Loom W_r1 projections. At 700 mean top-8 overlap dropped to 43.7%,
and by 730 last-layer expert 21 was selected for 99.69% of tokens. Its
contribution then cancelled a massive upstream residual, making the
tail rate of the final output alone a misleading recovery indicator.

In three 128-token input prefixes, swapping only the first three W_o from
800 into 600 recreated layer-6 RMS > 10 on 69.5% of positions. In the reverse
direction, swapping back the first five W_o reduced the affected fraction
from 99.2% to 4.4%. Neither replacing the last layer nor replacing just
the FFN-M writer modules in layers 1–23 restored normal behavior. In
three 512-token prefixes, the 800 snapshot affected 99.8% of positions.

The six 256-token captures use the first six rows of the same diagnostic
cohort. Use the normalized mean of the other five teachers' first-position
pre-MoE residual directions in layer 6. Exclude the first token of the test
row. Recompute all expert routes and outputs locally in FP32 with this
component removed, or inject its change from the later checkpoint into the
earlier state. The fraction above 10 fell from 99.93% to zero for D and
26.54% to zero for E. Transplant into the early state induced 99.93% and
26.60% respectively. A fixed random-direction control left the anomaly
intact. D's expert 4 took 99.76% of the gate mass. Subtracting the fixed
contributions of channels 46, 355, 306, 115 reduced its average token RMS
from 88.38 to 6.98. Removing just the gate-46 input direction left 98.24%
of the mass on expert 4 but lowered RMS to 1.45. Routing and activation
both matter. These probes identify the immediate forward amplification
mechanism, without proving why optimization first drifts into that state.

In a separate end-to-end test on four other 128-token prefixes, remove only
the positive projection onto that direction before expert selection and
activation at layer 6, preserving the first token and reapplying normalization.
D800 mean CE worsened from 4.667 to 8.610 even as tail incidence at layer 6
dropped from 99.2% to zero. E1400 went from 3.346 to 3.833 and from 22.3%
to 0.2%. Removing it across layers 4–6 gave 5.119 and 3.216 respectively.
These are short-prefix diagnostic losses. The already adapted downstream
layers can depend on cancellation. A late hard clamp at layer 6 has no
support as a recovery strategy. See `intervention.py` in `d-instability/`
and the two `intervention.json` files.

## E with router KL

Top-8 overlap dropped from 89.0% at update 2660 to 39.7% at 2690. The last
block selected expert 21 on 99.6% of tokens by 2740. Router KL still had
weight 0.0963 at onset. A single pair of runs shows a later failure here
than in E, with no independent estimate of the variance of failure times.
Snapshots 2600 and 2800 are under
`gs://newproject-1-data-xm4d5/diagnostics/loom-granite-1220/er-instability/`.
Use `extract.py STEP`, `capture.py 256 STEP`, then `exact.py 2600 2800` in
`/data0/xd/bam_diagnostics/loom-granite/train/er-instability/` with the
experiment worktree's MaxText and MaxText/tests on PYTHONPATH and ART
pointing to the local loom-granite directory.

On the same 1,530 non-initial positions as D and E, the fraction over
RMS 10 at layer 6 rose from 9/1530 to 1529/1530. Removing the teacher
first-position component reduced the latter to zero. Injecting its change
into step 2600 recreated 1529/1530. Removing a random direction retained
1529/1530. Injecting only the expert 4 router-direction change produced
99.998% gate weight yet only 9/1530 above RMS 10. Removing the gate-46
direction from the late state left 91.54% gate weight and zero above 10.
This separates expert selection from the channel-specific amplification.

### Token identity before the transition

In those six prefixes E+KL2600 had 9 non-initial layer-6 outliers,
including all 7 occurrences of token 1510. E1200 had 2 outliers, tokens
6916 and 16239. A4200 had 2, tokens 2800 and 594. B3400 and B4200 had
zero. Tokenization uses Granite Base's original byte-level BPE.

With `er-instability/paired.py 16 STEP`, keep the first 15 tokens of
each of rows 6–31 and set position 16 to one of seven fixed token IDs.
Use the script from each corresponding directory containing capture.py.
For each entry below, the same token gave layer-6 residual RMS > 10 on
all 26 rows. Every other tested combination gave 0/26. IDs 322 and 688
served as controls. The strings include leading spaces.

| Snapshot | Triggering IDs | Token text |
|---|---|---|
| E1200 | 6916, 16239 | ` why`, ` Why` |
| E+KL2600 | 1510, 594 | ` which`, ` j` |
| A4200 | 2800, 594 | ` don`, ` j` |
| B4200 and teacher | none among the seven | |

This establishes token dependence before widespread failure. Trigger
IDs were selected from a discovery cohort. Their frequency in this
test cannot estimate population incidence or predict collapse time.

### A also fails before the switch

A reached a training CE gap of 0.01823 at 6300 but the next window
was 0.02204. The teacher was still active. At update 6440 rare final
residual outliers carried 68.4% of the energy. Overlap was still 89%.
By 6480 overlap was 47.9%, then 34.0% at 6500. Expert 21 selection
reached 99.8% by 6540. This failure does not require expert sharing
between writes to x and M, or a second router.

The two diagnostic positions above threshold in A4200 persisted at
A6400. At A6600 the count reached 1526/1530. Repeating the same layer-6
intervention brought the count to zero, and transplanting into A6400
gave 1526/1530. Removing the gate-46 direction retained 98.14% weight
on expert 4 while suppressing the amplification. See
`gs://newproject-1-data-xm4d5/diagnostics/loom-granite-1220/a-instability/`
and local `train/a-health/exact.log`. All four failing snapshots had
layer-5 expert 1 as the largest contributor to the layer-6 first-token
direction, though ablating it alone in D800 still left 98.6% of ordinary
tokens above 10 RMS in a frozen-attention replay.

## Transition monitoring

B switched after 5300 updates, B with router KL after 5000. At checkpoint
5400 in B, scanned alpha_x RMS was 0.00149. Both sets of RMS gains changed
and all primary routers were identical to the pretrained weights.
See `train/er-instability/check_adapter.py`, `adapter-B5400.log`.
After a switch the logged window gap stays frozen at its last qualifying
value. The dashed continuation in the charts uses `train/paired_recovery.py`.
Recover the teacher mean from a still-distilling run on identical targets,
discard incomplete windows and reject cross-run disagreement > 1e-5.
Do not extrapolate this measurement beyond the last shared data window.

## B failure during stage 2

In B, step 13309 (13,310 completed updates) sampled 58.2% of residual
power in the tail, with 12.9% selecting expert 21. Its weighted update
RMS rose from 1.72 there to 5.60 on 13319, 23.16 on 13349, 85.81 on
13379. The top-8 selection rate reached 95.3% by 13379. No teacher or
distillation was active. B switched at 5300, over 8,000 updates earlier.
No preemption occurred in this interval. The 13200/13400 checkpoints are
in `gs://newproject-1-data-xm4d5/diagnostics/loom-granite-1220/b-instability/`.

Use `train/b-instability/{extract,capture,exact,swap,parts}.py` under
the local diagnostics root. Preserve the learned IA³ and gains. The
student-only BF16 replay uses the same six 256-token prefixes. The teacher
directions come from the frozen B4200 probe on those rows. As in D, use
the other five rows for the direction, exclude the first position of each
test row, and count post-block-6 RMS > 10 among 1,530 remaining positions.
The fraction rose from 0 to 1505/1530. FP32 local re-evaluation of late
layer 6 with the first-token component removed dropped to 0. Transplanting
its change into the early pre-MoE state gave 1505/1530. For both of these
local interventions keep layer-6 IA³ and gains at their late values.

In `swap.py 256 13400` and `parts.py 256 13400` recompute all six blocks
after swapping only the indicated parameter groups. Counts of outliers
from swap.log and parts.log follow.

| Parameters | Early into late | Late into early |
|---|---:|---:|
| No substitution | 1505 | 0 |
| IA³ and gains | 1505 | 0 |
| FFN-M projections and writer | 1404 | 9 |
| Embedding writer | 1504 | 0 |
| Full Loom attention | 25 | 1355 |
| Attention except W_o | 1314 | 0 |
| W_o | 594 | 39 |
| W_o and W_r1 | 365 | 155 |
| W_o, W_r1, read_o | 70 | 1154 |
| W_o, W_r1, read_v | 241 | 300 |
| W_o, W_r1, read_q/read_k, W_q/W_k, c_qk | 243 | 257 |
| W_o, W_r1, read_o/read_v, c_vo | 42 | 1290 |

Resetting IA³ and gains of all six late blocks to pretrained values
still gave 1505/1530. The two-way effect implicates the local O read
and output projection. The swaps span 200 steps, including adaptation
after failure, so they cannot identify the first destabilizing gradient.

## Interim review at 16,000 B + KL updates (2026-12-21 UTC)

**Decision.** Reject the current recipe for a 2× compute-efficiency claim.
Five of six students experienced widespread routing collapse. The only
healthy student still pays a substantial quality and throughput penalty
against full continuation. This experiment does not test scratch training.
Its comparison to continued training also bundles the architecture change,
freezing, objective and optimizer. It cannot identify a ceiling on Loom.

### Stability and quality are separate failures

| Student | Stage-2 start | Approximate failure onset | Observation |
|---|---:|---:|---|
| D | — | 660 | Paused at checkpoint 1055 |
| E | — | 1390 | Extra 32-way top-2 routing failed early |
| E + KL | — | 2680 | Later onset despite active router supervision |
| A | — | 6470 | Passed one window at 6300, missed the next |
| B | 5300 | 13310–13380 | Failed well into stage 2 |
| B + KL | 5000 | None by 16000 | Stable on the same batches as the failure in B |

The original ranking put D and E first. Both failed before the new 1024-wide
writers. Serial writing after the MoE produced the only two transitions.
B + KL crossed 300 steps sooner than B. At 13000 their final expert 21
selection rates both measured 15.7%, while their weighted contribution RMS
values differed by 51× (0.032 vs 1.63). Keep this diagnostic and the
pre-MoE projection in layer 6. Selection frequency alone missed the onset.
One seed per arm limits claims about failure probabilities. The paired
B + KL checkpoints at 13200 and 13400 are in `br-health/` beside
`b-instability/` in the diagnostics bucket. Both passed the cursor check.

The original 0.02 CE-gap trigger answered the narrow question of recovery
relative to the frozen teacher. B demonstrated that passing three windows
does not imply durability. B + KL trained with the teacher off from 5000.
All subsequent teacher gaps in the training plots use the same-token
reconstruction described above. The validation figures below use 1,024
fixed sequences × 4,096 targets, measured separately on TPU in BF16.

| Updates | B + KL CE | 1B continuation CE | Difference |
|---:|---:|---:|---:|
| 2000 | 1.62525 | 1.42260 | +0.20265 |
| 4000 | 1.55091 | 1.41789 | +0.13302 |
| 6000 | 1.52106 | 1.41003 | +0.11103 |
| 8000 | 1.49940 | 1.40285 | +0.09654 |
| 10000 | 1.48272 | 1.39565 | +0.08706 |
| 12000 | 1.47038 | 1.38986 | +0.08052 |
| 14000 | 1.45888 | 1.38299 | +0.07589 |
| 16000 | 1.44890 | 1.37506 | +0.07384 |

At 16k the best student has used 4.194B targets and still trails the
control at 0.524B. It trails frozen 3B by 0.0480. Full continuation crossed
the frozen 3B anchor by 10k and reached 1.36144 by 20k. Using measured
v5p-16 rates, B + KL takes approximately (5000/0.423 + 11000/0.570)
seconds vs 16000/0.638, or 1.24× as much active-device time. This
estimate excludes restarts, compilation and evaluation. A true FLOP
comparison also requires accounting for the online teacher and backward
passes. The same-architecture control is already ahead on the target
distribution with less work. A matched frozen 3B CE cannot demonstrate
an architectural gain.

Local review files are under
`/data0/xd/bam_diagnostics/loom-granite/train/review-1221-0117/`.
Run `python review.py` there to read validation.csv and the paired
reference, render granite-review-16000-1221.png and write forecast.json.
For B + KL fit CE to the log of cumulative normalized LR raised per step
to powers 0, ½ and 1, using the six evaluations from 6k to 16k. Conditional
on stability, these sensitivity scenarios give final CE 1.385, 1.405,
1.418. They are not prediction intervals. The step-only model trained
through 12k predicted 14k and 16k within 0.0004, but the LR tail lies
outside that test. None beats the existing 20k continuation result.

### Proposed tests, pending a separate decision

1. Replay B from the 13200 checkpoint including optimizer and cursor,
   unchanged through at least 13400. Confirm that the failure reproduces
   before interpreting a treatment. Rerun identical batches with an
   intervention only on the first six blocks' local O contribution to the
   first-position direction. Compare with a matched random direction.
   The aim is prevention before amplification. Reject a treatment that
   merely suppresses expert 21 or reduces outliers while damaging CE.
   Recheck on another failure window and seed before scaling.
2. Separate the adaptation bottleneck from the architecture. Continue
   pretrained MHA under the same trainable subset, schedule, batches and
   stage-2 IA³ rules. Compare with B + KL and full continuation. If the
   restricted MHA tracks full continuation while the healthy student
   trails both, prioritize the attention replacement and its recovery
   cost. If the restriction accounts for most of the gap, test a wider
   adaptation subspace before changing the writer again.
3. Retain the best stable B + KL trajectory and full continuation in new
   comparisons. Report same-step and same-active-device-time CE and an
   independent out-of-domain check before moving to a larger backbone.

## User pause of four students on 2026-12-21

All four below are paused and restartable. Only LoomGranite31BRouterKL10B
and Granite31Base10B continue. D remains paused at 1055. The router group
now tracks both survivors using the 2,000-step stage-2 evaluation cadence
from 22,000. No teacher runs beyond the paused windows. Do not extend
the paired training CE curves by carrying forward the logged gap.
All paused RUN checkpoints use
`gs://newproject-1-llm_projects_us-east5/log/<RUN>/checkpoints/<checkpoint>/`.
Verified commit markers, cursors, worker exits and deletion of nodes and
queues. Local TensorBoard sync succeeded. Per-RUN lease JSON, native
loss reports, release logs and cursors are in
`/data0/xd/bam_diagnostics/loom-granite/train/pause-1221-0411/`.
All used v5p-16, UE5a → UC1a → UE5a. Exact assignment and READY
intervals are in `tpu_region_preemption_history.md`.

| RUN | Checkpoint | Completed updates | Data cursor | Preemptions |
|---|---:|---:|---|---:|
| `LoomGranite31A10B` | 18650 | 18651 | 36 × 512 + 219 | 3 |
| `LoomGranite31B10B` | 22964 | 22965 | 44 × 512 + 437 | 3 |
| `LoomGranite31E10B` | 15834 | 15835 | 30 × 512 + 475 | 3 |
| `LoomGranite31ERouterKL10B` | 15160 | 15161 | 29 × 512 + 313 | 2 |

Final provisional native training CE gaps vs continuing Base are
+0.6273 for A at 18,600, +0.7227 for B at 22,900, +0.8685 for E at
15,800 and +0.9247 for E + KL at 15,100. B trailed A by 0.1821 at
18,600. E led D by 1.4069 at 1,000 because D had already failed.
E + KL trailed E by 0.0492 at 15,100. All four selected final expert
21 on about 99.8% of tokens. At 22,000 updates B + KL validation CE
was 1.42180 against 1.35440 for continuation. Its final expert 21
selection rate was 16.4% with weighted update RMS 0.0335.

## Stage 2 router audit

On the original student runs, stage 2 drops logit KL, feature alignment
and main router KL. It optimizes CE + 0.001 × global MoE load balance.
A balanced top-8 model has a weighted term of 0.008. Reported CE excludes
that term. Primary router matrices are stop-gradient and receive zero
optimizer updates. Load balance can still update the inputs to the router.
Router-M exists only for D and E. The full continuation trains its primary
routers.

B + KL at checkpoints 27800 and 29800 had zero absolute difference from
pretraining on every primary router entry. For a layer with RMSNorm
gain g and primary router W, measure relative Frobenius change in
diag(g) W after removing the row means across experts. This ignores
BF16 rounding and removes a common logit offset. Pooled over the first
23 layers, B + KL at 29800 changed 0.882%, full continuation at 36400
changed 17.806%. Layer 24 changed 0.239% and 16.754% respectively.
These snapshots differ in update count and trainable parameters.
The statistic does not measure top-8 changes on a fixed distribution,
or the CE contribution of training W. Local evidence is in
`train/er-instability/{check_ue.py,centered.py,adapter-BKL27800.log,centered-BKL29800.log,centered-CPT36400.log}`.

An exact fork at the first stage-2 update requires state.step 5000.
Regular checkpoint 5000 instead has state.step 5001. Checkpoint 4800
requires 199 additional stage-1 updates. Soft-deleted object inventories
in the UC1 bucket were recorded on tpu-ag at
`logs/granite-1220/router-replay-readonly/`. These inventories alone do
not validate a restored checkpoint. A controlled fork must preserve the
existing Adam states and schedule, initializing moments for the new
router group only. Compare at the same steps before interpreting a
change in held-out CE. No changes to either active run.

## B + KL router fork, 2026-12-21 UTC

User paused LoomGranite31BRouterKL10B at checkpoint 29995, 29,996 updates
(cursor 58 × 512 + 300), before the 30k evaluation. Last validation at
28k was 1.401327 vs frozen 3B 1.400891 and continued 1B 1.337779.
Its final native training gap was +0.05887 vs continuation at 29,900
and −0.66128 vs B at 22,900 after B failed. No collapse before pause.
Two preemptions, UE5a → UC1a → UE5a, then a retained v5p-16 for the fork.
The original parent has no trainable primary router. Keep it as the
direct control.

New RUN `LoomGranite31BRouterKLUnfreeze01x10B`, `codex/loom-granite`
in `/home/xd/.codex/worktrees/loom-granite/maxtext`,
runtime `4f67a6b60b81b88aaa8e1389fb751b25688708ad`. Verified no missing
post-219bb322 fixes in the training, checkpoint, config or AOT entrypoints.
Reused `xd-v5p-16-granite-br-1220-maxtext` on us-east5-a after both old
workers exited. Source checkpoint 4800 was restored from its UC1 soft
delete inventory (latest generation of each file) and copied with verified
sizes to `gs://newproject-1-data-xm4d5/diagnostics/loom-granite-1220/b-router-replay/4800/`.
The fork starts at state.step 4801, 9 × 512 + 193 batches. The saved
recovery count is 2/3 with one batch already accumulated in the next
window. The loader restores the original optimizer partition only at
checkpoint 4800. It adds zeroed router Adam moments and copies the global
clocks without sharing donated buffers. Later checkpoints already carry
the extended state. All original hyperparameters apply except the main
router gets delayed Adam at 0.1× LR, with 100-step ramp and no decay.
There is no stage-2 router KL. The 10,000-update review endpoint keeps
the 38,147-step LR schedule and forces a final checkpoint. Incremental
budget 5,199 updates. Same active parameter count, 786,432 newly trainable
parameters, no inference cache change. Prediction at 10k: 0.003–0.010
lower validation CE vs B + KL, speed loss <2%. Local artifacts under
`/data0/xd/bam_diagnostics/loom-granite/train/router-01x/`. Verified AOT loading, first-step
loss 1.583394 matched parent, ~0.423 steps/s through replay. The first
five printed losses agreed, then small numerical differences appeared.

## Granite31Base10B control completion

38,147 updates, 10,000,007,168 targets. Final forced checkpoint 38147 has
cursor 74 × 512 + 259 = 38147. Unlike an ordinary in-loop checkpoint the
terminal checkpoint uses the completed update count. Verified clean exit,
committed state, loss cache, local TB sync, completion marker and removal
of the TPU and queue. Three preemptions, UE5a → UC1a → UE5a. Validation
CE 1.321764 at completion, −0.18904 vs frozen 1B in BF16 and −0.07913
vs frozen 3B in FP32. At 28k the matched B + KL run trailed continuation by
0.06355. The gain relative to the frozen teacher continued beyond the initial
0.09 drop. Artifacts are in `train/router-01x/{validation_pair.csv,control-lease.json}`.

### Router fork review at 10,000 updates

**Keep the main router frozen by default.** The 0.1× experiment missed
the predicted 0.003–0.010 validation improvement. There was no measurable
throughput cost. The independent frozen run and replay agreed on the
stage-2 boundary at 5000. The paired training CE gap to the frozen teacher
in the third passing window was 0.0179514 vs 0.0179621. The 199 repeated
updates before the switch averaged −0.0000274 CE relative to the parent.
The replay therefore has small numerical differences.

| Completed updates | Frozen B + KL | Router 0.1× | Unfrozen minus frozen | Full continuation |
|---:|---:|---:|---:|---:|
| 6000 | 1.521057 | 1.521873 | +0.000816 | 1.410026 |
| 8000 | 1.499395 | 1.499839 | +0.000443 | 1.402852 |
| 10000 | 1.482719 | 1.483875 | +0.001156 | 1.395655 |

All validation rows use the same 4,194,304 targets. Over the 4,956 shared
stage-2 training steps the difference averaged +0.000592. Of 49 fully
observed windows of 100 updates, 47 favored freezing. The 44 missing
parent records are steps 8538–8581 around preemption. The final 500
updates averaged +0.000887. These are paired observations on a single
replay, not independent seeds. Stage-2 throughput was about 0.570 steps/s
in both arms. Last expert 21 mean selection rates were about 15.37%
and 16.06% for the fork and parent. Neither collapsed by 10k.
No conclusions about eventual stability past the 10k review follow.

The 5000 checkpoint had global count 5001, router Adam count 1 and
router update RMS 2.90e-7, matching the initial ramp. At completion
the counts were 10000 and 5000, respectively. Effective centered
router change over the first 23 layers was 13.85%, 20.11%, 22.88%
at checkpoints 6000, 8000, 10000. For the first two checkpoints
the saved state is one update past the corresponding validation.
The final forced checkpoint uses completed updates. Cursor 19 × 512
+ 272 = 10000. It retains the full optimizer and original schedule at
`gs://newproject-1-llm_projects_us-east5/log/LoomGranite31BRouterKLUnfreeze01x10B/checkpoints/10000/`.

On the 8000 checkpoint, replay 192 held-out prefixes of 256 tokens
from permutation seed 1125, rows 32–223, with all other parameters
fixed. For each layer, scoring both routers on the same current input
gave mean top-8 overlap 95.42%, identical sets on 65.19% of token-layer
pairs and identical top-1 on 88.45%. Replacing the learned routers with
pretrained weights increased CE by 0.00415 (paired prefix bootstrap 95%
interval 0.00220–0.00614). Interpolating halfway gave −0.00018 relative
to learned (−0.00151 to +0.00114). The network adapted to its learned
routers, yet training them did not improve validation against the frozen
parent. A post-training interpolation cannot stand in for a lower-LR run.

Training and paired CE CSVs plus plots are in
`/data0/xd/bam_diagnostics/loom-granite/train/granite-rkl-10000-1221-105858/`.
See `train/router-01x/` for `probe*.log`, `router*.log`, CPU replay
`swap_longer.py 8000`, `paired-8000.npz` and `swap_summary.py 8000`.
The 6000 and 8000 snapshots are in the diagnostics bucket under
`diagnostics/loom-granite-1220/b-router-tenth/`. The frozen B + KL
parent remains paused. The next comparison with higher discriminating
power is MHA with the student's trainable subset and schedule, retaining
both full continuation and B + KL as controls.

## Pretrained attention with IA³ from update zero (2026-12-21)

Question: how much of the deficit to full continuation remains if the model
keeps all original pretrained attention and starts directly in stage 2?
Run `Granite31MHAIA3Stage2At10k` on
`xd-v5p-16-granite-mha-ia3-1221-maxtext` in us-east5-a, backup
us-central1-a. UE5a handled the last long stints in this family and the
router fork with no preemption. Worktree `/home/xd/.codex/worktrees/loom-granite/maxtext`
on `codex/loom-granite`, runtime `1a0765a913f5af85cff1394bd4a3e538b4d701a9`.
The original-attention path comes from Granite31Base10B at 0352fa2,
retained in 4f67a6b. Reviewed main c5329991 since 219bb322. No missing
fixes in training, checkpoints, summaries, optimizer, AOT or runtime
defaults. Verified rotating TB at 500 steps with begin_step. Both the
native and compiled training paths use the same optimizer factory.

Start from the exact Granite 3.1 1B Base checkpoint. Keep original
16Q/8KV inclusive-causal GQA and the pretrained QK scale. No M state,
Loom attention, teacher or distillation. Train all Q/K/V/O weights
at 0.15× the 3e-4 student schedule (peak 4.5e-5 as in full continuation,
AdamW decay 0.1). Keep IA³ at 1× and RMS gains at 0.15×, both with
a 100-update ramp, no decay. The global warmup is 381 updates, followed
by the original 38,147-update cosine schedule. Stop after 10,000 updates
of 64 × 4096 = 2,621,440,000 targets. CE + 0.001 × main load balance.
The router, expert matrices and tied embedding are frozen. Trainable
QKVO 75,497,472, IA³ 393,216, norms 50,176, total 75,940,864.
Only IA³ adds parameters (+0.375 × 1024²). No KV cache change.

Prediction before launch: 10k validation CE 1.425 (1.415–1.440),
0.71 steps/s (0.68–0.74), no collapse. Primary equal-token benchmarks
are full continuation 1.39565 and frozen-router B + KL 1.48272. Predicted
gaps +0.02935 and −0.05772. Secondary controls B (1.48530) and B + KL
with 0.1× stage-2 router (1.48387). Static anchors 1B 1.510206 and 3B
1.400891 in HF FP32, frozen 1B about 1.51080 in TPU BF16. The difference
to full continuation includes IA³ and its optimizer. The comparison with
B + KL bundles initialization, architecture, attention LR and the time
spent on recovery. Neither difference isolates a single causal effect.

Verified all 11 Granite regression tests and 5 summary-writer tests,
matching full-size HF-weight CPU forward CE and a step-zero full validation
CE of 1.5108010917901955, identical to the original CPT. Loaded the compiled
v5p-16 executable, 0.6488 steps/s at updates indexed 10–14. The throughput
prediction was high. Registry group `granite-mha-ia3-1221` tracks 2k
milestones. Local artifacts under `/data0/xd/bam_diagnostics/loom-granite/train/mha-ia3-1221/`.

### Read-only attribution on the pretrained attention control

The ordinary checkpoints numbered 2,000 and 6,000 are post-update
states 2,001 and 6,001. Verified commit markers and cursors and retained
both in `gs://newproject-1-data-xm4d5/diagnostics/loom-granite-1220/mha-ia3-1221/`.
The step-200 optimizer state has moments only for original Q/K/V/O, alpha_x,
ln1, ln2 and final_norm. All router entries matched the pretrained model.
On CPU in HF FP32, replay the first 128 validation sequences of the fixed
seed-1125 permutation, with 4,096 targets each. Use the pretrained model
plus selected parameter updates from the saved student. Fold each IA³
factor into the corresponding expert down-projection input channel.
For each variant measure the mean paired reduction in CE relative to
pretraining. These are post-training weight swaps, not new training runs.

| Retained updates | 2k gain | 6k gain |
|---|---:|---:|
| All | 0.116956 | 0.129882 |
| MHA | 0.116577 | 0.128798 |
| V and O | 0.099757 | 0.094602 |
| O | 0.072818 | 0.055502 |
| V | 0.039539 | 0.024653 |
| Q and K | 0.018540 | 0.012643 |
| Additional Q and K given V and O | 0.016820 | 0.034197 |

Keeping only the attention updates recovers over 99% of the gain at
both snapshots. Q/K and V/O together outperform their summed standalone
gains by 0.021554 at 6k (95% paired sequence bootstrap 0.01548–0.02739,
20,000 draws with seed 1125). This interaction was −0.00172 at 2k
(interval includes zero). Early V/O dominance does not justify discarding
Q/K. At 2k the average marginal gains of MHA, IA³, norms across the
six possible orders of restoring them were 0.11558, 0.00135, 0.00003.
This does not imply that IA³ can be omitted during optimization.

The 53 rows with at least six EOS targets averaged 0.22135 gain at 2k,
the other 75 averaged 0.04318. EOS itself contributes 0.00631 nats/token
and non-EOS text within the first 32 positions after EOS contributes
0.03886. In a second replay, split the context at EOS inputs, keeping
the same prediction targets and allowing the preceding fragment to
predict EOS. The gain became 0.12745 vs 0.11696 without this restriction.
Access to earlier documents is therefore unnecessary for this measured
gain. Results are specific to this validation distribution.

Local reproduction in `train/mha-ia3-1221` uses `verify_update.py` and
`extract.py` for OCDBT, then `factor.sh 2000 128`, `context.sh 2000 128`,
`vo.sh 2000 128` and `vo.sh 6000 128`. Use `summarize.py 2000`,
`context_summary.py 2000`, and `interaction.py` to produce
`counterfactual-2000.csv`, `context-2000.csv`,
`projection_interactions.csv` and `projection-review-1221.png`.

### 10k outcome and decision

**The pretrained MHA control won every scheduled validation comparison.**
The forecast of 1.425 and a +0.02935 deficit to full continuation was
wrong. The observed 1.383574 is close to the revised 1.384 prediction.
Full continuation has the faster late improvement, narrowing its deficit
from 0.02352 at 4k to 0.01208 at 10k. Its later 14k CE of 1.38299
already matches this 10k result. Durability past 10k is untested here.

| Updates | MHA + IA³ | Full CPT | B + KL | B | B + KL, 0.1× router |
|---:|---:|---:|---:|---:|---:|
| 2k | 1.400872 | 1.422602 | 1.625248 | 1.637395 | — |
| 4k | 1.394373 | 1.417895 | 1.550913 | 1.557001 | — |
| 6k | 1.389938 | 1.410026 | 1.521057 | 1.524340 | 1.521873 |
| 8k | 1.386938 | 1.402852 | 1.499395 | 1.502774 | 1.499839 |
| 10k | 1.383574 | 1.395655 | 1.482719 | 1.485303 | 1.483875 |

All entries above are TPU BF16 evaluations on the same 4,194,304 targets.
At 10k accuracy is 68.2892%, 0.104 percentage points above full CPT.
CE is 0.12723 below frozen 1B on TPU and 0.01732 below the frozen HF FP32
3B anchor. Same-update comparison at 10k: B + KL trails full continuation
by 0.08706 and the restricted MHA control by 0.09915. The frozen subset
can support rapid adaptation in this model. The priority for Loom transfer
is retaining the pretrained attention function. A useful next test is a
same-layer initialization or prefit preserving the joint QK and VO output
on both local and contextual inputs, with B + KL and this control retained.
Post-hoc swaps cannot prove that training only V/O would suffice.

The first service preemption occurred in us-east5-a. Committed checkpoint
4554 with cursor 8 × 512 + 459 = 4555 resumed at step 4555 in us-central1-a.
A second service preemption at teardown did not lose updates or evaluation.
Verified the terminal commit marker, state.step = 10000 and cursor 19 × 512
+ 272 = 10000 under
`gs://newproject-1-llm_base_models_us-central1/log/Granite31MHAIA3Stage2At10k/checkpoints/10000/`.
The registry retained training losses through step 9942. The last mature
native comparison at 9900 gives gaps −0.02225 vs CPT, −0.11097 vs B + KL,
−0.11438 vs B and −0.11291 vs the router fork. The final 100-update TB
samples yield 16.61% expert 21 selection, weighted update RMS 1.375 and
residual RMS 1.052. All 24 primary routers were identical to pretraining.
Verified local TensorBoard sync, both zones free of the run's nodes and
queues, and completed registry status. See `control-lease.json`,
`audit-10000.json`, `terminal-tb.json`, `evals.json`, `eval-references.json`
and `mha-ia3-10000-1221-160318/` in the local artifacts above.
