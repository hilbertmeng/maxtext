# LoomFormer Loop write-value RMSNorm

`LoomFormerMediumP5M8x3C5WriteVNorm` starts from scratch and compares against
`LoomFormerMediumP5M8x3C5` (runtime `fc0a36f1`). It applies the existing
per-head, parameter-free RMSNorm to the embedding and FFN memory-write values.
Attention write already uses it. The model retains 432,113,060 parameters,
524,288 tokens per step, and the 15,600-step learning-rate schedule and budget
(8,178,892,800 tokens).

The trial tests whether normalizing write values reduces the raw-gradient and
loss spikes previously seen near steps 7,940 and 8,750. Normalization can scale
up small FFN values, so the early loss and raw-gradient trajectory are also
relevant. The fused write already supports this normalization and its backward
pass.

- Runtime worktree `.auto-agent/worktrees/loomformer-medium-loop`, branch
  `mqy/loomformer-medium-loop`.
- Training resource `xd-v5p-16-loom-write-vnorm-1218-maxtext`. Use the original
  Loop arm's UC1a primary and UE5a backup with the regional TruePile4096 replicas.
- Infrastructure audit against `origin/refactor-bam` at `60a15b12` found no
  operational diff in training, checkpointing, AOT, optimizer, or summary-writer
  code requiring a backport. The runtime enables TensorBoard rotation every
  500 steps and calls `begin_step` before writing scalars.

## Two-route MUDD over the vector stream

`LoomFormerMediumP5M8x3C5WriteVNormMudd` keeps the three normalized memory
writers and the 15,600-step TruePile4096 schedule. The shared MUDD router
mixes the embedding and earlier logical-layer vector outputs into two
routes. Each route applies its own postnorm to the historical contribution
before adding the current vector. Attention uses one route. The FFN and
residual additions share the other. Middle layers reuse their router across
passes, with a separate slot for each position in the logical history.

The routers and postnorms add 1,596,456 parameters (1.109 `D²`).
Reducing the ordinary vector FFNs by 25 and the last by 18 repays 1,594,800.
The resulting model has 432,114,716 parameters, 1,656 above WriteVNorm.
At equal steps, the added router and history mixing minus the FFN savings
increase leading forward FLOPs by about 0.16%, excluding norm and elementwise
overhead. Explicit rematerialized layer calls hold one logical vector history
and preserve middle weight sharing. This changes the initial RNG path and
execution layout of the comparison.

The primary comparison is vs. WriteVNorm, with the original Loop as a
secondary reference. Before launch, the expectation is a small final
training-loss gain vs. WriteVNorm (target -0.002, plausible -0.008 to +0.004)
with similar stability and slightly lower throughput (0.36 step/s, plausible
0.32–0.40). Compare equal-step loss, raw gradient norms at startup and around
steps 7,940 and 8,750, and late loss. Training loss measures the effect of
the MUDD package and the width adjustment on the loop.

- Runtime worktree `.auto-agent/worktrees/loomformer-medium-loop`, branch
  `mqy/loomformer-medium-loop`.
- TPU `xd-v5p-16-loom-write-vnorm-mudd-1219-maxtext`, UC1a primary and UE5a
  backup. Use the existing regional TruePile4096 replicas.
- Runtime `cdc196d1` loaded the pinned v5p-16 AOT and started in UC1a.
  The initial throughput gate reached step 18 at 0.357 step/s and loss
  10.087153. WriteVNorm previously ran at about 0.396 step/s.
- The audit of `origin/refactor-bam` at `cae0255e8` found additional DME
  changes in LoomFormer, with no new training, checkpointing, AOT, or
  launch fixes in MaxText following the WriteVNorm audit.

### Final result

The run completed 15,600 steps on 2026-12-20 and closed out at 04:45 UTC.
The final checkpoint and data cursor both record step 15,600. The controller
recovered from four spot preemptions. The TPU VM and queued resource were
verified absent in both configured zones after completion.

The last shared TensorBoard sample was step 15,590. The mean over matched
samples in the trailing 200 training steps was 2.15726 for WriteVNormMudd,
2.16662 for WriteVNorm, and 2.16699 for the original Loop. MUDD's gaps were
-0.00936 vs. WriteVNorm and -0.00974 vs. the original Loop. Sustained
throughput was about 0.356 step/s vs. about 0.396 for WriteVNorm.

| Raw grad norm | WriteVNormMudd | WriteVNorm | Original Loop |
|---|---:|---:|---:|
| Step 0 | 152.814 | 177.939 | 114.500 |
| Peak, steps 7,890–8,000 | 0.264 | 0.283 | 11,427.196 |
| Peak, steps 8,700–8,800 | 0.209 | 0.229 | 3,939.970 |

Both normalized variants passed the original Loop's two spike windows.
The final loss advantage is measured on training loss for the tested MUDD
package, which includes the vector FFN width adjustment. Plot and scalar
summary are in `training_reports/loomformer_write_v_norm_mudd_20261219`
as `comparison_015600.png` and `comparison_015600.json`.

## Vector FFN rotation across loop passes

`LoomFormerMediumP5M8x3C5WriteVNormFFNRotate` tests whether alternating the
roles of the three existing SwiGLU matrices helps shared middle layers.
For each of the eight physical middle layers, let `G` be `wi_0`, `V` be
`wi_1`, and `O` be `wo`. The `(gate, value, output)` order is
`(G, V, O)`, `(G, O.T, V.T)`, and `(O.T, V, G.T)`. Kernel paths, initial
seed, scan axes, and stored orientations match WriteVNorm. The matrix-stream
FFN, memory writes, prelude, and coda use the same configuration as WriteVNorm.

The run starts fresh and matches WriteVNorm's 432,113,060 parameters and
15,600-step TruePile4096 schedule. Both use 524,288 tokens per step, for
8,178,892,800 tokens. Each pass still runs the same three dense contractions.
Before launch, the expectation is about 0.39 step/s (0.37–0.41) and a small
late loss difference (estimate +0.004, plausible -0.006 to +0.015) vs.
WriteVNorm. Reuse can benefit depth specialization, while matrices serving
both input and output roles could make optimization harder. Compare matched
steps and monitor raw gradient norms during startup and around both original
Loop spike windows.

- Runtime worktree `.auto-agent/worktrees/loomformer-medium-loop`, branch
  `mqy/loomformer-medium-loop`.
- TPU `xd-v5p-16-loom-write-vnorm-ffn-rotate-1221-maxtext`, us-central1-a
  primary and us-east5-a backup, with the regional TruePile4096 replicas.
- The audit at `origin/refactor-bam` `5ca40001` found no new changes to
  MaxText's training, checkpointing, TensorBoard writer, optimizer, or AOT
  entry points since the previous audit at `cae0255e8`.
- Runtime `7e376d3` loaded the pinned v5p-16 AOT in us-central1-a. The
  startup gate reached step 15 with loss 10.179612 and 0.398 step/s.
- After regional recovery to us-east5-a, the run was paused on request on
  2026-12-21 at 07:42 UTC with committed checkpoint 6,601. The TPU was
  retained for the follow-up. At step 6,000, matched trailing-1,000 training
  loss was 2.36728 for FFNRotate and 2.35641 for WriteVNorm (gap +0.01086).

## Swap the vector FFN input and output in pass 2

`LoomFormerMediumP5M8x3C5WriteVNormFFNSwapPass2` uses the same three stored
kernels per physical middle layer, with these SwiGLU roles.

| Middle pass | Gate | Value | Output |
|---|---|---|---|
| 1 | `G` | `V` | `O` |
| 2 | `G` | `O.T` | `V.T` |
| 3 | `G` | `V` | `O` |

The fresh run matches WriteVNorm's seed, 432,113,060 parameters, dense
contractions and 15,600-step TruePile4096 schedule. Compare matching steps
against WriteVNorm and use the original Loop as a second reference. Use a
trailing-1,000-step loss mean and show raw gradient norms, including within the
original Loop's spike windows. The working expectation is about 0.40 step/s
and a late loss gap near +0.002 vs. WriteVNorm (plausible -0.006 to +0.010).
Restoring the third pass gives each kernel fewer conflicting roles, so this
variant could narrow FFNRotate's gap.

The experiment reuses the retained `v5p-16` in us-east5-a, with us-central1-a
as the fallback zone and the existing regional TruePile4096 replicas.

The owner stopped the run after the 4,000-step comparison on 2026-12-21.
At matched step 4,000, trailing-1,000 loss was 2.46366 for FFNSwapPass2,
2.45918 for WriteVNorm and 2.47000 for FFNRotate. The gap vs. WriteVNorm
fell from +0.01060 at step 1,000 to +0.00396 at step 3,000, then ended at
+0.00448. The final gap vs. FFNRotate was -0.00634. Median raw grad norms
over that window were 0.22454, 0.22021 and 0.22084, respectively. All 100
matched raw-gradient samples per arm were finite. Steady speed was about
0.397 step/s. The final checkpoint and matching input cursor were verified
at step 4,016. The TPU and queued resource were absent in both regions.
The run had one us-east5-a lease of 2h52m30s, with no preemptions. The chart
and receipt are in `training_reports/loomformer_write_v_norm_ffn_swap_pass2_20261221`.

## A2 local vector FFN block roll

`LoomFormerMediumP5M8x3C5WriteVNormA2` directly derives from WriteVNorm.
It uses the standard kernel roles and rolls the assembled SwiGLU activation
before `wo`, only in the eight repeated vector FFNs. The configured shifts
are 0, 17, and 37 blocks. On v5p-16 the FFN feature-shard count is one, so
the 2,312 channels contain 18 full 128-channel blocks and an untouched
eight-channel tail. The effective shifts are 0, 17, and 1 blocks. The
sharding constraint preserves the resolved batch and sequence partitioning.
On a feature-sharded mesh it keeps each shard's full blocks and tail local.

The trial uses 432,113,060 parameters and the same 15,600-step schedule,
seed, TruePile4096 data and 524,288 tokens per step as WriteVNorm. Compare
matched steps with trailing-1,000 loss and raw gradient norm. Before launch,
the estimate is 0.397 step/s (within about 2% of WriteVNorm) and a small late
loss gap near +0.001 (plausible -0.005 to +0.008). The shift can diversify
which hidden channels feed a down-projection row across passes, with the
tradeoff of reusing a row on less correlated inputs.

- Runtime worktree `.auto-agent/worktrees/loomformer-medium-loop`, branch
  `mqy/loomformer-medium-loop`. The audit at `origin/refactor-bam` `5ca40001`
  found no new training infrastructure changes since the prior Loop audit.
- Independent spot TPU `xd-v5p-16-loom-write-vnorm-a2-1221-maxtext`,
  us-east5-a primary and us-central1-a fallback.
- Verify exact parameter initialization, recorded health metrics, and separate
  forward/reverse optimized HLO for the block roll on a feature-sharded mesh.

The CPU gate verified bit-identical initial parameters and two full-remat
training steps. A four-device CPU test checked the local forward and reverse
permutation with simultaneous batch and feature sharding. Neither lowered
roll contained a collective. The full v5p-16 optimized HLO preserved the
multiset of 620 collective-permute starts, including their source/target
routes and tensor shapes. Whole-step FSDP all-gather instructions changed
from 196 to 200 as XLA rearranged middle-layer parameter gathering. These
static instruction counts do not determine the dynamic ICI traffic.

Runtime `d7a4faf` loaded its v5p-16 executable on both workers in us-east5-a.
Step 0 loss was 10.852958 on both workers. At step 19, throughput was
0.391 step/s and loss was 10.043921. WriteVNorm previously sustained about
0.396 step/s. This measures startup throughput. A paired device-profile
measurement remains open.

The owner stopped A2 after the 3,000-step comparison on 2026-12-21.
Trailing-1,000 training loss was 2.54058 for A2 and 2.53161 for WriteVNorm,
a gap of +0.00897. The gap narrowed from +0.01717 at 1,000 to +0.00981 at
2,000. The trailing raw grad norm medians at 3,000 were 0.24453 and
0.24273, respectively, and all sampled raw grad norms were finite.
Steady speed was about 0.388–0.389 step/s compared with about 0.396 for
WriteVNorm. Checkpoint 3,019 and its matching input cursor were verified.
The TPU and queue were absent in both zones after a single 2h13m58s
us-east5-a READY lease with zero preemptions. The plot and receipt are in
`training_reports/loomformer_write_v_norm_a2_20261221`.

## Stage-dilated MUDD with recurrent matrix writes

The two Medium runs derive from the stage-dilated training runtime
`f52745d` and use the same TruePile4096, 524,288 tokens per step, 15,600
updates and LR schedule. Both use sequential attention and FFN matrix
writes, controlled by the normalized vector residual after the respective
update. The memory FFN retains the parent's SwiGLU projections. The
attention read and both vector residual updates retain their existing
structure. Middle-layer down/up address projections, write gates and
decay projections each have a pass axis.

Both arms start at 95.26% retention from zero decay kernels and +3
biases. The Decay arm retains the original RMS write-key scaling. The
DecayDelta arm uses L2 keys, starts its two write gates at logit −2, and
retrieves the retained state's projection on each key before predicting
its residual. A common divisor from the largest absolute row-sum bound
keeps the summed eraser positive semidefinite with spectral norm at most
one in exact arithmetic, including coincident heads. The matrix writes
use JAX batched dots. The Pallas matrix-read path remains in use.

The 12,981,312 new parameters are offset by 12,981,600 vector FFN
parameters. Regular and last FFN widths are 2,087 and 3,484. Each arm
therefore has 430,827,598 parameters, 288 below the parent. Comparing the
two arms measures switching to Delta and its write-gate initialization.
The parent comparison also includes post-residual routing, pass-specific
write projections, and width repayment.

Before launch, expect Decay to sit near +0.002 trailing loss against
Dilated MUDD and Delta near +0.005, with either sign plausible at this
scale. Expected throughput is about 0.36 and 0.32 step/s, respectively,
versus 0.40 for the parent. These estimates depend on TPU lowering of the
serial memory dots. Use the parent directly and compare both variants on
matched steps, with a focused review of early gradient norms.

The implementation is on `mqy/loom-dilated-mudd-1225` in
`.auto-agent/worktrees/loom-dilated-mudd-1225`. The audit against
`origin/refactor-bam` at `34844f5d` found model-specific defaults and no
applicable training, optimizer, AOT, checkpoint or summary-writer fixes.

Both runs started on us-east5-a from `7fabbf9`. Each TPU's two workers
loaded its target AOT and agreed on finite losses through the startup
check. Measured early throughput was 0.332 step/s for Decay and 0.305
step/s for DecayDelta.

### Gated Delta without dynamic decay

The follow-up in bam #4735 removes the decay projection and bias entirely.
Both writes use the current matrix at unit retention, then apply the same
gated prediction residual with the same eraser cap and gate-logit
initialization as DecayDelta. To isolate removing decay, vector FFN widths,
post-residual write inputs and per-pass parameters stay at the DecayDelta
settings. This removes 2,536,512 decay parameters, for 428,291,086 total,
0.59% below the original Stage-Dilated MUDD. Train from scratch on the same
15,600-step TruePile4096 plan. The direct comparisons are Stage-Dilated
MUDD, DecayDelta through its final overlap, and Decay.

Expected early trailing loss gap against Stage-Dilated MUDD is +0.02 to
+0.04. This arm tests whether loss or the larger Delta gradient norms come
from the added decay. Expected throughput is about 0.30–0.32 step/s
against the original's roughly 0.40, with the serial Delta contractions
still present.

DecayDelta closed at committed checkpoint 2,366 with its data cursor and
regional release verified. Final common TensorBoard step 2,360 had a
trailing loss gap of +0.0260 vs the original and -0.0034 vs Decay. The
gap vs the original changed from -0.0145 at 1,000 to +0.0377 at 1,500,
then narrowed. The final-window gradient medians were 0.557 for DecayDelta,
0.322 for Decay and 0.327 for the original. The measured early gradient gap
and loss penalty were larger than expected. The READY lease was 2h18m13s
in us-east5-a with no preemption.

Delta-only started in us-east5-a on `3f06345`. Both workers loaded the
compiled executable and agreed on finite losses through step 82. Early
throughput was about 0.322 step/s, roughly 6% above DecayDelta's startup
throughput.

### Final closeout after bam #4783

Decay stopped at committed checkpoint 6,313 and Delta-only at 2,784.
The checkpoint cursors and TPU and queue release in both zones were
verified. Raw TensorBoard files include the final observed scalar steps.
Both runs trained in us-east5-a with no preemption. The complete READY
leases lasted 5h31m06s for Decay and 2h33m14s for Delta-only.

Decay's trailing 1,000-step loss gap against the original narrowed from
+0.03130 at 2,000 to +0.02423 at 4,000 and +0.02063 at its last scalar
step, 6,310. Its final gradient norm median was 0.239 vs 0.258 for the
original. Its loss penalty was larger and speed lower than the early
estimates. Delta-only's early advantage had largely disappeared by step
2,000, then its loss tracked the original through its last scalar step,
2,780. Its final loss gap was -0.00059 against the original and -0.02789
against Decay. At step 2,360 it was -0.02669 against DecayDelta over the
last shared window. The final gradient norm median was 0.525 vs 0.304 for
the original. Delta-only ran near the upper end of the throughput estimate
and had a smaller loss penalty than expected. The early stop bounds these
comparisons to the observed training windows.
