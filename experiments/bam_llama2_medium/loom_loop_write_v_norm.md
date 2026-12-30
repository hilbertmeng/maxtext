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

## Plain Loop with per-pass memory gate projections

`LoomFormerMediumP5M8x3C5WriteVNormPlainLoopUntiedGates` derives from the
trained Plain Loop runtime `a9a909f`. Each middle layer selects the gate
matrix for the current pass. This covers `MShift.W_sg`, both writers'
`W_wg`, and all four read arms' `W_rg` and `W_rg_bar`. The matrices have
independent gradients and the three copies start from identical values.
The gate biases already had three pass slices. The packed TPU projection
selects the gate kernels before constructing the fused dot.

The new pass dimensions add 3,686,400 parameters across the eight physical
layers. Vector FFN widths 2,255 and 3,653 for regular and final layers repay
that exact count, leaving 431,995,364 parameters. The leading forward
count including the LM head is 1,619,679,872 FLOPs/token, 0.853% below Plain
Loop. The run retains the 15,600-step TruePile4096 schedule and 524,288
tokens/update. Use Plain Loop as the direct control and compare same-step
and matched-compute late loss, plus raw gradient norm.

Before launch, expect about 0.397 step/s and a trailing loss gap near
-0.002 vs. Plain Loop (plausible -0.008 to +0.007). Independent gates can
specialize to the matrix state at each pass. The smaller vector FFN may
offset some of that gain.

The runtime worktree is `.auto-agent/worktrees/loom-plain-untied-gates-1222`
on branch `mqy/loom-plain-untied-gates-1222`. The audit against
`origin/refactor-bam` at `54f890f4` found no training, checkpoint, optimizer,
AOT or summary-writer fixes to backport. The remaining runtime-config
differences are model options and preserve the sealed Plain Loop lineage.
Use spot `xd-v5p-16-loom-medium-untied-gates-1222-maxtext`,
us-central1-a primary (the Plain Loop's primary and longest recent lease)
and us-east5-a backup.

The 2026-12-22 launch used runtime `8b3cb41` on us-central1-a v5p-16.
Both workers loaded the AOT train step and logged identical loss through
step 18. Worker 0's median over steps 10–18 was 0.401 step/s.

Training completed all 15,600 steps on 2026-12-22 at 23:11 UTC with no
preemption. Verified the checkpoint commit marker, Orbax metadata, and
data cursor at step 15,600, followed by TPU and queue release in both
zones. The terminal checkpoint is
`gs://newproject-1-llm_base_models_us-central1/log/LoomFormerMediumP5M8x3C5WriteVNormPlainLoopUntiedGates/checkpoints/15600`.

At the last shared TensorBoard sample (15,590), trailing 1,000-step
training loss was 2.184309 for Untied Gates and 2.184357 for Plain Loop
(−0.000048). At the last shared leading-forward-FLOPs budget
(1.32395 × 10¹⁹, including the LM head), loss was 2.184631 vs. 2.190367
(−0.005736), averaged over 1,000 Plain Loop-equivalent updates. At that
budget the arms have about 15,591 and 15,458 updates, respectively. The
equal-compute gain is an endpoint comparison of training loss in the
combined narrower-FFN and untied-gate configuration.

After step 14,000 the sampled raw gradient norm medians were 0.2123 and
0.2093 (Untied Gates and Plain Loop), and maxima were 0.2642 and 0.2485.
Both former Original Loop spike windows stayed below 0.274 in sampled
raw gradient norm for both arms. No nonfinite values were observed in
the recorded gradient samples. The comparisons and plots are in
`training_reports/loomformer_write_v_norm_plain_loop_untied_gates_20261222`.
## Plain Loop rank-down and rank-up sharing

Bam #4842 authorizes three fixed-width runs in the shared rank-up worktree
on `mqy/loom-plain-shared-rank-up-1223`. The Plain Loop control trained at
`a9a909f1`. Keep vector FFN widths 2,312 and 3,708, the Plain Loop NoPE/RoPE
geometry, and the 15,600-step TruePile4096 schedule with 524,288 tokens per
step. All three use independent gates, biases, static read keys and readout
scales across passes. Identical initial slices are used for untied rank-down
kernels. The existing 423,098,852-parameter SharedRankUp run supplies the
fourth cell, with both rank-down and rank-up kernels shared.

| Run | Rank-down shared | Rank-up shared | Total parameters | Non-embedding delta vs Plain Loop |
| --- | --- | --- | ---: | ---: |
| LoomDWSep | No | No | 450,427,364 | +18,432,000 |
| LoomDW1shared | Yes | No | 435,681,764 | +3,686,400 |
| LoomDW2shared | No | Yes | 437,844,452 | +5,849,088 |

Expected trailing gap at the end is around -0.002 for DWSep, 0.000 for
DW1shared and +0.004 for DW2shared. The existing both-shared run finished
with a roughly +0.0073 gap on the trailing 1,000-step window. These bounds
are directional because fixed inner widths leave different parameter counts.
Expect approximately 0.39–0.40 step/s for all three on v5p-16, since
the same per-token matrix multiplications run in each pass. Look for
sharding or pass-index regressions if throughput or initial loss diverges.

The current main audit at `34844f5d` found no later train, checkpoint,
optimizer, summary-writer or compiler fixes to port. The main-only base
defaults concern serial memory FFNs and segment ROM, outside this comparison.
Use us-east5-a primary and us-central1-a backup. The latest comparable Loom
leases acquired east5-a first and ran continuously through manual closeout.
Training TPU IDs use `loom-dwsep-1229`, `loom-dw1shared-1229` and
`loom-dw2shared-1229`.

All three started in us-east5-a on `d8a59b1`. Both workers on each TPU
loaded the compiled function and agreed on finite early losses. Startup
throughput was approximately 0.401, 0.398 and 0.398 step/s for DWSep,
DW1shared and DW2shared, respectively. The first group comparison is at
2,000 steps.

### Plain Loop with MShift removed

`LoomFormerMediumP5M8x3C5WriteVNormPlainLoopNoMShift` reads the current
token's normalized matrix directly in every stage. It removes the MShift
projection and biases from the Llama Loom parameter tree. The TPU path uses
the unshifted Pallas kernel with matrix normalization. Keep the Plain Loop
FFN widths, the `a9a909f1` control, and the 15,600-step TruePile4096 budget
at 524,288 tokens per step. The removal saves 692,288 parameters across 18
projection kernels and 34 bias vectors, leaving 431,303,076 total and
310,266,276 excluding the token embeddings and LM head.
The first comparison uses matched 2,000 steps and a trailing 1,000-step window.

We expect a positive loss gap if the direct transfer from the previous
token matters in the presence of causal attention. Inspect first-step loss,
gradients and throughput before interpreting any large gap. The reviewed main
commit `34844f5d` has no additional train, checkpoint, optimizer, summary writer
or compiler fixes to port. The runtime keeps TensorBoard rotation at 500 steps.
Use the `loom-plain-no-mshift-1229` spot v5p-16 in us-east5-a with us-central1-a
as backup, matching the latest comparable leases.

The run started in us-east5-a on `444464b`. Both workers loaded the exact
AOT and agreed on the first eight finite losses. Early throughput was
0.408 step/s after the startup warmup. The run is enrolled in the active
Plain Loop report group.

### Terminal comparison of the four Plain Loop ablations

All four runs completed 15,600 steps on v5p-16 with 524,288 tokens per
step. The final Orbax commit markers, step-local data cursors and
TensorBoard completion markers were verified. All final cursors show
file group 15, step 600 and global batch 128. The controllers confirmed
release of the TPU and queue for all four runs.

The table uses 100 common TensorBoard samples from the trailing
1,000-step window ending at step 15,590, the last logged scalar step
shared with the Plain Loop control. All sampled raw gradient norms
through that step were finite.

| Run | Mean loss | Loss gap vs Plain Loop | Median raw grad norm | Spot preemptions |
| --- | ---: | ---: | ---: | ---: |
| Plain Loop | 2.184357 | 0.000000 | 0.209306 | — |
| LoomDWSep | 2.185266 | +0.000908 | 0.208154 | 4 |
| LoomDW1shared | 2.184484 | +0.000127 | 0.215686 | 5 |
| LoomDW2shared | 2.192600 | +0.008243 | 0.219407 | 5 |
| NoMShift | 2.190060 | +0.005703 | 0.204365 | 6 |

Sharing the rank-down projections alone matched the Plain Loop loss
within 0.00013 in this run. Sharing rank-up projections alone had the
largest measured loss increase. Removing MShift saved 692,288
non-embedding parameters and raised terminal loss by 0.26%; the loss
gap was about 0.0056–0.0058 from 6,000 steps through the endpoint.
The four-arm summary and figure are stored in
`training_reports/loom_plain_dw_sharing_20261229/group_final_15600.{json,png}`.
