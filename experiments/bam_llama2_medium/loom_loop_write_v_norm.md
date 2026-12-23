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
## Plain Loop with first-pass KV and 128-token local history

`LoomFormerMediumP5M8x3C5WriteVNormPlainLoopHybridKV128` derives from the
trained Plain Loop runtime `a9a909f`. It retains the same 431,995,364
parameters, three passes, TruePile4096 data, batch of 524,288 tokens, and
15,600-step LR schedule. Passes two and three each read first-pass KV from
the corresponding physical layer and their own KV at distances 1–128.
Both banks include matching positions when available. One rectangular
Splash mask applies the joint softmax and preserves packing boundaries.
The first-pass KV stays in the training graph and receives gradients
from both later passes.

The hypothesis is that shared history stabilizes the long-context
representation while the local KV preserves recent refinement. Expect a
late trailing loss gap of +0.002 versus Plain Loop (plausible −0.008 to
+0.012) and 0.37 step/s versus about 0.40. The first pass's extra live KV
and local Splash tiles can increase training memory and step time despite
the same parameter budget. Compare raw gradient norms and matched-step
loss before comparing at matched cumulative forward FLOPs.

The isolated runtime worktree is
`.auto-agent/worktrees/loom-plain-hybrid-kv128-1223`, branch
`mqy/loom-plain-hybrid-kv128-1223`. The audit against
`origin/refactor-bam` (`54f890f4`) found no applicable fixes to training,
checkpointing, the TensorBoard writer, the optimizer, or AOT. The
remaining base.yml and pyconfig.py differences are model options. Launch
the spot TPU `xd-v5p-16-loom-medium-hybrid-kv128-1223-maxtext` with
us-central1-a primary and us-east5-a backup. The previous matching
16-chip slice ran the entire per-pass gate experiment there without
preemption.

Both workers loaded the sealed `9d64d5d` AOT executable and reported
identical finite loss through step 20. Worker 0's median speed for steps
12–20 was 0.358 step/s, about 10% below the historical Plain Loop.
At length 4,096, the nominal leading forward count is 1,643,294,672
FLOPs/token (+0.59%). The hybrid mask schedules up to seven additional
1,024 × 1,024 local KV tiles alongside ten global tiles per hybrid call.
The tile count is a plausible source of the throughput penalty and is
separate from nominal unmasked-pair FLOPs.

Training completed 15,600 updates on 2026-12-23 at 16:27 UTC, with three
preemptions and four active leases in us-central1-a. Verified the
checkpoint commit marker, Orbax metadata and input cursor at 15,600.
The controller published its TensorBoard completion marker at 16:28 UTC.
Both the TPU and queued resource were independently absent in both
regions. See the regional lease record for the four READY intervals.

At the last shared TensorBoard sample (step 15,590), trailing 1,000-step
training loss was 2.193199 for HybridKV128 and 2.184357 for Plain Loop
(+0.008841). The gap grew from +0.00654 at 2,000 and held near +0.0087
after 8,000. At the final shared leading-forward-FLOPs budget
(1.33535 × 10¹⁹, including LM head), loss was 2.196705 vs. 2.184539
(+0.012165), averaged over 1,000 Plain Loop-equivalent updates. That
budget supports about 15,499 and 15,591 updates, respectively.

After step 14,000 the sampled raw gradient norm medians were 0.2055
and 0.2093, and maxima were 0.2536 and 0.2485 (HybridKV128 and Plain Loop).
Neither trace exhibited the original Loop's two historical spikes.
The measured loss gap exceeds the +0.002 point estimate, and runtime
throughput remained near 0.35 step/s versus about 0.40. The comparison is
based on training loss. The paired and equal-FLOPs charts are under
`training_reports/loomformer_write_v_norm_plain_loop_hybrid_kv128_20261223`.
