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
