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
