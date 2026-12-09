# DME v2 without segment-entry filtering

Run two Medium derivatives of the existing v2 U8N8 G3/G6 classes, removing
only the segment-entry context-dependent slot gate. Keep whole-ROM MNorm,
all per-layer dynamic/static readers, and all RAM writes. This completes
v1/v2 x entry-gate on/off at each G without additional control runs.

The working hypothesis is that one entrance-time slot preference, shared
by Q/K/V/O and reused for three or six layers, can restrict later readers.
Per-layer read ports already provide context-dependent selection. The
sigmoid is not a hard deletion; the possible cost is reweighting and
optimization under normalized read-address constraints. Uniform gate
attenuation largely cancels in whole-ROM MNorm. N-gram ROM adds local
context, so the second context filter may be more redundant, but its
benefit is not assumed to add linearly to v2.

## Configuration and pre-run predictions

| RUN | Sparse ROM | Total parameters | Ordinary MLP first17 / last | Terminal gap vs v2 parent | v5p-16 step/s |
|---|---:|---:|---|---|---|
| `LoomFormerMediumDMEv2U8N8G3NoWriteGateFast` | 454,112,400 | 886,226,788 | 2394 / 3787 | -.006 [-.012, +.002] | .650 [.630, .675] |
| `LoomFormerMediumDMEv2U8N8G6NoWriteGateFast` | 908,462,400 | 1,340,576,788 | 2394 / 3787 | -.004 [-.010, +.003] | .620 [.600, .645] |

Small MLP1128 remains unchanged. Repaid entrance projection/bias costs are
180,032 parameters for G3 and450,080 for G6. Both new models have dense-active
371,595,988 (+2160 versus clean Loom), the same as the corresponding v1
NoWriteGate controls. Total parameters differ from their v2 parents by
-32/-80 because of integer ordinary-MLP widths. Added dense port capacity
is7,522,560 =5.224 W_Q; leading dense forward overhead versus clean Loom
is .28346%, excluding lookups, optimizer, padding and communication.

Direct `compare_runs`: each matched v2 parent, matched v1 NoWriteGate,
and clean `LoomFormerMedium`. Native multipliers use historical MHA as
reference. To evaluate additivity, let A=v1 gated, B=v1 ungated,
C=v2 gated, D=v2 ungated, all at matching steps. The symmetric retention
of the sum of individual gains is `(L_A-L_D)/(2*L_A-L_B-L_C)`;
one means additive, above one superadditive. Keep this task-specific;
do not add it to the general report CLI. The normal loss-gap/gain curves
remain the primary report.

## Runtime and launch gates

Implementation stays in `/home/xd/.codex/worktrees/loom-medium-dme/maxtext`,
branch `codex/loom-medium-dme`. Merge the already verified fast implementation
from5ce619e without editing the borrowed Claude worktree. No Pallas changes
are required: the gate is computed outside the fused RAM+ROM reader.

Main infrastructure audited at831b6ff5: train, checkpointing, summary,
compiler and optimizer sources match5ce619e. Retain the prior summary-rotation
regression evidence; run focused combined v2/no-gate causal, document-boundary
and complete-gradient JAX/Pallas parity, plus initialized shape/WD budgets.
Use exact sealed configs, existing full-remat/tuned Splash/Pallas paths,
health ON/internal OFF, TB rotation500 and eval0.

Compile v5p-16/s13500 on the user's idle retained FLEX
`llm-jax-v6e-1-0` in EW4a; preserve it. Queue the formal training resources
concurrently with CPU/AOT preparation, UE5a primary and UC1a backup.
The user subsequently authorized EW4b as a temporary additional backup for
these two RUNs only. The original UE5a/UC1a queue identities and creation
times were verified unchanged; neither the five existing live RUNs nor
the global defaults were changed. See `ew4b-policy-before/after.json`.
RUN budgets remain13500, batch128, T4096, seed9876. Group reporting every4k,
no early stop, shared wakeups with the five existing live RUNs.

TPU identities: `xd-v5p-16-dmev2ng-g3-1209-maxtext` (G3) and
`xd-v5p-16-dmev2ng-g6-1209-maxtext` (G6). These identities must be verified absent
before submission. The launch receipts live under
`/data0/xd/bam_diagnostics/loom-medium-dme-20261207/wave3-launch/`.

## Verified startup

Both RUNs loaded their exact8b86c08 AOT and began at actual step0 in UC1a.
Checkpoint200 committed with cursor checkpoint_step200, global batch128,
seed9876 and the UC1a TruePile4096 files. Steady startup20..59 medians:
G3 .648 andG6 .614 step/s, versus parent startup .644/.611 (unpaired leases).
Pallas fused RAM+ROM, broadcast scan, separate tables, full remat,
health ON/internal OFF, rotation500 and eval0 were verified from workers.
No entry W_c/b_w parameters remain; per-layer read gates are preserved.
Runtime8b86c08 is immutable; later commits only register metadata/docs.
