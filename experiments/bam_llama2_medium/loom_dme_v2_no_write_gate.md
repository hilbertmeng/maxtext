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


## Completed v2 G6 ungated result

`LoomFormerMediumDMEv2U8N8G6NoWriteGateFast` completed 13,500 on immutable runtime 8b86c08.
Final statistics use the five available matched native windows
12.4k,12.6k,13k,13.2k,13.4k. The 12.8k window has only four of the required
five samples. A one-time export of the completed TB confirms the missing
12800 sample; no interpolation or reduced sample threshold was used.
Train loss over these windows is 2.18229300.

| Comparator | Loss gap | MHA-reference gain |
|---|---:|---:|
| `LoomFormerMediumDMEv2U8N8G6Fast` | -0.00268564 | 1.01127803 |
| `LoomFormerMediumDME16G6NoWriteGateFast` | -0.02763860 | 1.12964632 |
| `LoomFormerMedium` | -0.06675932 | 1.38356026 |

The gated-parent advantage narrows from -.00386 at 3.8k to -.00317 at 8k,
then holds near -.00269 at 12k and the endpoint. The -.004 point prediction
was optimistic, but the result is inside [-.010,+.003]. Gate removal has a
small positive terminal effect in v2 G6; it does not reproduce the larger
v1 gate-removal improvement. Symmetric additivity with the n-gram change
averages .94464223 over this G6 four-cell matched window set. This is the
mean of window-level ratios, not a ratio of mean improvements. The same
statement must not be transferred to G3, whose result is still provisional.

ROM storage is unchanged at 908,462,400 parameters. Total 1,340,576,788 is 80
below the gated parent through integer MLP repayment. Dense-active residual
versus clean Loom is +2160; ordinary 2394/last 3787 and small 1128 are unchanged.
Startup .614 step/s versus gated .611 is an unpaired comparison; the
.620 [.600,.645] speed bet is consistent with the observed startup.

Checkpoint 13500 and root cursors match (seed 9876, global batch 128, two infeed
hosts); local TB sync and all three eligible-region node/queue deletions are
verified. Native history has three preemptions and four READY leases, with
UC1a -> EW4b resource assignments; additional preparation-only evidence is
listed in the regional history below. Exact READY duration of the brief
post-completion retention is unknown and is not in the native lease sum.

The attempted warm reuse did not transfer the physical TPU or G6 weights:
G3's own checkpoint 9495 was repaired on the retained worker, but the worker
was service-suspended before the G3 launch. G3's original-name controller
was restored with unchanged runtime/AOT/data plan. Its old pending queues
had already been deleted, resetting their ages. This was an avoidable
ordering error: checkpoint readiness should precede candidate cancellation.
The completed G6 source was cleaned with native Recovery.cleanup; the G3
RUN remains authorized to finish, and the user's FLEX compiler was untouched.

Evidence under `/data0/xd/bam_diagnostics/loom-medium-dme-20261207/wave3-launch/`:
`completed-proof-g6.json`, `closeout-g6-local.log`, `g6-final-leases.txt`,
`report-g6-final.json` and delivery/plot provenance; the native handoff journal
and fallback receipts preserve the failed attempt. No interim quality results
were entered into the class ledger before this final closeout.
