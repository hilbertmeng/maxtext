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


## Completed v2 G3 ungated result and eight-cell summary

`LoomFormerMediumDMEv2U8N8G3NoWriteGateFast` completed 13,500 at 2026-12-10T09:52:08Z
(17:52:08 Asia/Shanghai, 2026-12-10). Final checkpoint 13500/root cursors agree;
seed 9876, global batch 128 and two infeed hosts are preserved. TB SYNC_OK and
all three eligible-region node/queue deletions are independently verified.
The other seven RUNs are already complete and closed; no training TPU remains
owned by this experiment family. The user's retained FLEX compiler is unaffected.

The ordinary final five paired windows are [12600, 12800, 13000, 13200, 13400]. Train loss is 2.20093548.

| Comparator | Loss gap | MHA-reference gain |
|---|---:|---:|
| `LoomFormerMediumDMEv2U8N8G3Fast` | -0.00006564 | 1.00029678 |
| `LoomFormerMediumDME16G3NoWriteGateFast` | -0.02141752 | 1.10683979 |
| `LoomFormerMedium` | -0.04776908 | 1.27439308 |

The initial gate-removal benefit fades from -.00199 at 4k to -.00063 at 8.4k,
-.000076 at 13.2k and -.00006564 final. The -.006 point prediction was substantially
too optimistic. G3 ends essentially level with its gated v2 parent; G6 retains
a small positive benefit. The v1 G3>G6 gate-removal ordering must not be mixed
with the reversed v2 ordering. A longer reuse interval alone does not explain
this reversal; no causal filtering mechanism has been established.

As an engineering choice, the ungated v2 versions are attractive here: G3 is
level, G6 slightly better, and the segment-entry control is removed. This does
not make gate removal the main v2 improvement. v2 changes both encoding and
sparse capacity, including 2.5x same-G sparse parameters, so the n-gram-specific
contribution has not been isolated.

Sparse ROM remains 454,112,400. Total 886,226,788 is 32 below the gated parent;
ordinary 2394/last 3787 and small 1128 repay the removed entrance projections.
Startup .648 versus parent .644 step/s is unpaired and consistent with the
.650 [.630,.675] speed bet. Dense-active residual versus clean Loom is +2160.

### Final-window data recovery

The final report event initially stopped at 13.2k because the native console
cache lacked 13380,13390,13400,13410,13420 from a reclaimed lease. All five actual
learning/loss scalars were present in completed TensorBoard. Their step alignment
was checked against four later overlapping console/TB points within console
rounding precision; only these five absent cache entries were imported at six
decimals through native import-loss. No existing cache value was overwritten,
no interpolation was used, and native emit-report was regenerated at observed
step 13500. The report/gain calculations remain native registry outputs.
Evidence: `final-g3-window-recovery-proof.json`, recovered STEP LOSS file,
completed TB export, import/emit log and `report-final.json` under the task root.

### Resource and recovery accounting

Native history contains 13 preemptions and 14 fully timestamped READY leases,
totaling 6h44m01s. READY includes preparation/restore and is not pure
useful training time. End-to-end launch span is 27h48m41s; the difference includes
queueing, setup and incompletely timed preparation-only allocations, not a
precisely measured pure queue duration. Every native READY lease is in
`final-g3-native-leases.txt`; additional observations are recorded below in the
regional history. The failed G6-to-G3 reuse attempt transferred neither G6
weights nor its physical TPU. It reset G3 queue ages by canceling too early;
G3 resumed from its own preserved checkpoint 9495 with unchanged model, optimizer,
data and schedule. See the G6 closeout section for the explicit ordering error.

Standby retention was raised from 50 steps/new CP/cap 600s to 500/new CP/cap 900s
only for these two v2 ungated RUNs. Atomic before/after proof confirms existing
queue identities and ages survived that policy update. A later short EW4b lease
preserved older UE5a/UC1a queue ages under the new policy. No formal stop/review
was applied; the original 13,500 endpoint was completed.

### Eight-cell comparison on shared windows

The table below uses the same five windows across all eight completed RUNs,
excluding G6's missing 12.8k window when selecting the intersection.
These shared-window means can differ slightly from a class's own last-five
summary; do not mix their window sets in arithmetic. Gain is averaged from the
native per-window MHA-reference ratios, not formed from average losses.

| Version / G / entry gate | Sparse ROM parameters | Train loss | Gap vs clean Loom | Gain vs clean Loom |
|---|---:|---:|---:|---:|
| v1 / G3 / gated | 181,555,200 | 2.22978492 | -0.01926740 | 1.11072592 |
| v1 / G3 / ungated | 181,555,200 | 2.22266952 | -0.02638280 | 1.15160203 |
| v1 / G6 / gated | 363,110,400 | 2.21451636 | -0.03453596 | 1.19845175 |
| v1 / G6 / ungated | 363,110,400 | 2.20993160 | -0.03912072 | 1.22477997 |
| v2 / G3 / gated | 454,112,400 | 2.20089284 | -0.04815948 | 1.27670717 |
| v2 / G3 / ungated | 454,112,400 | 2.20084484 | -0.04820748 | 1.27698249 |
| v2 / G6 / gated | 908,462,400 | 2.18497864 | -0.06407368 | 1.36813428 |
| v2 / G6 / ungated | 908,462,400 | 2.18229300 | -0.06675932 | 1.38356026 |

v2 changes both encoding and sparse capacity (2.5x at the same G), so its benefit is a combined intervention.
Entrance-gate removal preserves per-layer read gates; dense active budgets are matched up to recorded integer residuals.
