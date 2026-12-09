# Medium DC stacking: Mudd versus LoomFormer

Task: compare the incremental benefit of each requested DC configuration, rather
than select a new SOTA. Formal source is main `refactor-bam`; the clean snapshot
under `/data0/xd/dc-mudd-loom-launch` is used for sealed CPU/AOT preparation.
Task artifacts: `/data0/xd/bam_diagnostics/dc-mudd-loom-20261130`.

| RUN | TPU ownership | DC | Direct no-DC comparison |
|---|---|---|---|
| `DC2MuddLlama2MediumPropRouterFixedPostNormTruePile` | `xd-v5p-16-311560-maxtext` | G1/R2, QChunk512/remat | `MuddLlama2MediumPropRouterFixedPostNormTruePile` |
| `LoomFormerMediumDC2G4R1` | `xd-v5p-16-311561-maxtext` | G4/R1, Pallas DC | original V5 SwiGLU (`...MPreNormQKScaleTruePile`) |

The user explicitly retained the different DC group/rank and budget treatments.
Mudd repays DC from growing MLPs (base3136, final4845); total433,931,323 is
1,584 below its433,932,907-parameter parent. Loom keeps its parent's MLPs;
total434,205,412 is2,093,184 above432,112,228. Thus the outcome compares these
practical derivatives, not an isolated architecture-by-identical-DC interaction.
Existing Mudd router/post-norm parameters retain their historical budget policy.
No QKNorm is enabled in either new RUN or either comparison. The CPU parameter
audit confirms no Q/K norm parameters in either new model or either current
parent. Immutable historical comparison commits are2f37301 (Mudd) andf8d07cd
(V5). The user chose to reuse V5 instead of retraining the clean Loom no-DC class;
initialization/execution refactoring is consequently not isolated by this test.

Let d_L=L_LoomParent-L_LoomDC and d_M=L_MuddParent-L_MuddDC. Primary metric:

`K=(L_MuddDC-L_LoomDC)/(L_MuddParent-L_LoomParent)`; `I=K-1`.

K>1 means DC widens Loom's existing lead; K<1 means it narrows. Use native
`--paired-gain-ratio LOOM_DC LOOM_PARENT MUDD_DC MUDD_PARENT`, not a separate
ad-hoc implementation. Plot cumulative direct-parent gaps, each derivative's
MHA-reference gain multiplier, and K at exact shared mature200-step windows,
from step600. If the parent gap approaches zero or changes sign, flag the ratio
and prioritize the four underlying losses/deltas rather than an unstable ratio.

Same-size budget: T4096, global128, seed9876,13,500 steps, schedule13,500.
UE5a primary, UC1a backup; preserve accepted regional queues. Generic training
health ON, internal activation statistics OFF, TB GCS rotation500, CP200.
Report both runs together every2,000, no performance stopping: this is a
complementarity experiment. Keep each actual progress horizon visible.

Pre-run prior: both DC derivatives improve, Mudd's incremental improvement is
larger (roughly.004 versus.002), yielding K about.98 (plausible.90--1.06).
Timing prior on v5p-16: Mudd QChunk roughly.35--.50 step/s; Loom roughly.55--.65;
verify actual startup against comparable generic-health parent measurements.
These are hypotheses, not stopping rules. Retained compilers are not owned by
this task. CPU-host AOTs use the verified pinned JAX0.8.1 environment and disjoint
CPU sets; start each ready member without waiting for the other.

Loom's first startup exposed a host-side guard mismatch: current train.py knew
only legacy BAM rank-up names, while clean Loom intentionally replicates
`W_r2`/`W_w2` under its existing auto policy. Raw per-chip overhead was0.22655;
this was not an OOM or an unexpected new DC replication policy. Extend the
architecture-scoped by-design filter, preserving the2% guard for every other
parameter. A four-device CPU regression verifies the intended exemptions,
rejection of an unexpectedly replicated output projection, and unchanged legacy
behavior. `train_step`/`eval_step` ASTs and model configuration are unchanged.
Retain311561's allocated TPU; rebuild its sealed AOT at the startup-fix commit
and relaunch the same RUN before any training step, while Mudd keeps training
at its original commit. The original compiled artifact is retained for provenance.

## Plain MHA + DC control

User added `DC2MHAMediumPropTruePile`, TPU `xd-v5p-16-311562-maxtext`.
It derives from the historical MediumProp MHA control, disables BAM and QKNorm,
and uses the Mudd arm's G1/R2 Pallas/SaveRes kernel settings. All18 ordinary
SwiGLU widths3142 repay DC; total432,116,016 is5,184 below the MHA parent's
432,121,200, an integer-width residual. No additional per-layer width mechanism
is introduced. Same T4096/global128/seed9876 and13,500-step schedule.

This control distinguishes generic DC benefit from architectural complementarity.
Retain the original Loom-vs-Mudd paired K, and additionally use native four-run
ratios `(MHA_DC-X_DC)/(MHA-X_parent)` for X=Mudd,Loom once the new control has
matched windows. These measure whether the architecture's advantage over MHA
expands or contracts under DC. MHA+DC has no meaningful MHA-reference *own-parent*
gain ratio (zero denominator); show its direct-parent gap instead of fabricating
one. Keep all three in the same report group, each at its actual horizon.

Pre-run MHA prior: DC improves terminal loss by about0.02 (roughly0.01--0.03);
Pallas timing roughly0.5--0.65 step/s, to be measured. No performance stopping.
The concurrent311560 kernel hot switch takes priority: its old trainer remains
active through AOT preparation, and its committed-anchor overlap is preserved.

## Mudd Pallas handoff receipt

Runtime `f81f3be0dba5a4df5f6b5f527da10b4fdf80df27` resumed the same
RUN/TPU311560 in UE5a from committed checkpoint4000. The old trainer
continued to4064 while preserving4001--4030 for post/post replay. Both new
workers restored4000 and started4001, loading the exact precompiled executable.
The30 matched losses differ by mean absolute0.000223 and maximum0.002046.
Matched steady steps4020--4064: harmonic speed0.325833 ->0.543788 step/s
(+66.9%). No TPU was released, and parameters/optimizer/data cursor were retained.
Proof: `/data0/xd/bam_diagnostics/dc-mudd-loom-20261130/kernel-switch/OVERLAP_VALIDATED.json`;
full source, logs and committed cursor evidence are beside it. These are kernel
handoff validation data, not an interim experiment conclusion.

The short overlap did not validate long-run SaveRes stability: Mudd first became
nonfinite at 4611, and the plain MHA control at 251. Exact formal-topology replay
isolated the saved-residual/remat path; see
[dc_save_res_numerical_failure.md](dc_save_res_numerical_failure.md).
Both now use runtime `8df888c`, full remat and no named saved residual. Mudd
resumed its healthy pre-switch checkpoint 4000; MHA restarted from zero. Failed
tails were removed from active comparison caches and preserved as diagnostics.
Loom was verified to use full remat throughout, so the user's conditional
restart request did not require restarting it.

## Loom completed 13,500 (2026-11-30)

Runtime `ca9128f` finished on UE5a v5p-16. Against the user-selected original V5
control, the final five windows (12,600 through 13,400) average loss 2.23480004
versus 2.24377876, gap -0.00897872 and mean MHA-reference gain multiplier
1.05017094. The late benefit stayed near -0.009 rather than expanding. The
pre-run expectation of about -0.002 underestimated this benefit by about 4.5x.
Steady throughput was about 0.511 step/s versus the historical parent's 0.677
(unpaired, about -24.5%); its additional 2,093,184 parameters were not repaid.
The different DC recipes and clean-versus-legacy parent limitation above still
apply. Final matched Mudd/MHA interaction metrics await their completion.

Checkpoint 13,500 and its data cursor, complete TensorBoard sync, and node plus
queue absence in UE5a/UC1a were verified. One preemption occurred, with no active
zone switch. All READY intervals (UTC): 11:46:39-16:06:33, 4h19m54s, preempted;
16:13:36-19:59:38, 3h46m02s, completed. The full assignment was
11:42:14-19:59:38. Sources and final plots are under the task artifact directory,
`loom-final-*` and `report-loom-final-20261130/`. The report clock now follows
Mudd's fixed 2k milestones; the remaining two RUNs continue to 13,500.

## Mudd completed 13,500 (2026-11-30)

The accepted trajectory uses original native QChunk through 4000 and Pallas/full
runtime `8df888c` thereafter. The failed SaveRes tail is excluded. Final five
windows (12,600 through 13,400) average loss 2.27930968 versus parent 2.33115588,
gap -0.05184620 and mean MHA-reference gain multiplier 1.56563765. The early
advantage narrows but remains substantial at completion. This is about 13x the
pre-run -0.004 expectation. Full-remat Pallas runs about 0.482 step/s: +47.8%
versus paired QChunk timing, about -30.2% versus the historical parent's 0.691
(unpaired). Total parameters remain 1,584 below the parent.

The terminal mean paired K is 0.50942795: Loom's lead over Mudd contracts from
0.08737712 to 0.04450964. The original K~0.98 forecast was wrong because DC
helped Mudd far more than expected. Loom still leads; this does not show that
DC eliminates its architectural advantage. The plain-MHA DC control is still
training and is needed to separate generic DC benefit from extra Mudd synergy.

Checkpoint 13,500/cursor, TensorBoard sync and node/queue absence in UE5a and
UC1a were verified. P0, no active-zone switch. One chronological READY lease:
2026-11-30 11:42:41-21:55:20 UTC, 10h12m39s, completed; this includes the retained
TPU's kernel handoff, numerical-failure pause, replay and recovery. Assignment:
11:38:41-21:55:20 UTC. The report clock now follows MHA's fixed 2k milestones.

## Completed three-way comparison (2026-11-30)

All three completed 13,500; statistics below use exactly the same final five
200-step windows, centers 12,600 through 13,400, with five console samples per
window. Ratios are means of the native per-window ratios, not ratios of means.

| Derivative | Parent loss | DC loss | DC minus parent | MHA-reference own-parent gain multiplier | Throughput vs historical parent |
|---|---:|---:|---:|---:|---|
| MHA G1/R2 | 2.42281904 | 2.35501768 | -0.06780136 | undefined (parent is MHA) | .533 vs .714, -25.4%, unpaired |
| Mudd G1/R2 | 2.33115588 | 2.27930968 | -0.05184620 | 1.56563765 | .482 vs .691, -30.2%, unpaired |
| Loom G4/R1 | 2.24377876 | 2.23480004 | -0.00897872 | 1.05017094 | .511 vs .677, -24.5%, unpaired |

DC improves all three, but its incremental gain is largest for plain MHA,
then Mudd, then Loom. With DC added to both sides, Mudd's advantage over MHA
retains 0.82595367 of its no-DC value; Loom's retains 0.67147165. The corresponding
additional MHA DC gains are 0.01595516 and 0.05882264. Both architectures still
beat MHA with DC. Terminal Loom-vs-Mudd K=0.50942795, I=-0.49057205.

The matched G1/R2 MHA/Mudd comparison does not support extra positive Mudd-by-DC
complementarity on this budget: Mudd's own large DC gain alone would have been
misleading. Functional overlap with existing cross-layer/channel mixing is a
plausible interpretation, not an isolated mechanistic finding. Loom's result
also includes the accepted G4/R1 and clean-runtime/legacy-parent differences.
The final ordering of absolute loss remains Loom < Mudd < MHA. Pre-run priors
underestimated the gains for all three (roughly 3.4x for MHA, 13x for Mudd,
4.5x for Loom); especially, K~.98 was decisively wrong.

MHA's accepted run uses full remat from zero at `8df888c`; the failed SaveRes
trajectory is excluded. Its final checkpoint/cursor, TB sync and node/queue
absence in UE5a/UC1a were verified. P0, no zone switch. READY lease:
15:25:53-23:28:46 UTC, 8h02m53s; assignment: 15:21:52-23:28:46 UTC. The retained
lease includes numerical diagnosis/restart time. All three used v5p-16 and only
UE5a actively; UC1a was the backup policy. No compiler TPU was owned or released.
Native final evidence and cumulative plots: task directory
`report-all-final-20261130/`, `*-final-verified.json`, `*-final-leases.json`.

The matched clean `LoomFormerMedium` no-DC control subsequently completed
13,500 updates (2026-12-01). Its terminal gap versus legacy V5 is +.00492580;
Loom DC's matched-parent gap is -.01390452 and MHA-reference multiplier 1.07986200.
Matched K is .53977869 versus historical .50942795; the comparison above retains
its original legacy-V5 denominator. The control correction increases Loom's
absolute DC benefit but does not reverse the practical DC-gain ordering.
See [loom_clean_parent_medium.md](loom_clean_parent_medium.md) for exact runtime,
forecast checks, cumulative comparisons, recovery and final evidence.
