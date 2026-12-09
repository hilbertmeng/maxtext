# Medium segment matrix embedding (DME)

## Question and plan

Can token-specific, read-only matrix capacity improve clean LoomFormer without
increasing its dense active parameter budget? This tests capacity outside the
working RAM, independently reweighted by the context at each depth segment.

Runtime worktree `/home/xd/.codex/worktrees/loom-medium-dme/maxtext`, branch
`codex/loom-medium-dme`, formal RUN/class `LoomFormerMediumDME16G6Fused`.
The original `LoomFormerMediumDME16G6` is the paused, six-table timing control.
Main retains the experimental ledger and report; model implementation stays
in this worktree. The branch started from main `ff5c69e2`, including TB
rotation, checkpoint and orchestration
infrastructure; no historical training infrastructure is frozen.

Parent: `LoomFormerMedium` (completed runtime `a78f415a`, 13,500 updates).
Same D1200/L18/N16/d75, RAM32x75, R256, complete QK NoPE75+RoPE18, ordinary
SwiGLU, no QKNorm, no head gate/DC, full remat and tuned Splash/Pallas RAM.
Same original training data, seed9876, optimizer and schedule, T4096,
global128 (per-device16 on eight chips), 13,500 steps = 7,077,888,000 tokens.

Six independent logical ROM tables `[50432,16,75]` serve consecutive
three-layer segments. The optimized formal RUN stores one `[50432,7200]`
parameter and looks it up once before the layer loop; each segment slices
its own table and computes context gates at entry. Storage reuses embedding
FSDP axes and avoids sharding a width75 axis.
Segment0 uses whole-matrix RMSNorm; subsequent segments sigmoid-gate each row
using a context query W_c and independent no-decay, zero-init b_w[16], then
whole-matrix RMSNorm. ROM is never shifted or written. Segment0–4 scan three
ordinary layers each; segment5 scans two plus the existing explicit last layer.

Four layer-specific ROM read ports reuse the RAM bottleneck xr, with their
own normalized keys and parameters. Every q_bar_e starts at zero, including V;
dynamic gates retain the parent's .05 initialization, so the new dynamic
increment is small but nonzero. Preserve parent V/O initialization cloning
and existing c_qk/c_vo amplitudes. Add effective dynamic+static keys before
one packed Q/K/V/O ROM contraction. RAM normalization and low-level Pallas
kernels are unchanged. The high-level wrapper adds ROM increments after the
RAM read; the query increment uses the fused path's 1/sqrt75 scaling and only
the NoPE prefix. Both overwrite and appended RoPE paths have gradient tests.

## Budget

Reproduce with `python3 experiments/bam_llama2_medium/loom_dme_budget.py`.
The formal model parameter shapes are checked independently in the unit suite.

| Item | Parameters |
|---|---:|
| Six lookup tables | 363,110,400 |
| 72 new read ports | 7,522,560 |
| Five context projections + per-slot biases | 450,080 |
| Dense addition before repayment | 7,972,640 = 5.53656 W_Q |
| Ordinary FFN repayment | 7,970,400 |
| Accepted dense residual | +2,240 |
| Full new model | 795,224,868 |

Shrink each ordinary FFN by123: first17 widths2387, final3781. Small FFN1128
is unchanged. The user explicitly accepted the +2240 integer residual rather
than adding irregular connections to force exact equality. Excluding original
lookup and added ROM, dense active count371,593,828 ->371,596,068.

Leading forward FLOPs at T4096: parent949,258,688/token, net addition2,702,784,
or +.28473% including LM head, +.32634% excluding it. Count multiply+add as2;
include strict causal QK93/V75 attention, linear maps, RAM/ROM contractions;
omit pointwise ops, padding, rematerialization, backward and optimizer work.
Lookup is sparse logically; the unchanged Adam implementation still handles
dense table gradients/states and decay. Thus near-equal arithmetic does not
imply equal throughput or memory. The inherited table weights and two Adam moments are FP32: these alone
require4.36GB aggregate (about.545GB/chip with eight-way sharding), before
gradients, temporary BF16 copies and ROM activations.

## Comparison and pre-run prediction

User clarified that the proposed validation-curve request came from Gemini's
draft and does not apply: compare **train loss**, as in earlier experiments.
No validation dataset/probe, no train.py changes; eval_interval0 on the new
class. Direct compare_runs is only `LoomFormerMedium`. Plot cumulative mature
train-loss gap and gain multiplier, with the existing historical MHA reference
only serving as the multiplier denominator. Reference CE lineage matches for
the direct Loom comparison (FP32 CE on both arms).

Pre-run bet: terminal train loss gap **-.025**, expected -.010 to-.050.
Static capacity increases substantially for only~5% ordinary FFN width loss;
the main quality risk is insufficient use of the new read ports. Speed bet
**.63 steps/s**, range .59–.67, vs parent's approximately .717 (~-12% central).
The small FLOPs delta omits gather, ROM traffic and dense optimizer overhead.

Keep generic training health on and internal activation statistics off. Compare
same-step windows; normal group reports every4k, no early-stop review points.
Only the new training TPU belongs to this RUN; compilers are never adopted
for cleanup. Region policy: UE5a primary / UC1a backup.

## Checks and artifacts

Local artifacts: `/data0/xd/bam_diagnostics/loom-medium-dme-20261207/`.
`MaxText/tests/loom_dme_test.py` covers formal parameter shapes, ROM isolation,
one lookup per segment, causal prefixes, zero static ports, context/table
gradients, no-decay bias mask, complete native/Pallas gradients, BF16 parity
and a real two-step optimizer update. Affected-path regressions cover existing
Loom/Pythia models and head gates; summary-writer tests verify TB rotation.
The new branches are confined to Loom, leaving old disabled parameter trees
and existing BAM paths unchanged; these targeted tests match the edited scope.

Startup verified on UC1a `xd-v5p-16-311567-maxtext`, runtime
`8d1d4858c7c99a2ecef0be56488f11979fc60de9`, branch `codex/loom-medium-dme`.
The first UE5a allocation was preempted during installation (4m34s recorded
READY lease, no optimizer step). Regional recovery selected UC1a automatically.
AOT was prepared locally with the verified worker environment; no compiler TPU
was allocated or borrowed. `Loaded compiled function!` and FIRST_STEP were
verified (waiter returned step62, loss7.401224, .550 steps/s). Startup .549–.550
is about-23.3% relative to historical parent's .717 (unpaired timing), below
the .59–.67 speed bet. Keep the original bet for terminal review.

Initial resident memory reported1.66GiB/chip on worker0's four chips (95.74GiB
capacity each); this is **not peak memory**. The formal direct-packed executable has a compiler HBM allocation estimate
of35.93GiB; this is also not a sampled runtime peak. CP200 and its data cursor were verified committed. The original physical RUN
was later paused at committed CP416 for the approved restart; no architectural
quality conclusion is drawn from this short partial run.

AOT/manifest:
`gs://newproject-1-llm_base_models_us-central1/log/compiled_trainsteps/8d1d485/jax081-i0ae3f58-c2b35559/v5p-16/s13500/LoomFormerMediumDME16G6.pickle`
(append `.manifest.json` for the manifest). SHA256
`58dc258e153134fa19bc914d8293a1e987ca30889717394f7b3cf122fcb710b0`.

Report group `loom-medium-dme-20261207`: cadence4000, no review steps, direct
compare_runs only `LoomFormerMedium`; native gain-ratio reference
`BamMHAMediumPropC256TruePile`. The historical MHA has BF16 CE, while both Loom
arms have FP32 CE; direct loss gap is matched, gain multiplier retains that
historical-reference convention and is not a fresh FP32-CE MHA comparison.


## Packed implementation and approved restart

The user requested two physical optimizations after the .55 step/s launch:
pack the ROM gate/up projections, and combine six tables into one physical
parameter. `LoomFormerMediumDME16G6Fused` enables both switches. Each layer
has exactly three reader dot_general operations: gate128, up1024, ROM read;
the normalized effective keys and rowwise RMS operations are packed across
all64 heads. The original already used one packed ROM contraction; it was
its12 separate projections, not four ROM contractions, that were replaced.

One `[50432,7200]` physical lookup before all segment/layer loops supplies
six independent logical feature slices. Context gates and matrix norms remain
at their respective segment entries. Parameter count, FFN widths, scales,
gates, data and training schedule are unchanged. Initial table coordinates are
IID with the same initialization recipe, but packing changes the random draws;
tests map the old parameter values to the packed tree to prove equivalence.

The user explicitly approved restarting if checkpoint conversion was awkward.
Given the small amount of training completed, restart the optimized RUN from
zero and reuse the currently allocated training TPU after its AOT is ready.
Do not spend time migrating the full optimizer checkpoint. Keep the old RUN
running during preparation; preserve its partial checkpoint and timing record.
The physical table change is a parameter-tree change and cannot load the old
checkpoint unchanged.

`loom_dme_fusion_test.py` checks full-model native-reference vs packed/Pallas
loss and all FP32 parameter gradients after the pure table bijection, BF16
agreement, exactly three reader dots, one lookup gather and one backward
scatter-add. Formal shapes retain795,224,868 total parameters. The FSDP=8
metadata audit (`audit_dme_sharding.py`) checks weight and both Adam moments
are `[50432,7200]`, with eight distinct feature shards (not replicated).
The other mesh axes in the printed PartitionSpec have size1 on v5p-16.

Quality bet remains -.025 vs clean Loom. For the optimized implementation,
the new pre-run speed bet is **.70 steps/s**, expected .66–.74, vs measured
unfused .548–.550 and historical parent .717. This predicts recovery of most,
not a guarantee of all, of the420ms gap. Verify actual FIRST_STEP and timing.


## Measured implementation cost and repair

Runtime3a3743bf was slower than the unfused version. Same worker214802bd,
common steps320–399, eight TB timing samples: original median1.817802s vs
first-packed1.893167s (+75.37ms, throughput-3.98%). The20–399 packed windows
remain slow after startup. Its legacy `perf/step_time_seconds` tag contains
rounded steps/s; exact seconds come from TFLOPs/TFLOPs_per_sec, independently
checked against wall timestamps. The.70 speed bet failed.

The completed controlled matrix uses runtime `a2f994cdc477c8a701190022b0af17c83b6b987a`,
one UC1a v5p-8, worker cf458d29, per-device16/global64, T4096,13500-step LR
endpoint, full remat, generic healthON/internalOFF. Rank-up replication is
explicitly true, matching the resolved formal v5p-16 policy. Earlier D6
exploratory profiles used FS4/auto=false; they are not mixed into this table.
Five actual device steps10–14 have >99.8% leaf coverage, checked against all
8 TPU cores. Console speed is the median of the common20–24 window.
The executed HLO buffer assignments estimate26.80GiB HBM for the clean
control and36.40GiB for repaired DME on this v5p-8 (+9.60GiB,35.8%). These
compiler estimates include parameters and temporaries; no runtime peak sampler
was used. The formal v5p-16 estimate is35.93GiB, with different FSDP sharding.

| Configuration | Physical tables | Projection layout | step/s | Device ms/step |
|---|---:|---|---:|---:|
| LoomDMEProfileControl | no DME | clean Loom | .807 | 1209.23 |
| LoomDMEProfileUnfused | 6 | separate | .598 | 1628.40 |
| LoomDMEProfilePorts | 6 | packed, split then concatenate | .579 | 1679.70 |
| LoomDMEProfileTables | 1 | separate | .588 | 1656.62 |
| LoomDMEProfileBoth | 1 | packed, split then concatenate | .571 | 1707.93 |
| LoomDMEProfileDirect | 1 | keep packed outputs | .599 | 1625.55 |

Two independently measured regressions explain the first fusion result:
legacy projection packing adds51.30ms; table packing adds28.22ms. Together
add79.53ms, almost exactly their sum. ROM-reader scope grows232.58->291.89ms
with the legacy packed helper. It splits per-arm gate/up outputs that the
caller immediately re-concatenates, imposing extra layouts and preventing
better fusion. Direct output packing preserves the parameter tree and fixes
this avoidable round trip.

One large lookup also has a real backward penalty. Its scatter fusion takes
47.34ms, versus17.98ms summed across six smaller scatters; associated
all-reduce is essentially unchanged7.871->7.873ms. Forward savings partly
offset that, leaving24.53ms extra in ROM embedding/context scopes. The exact
wide-scatter lowering mechanism is not yet isolated. Fewer scatters or
collective calls therefore did not imply less time.

For the paired legacy/direct intervention, whole device time falls82.38ms
(5.07% device throughput;4.90% console throughput). ROM scopes fall
292.06->205.23ms: forward90.57->56.77, remat76.40->48.76, backward125.09->99.70.
Explicit ROM-copy time falls88.79->63.51ms; the remaining gain is in fused
operations, not all literal copy instructions. Static copy definitions
1360 original /1523 first-packed /1436 direct-packed are supporting graph
evidence, not per-step bandwidth counters. All eight TPU cores agree on the
improvement. Same initial values/data, steps0–25, have maximum loss difference
8.1e-5 and identical valid-token counts.

The repaired combined implementation ties original throughput within~.2%;
it does not eliminate DME's underlying cost. Both are about26% slower than
clean Loom on this paired hardware. The vocabulary AllGather result payload
remains726,220,800 BF16 bytes: six121,036,800-byte results become one result,
not fewer bytes. Both original and merged lookups finish before layer scans,
so the earlier proposed loss of lookup/layer overlap is disproved by HLO.
ROM reads, activation movement, matrix/context normalization, table gradients
and dense Adam remain. The initial claim that three packing changes could
recover the whole~420ms penalty was unsupported.

A possible future timing control is direct-packed projections with six
physical tables: the measured scope deltas suggest~25ms more could be saved,
but that combination is unmeasured. Do not present the estimate as a speedup.
Changing the formal table tree again would require checkpoint conversion;
retain the validated, compatible repair for the in-flight training RUN.

## Formal hot handoff and reproduction

The first compatible handoff of `LoomFormerMediumDME16G6Fused` used
`8e81f50642925cb20b97711c3c36f047188cc883` (same branch/worktree), on retained
v5p-16 `xd-v5p-16-311567-maxtext`. The repair changes no parameters, optimizer,
initialization recipe, FFN width, schedule or low-level Pallas kernel. Prefetch
its AOT while old training continues; preserve the old console/data cursor,
stop old writers, retain their final checkpoint1113, then replay committed
anchor1000 with the saved anchor cursor. New FIRST_STEP is1001.

Same-batch replay1001–1040 has identical valid-token counts. First five loss
differences are below3e-5; across40 updates the mean difference is-4.55e-5,
maximum absolute difference.00203, with both signs rather than a sustained
shift. These are numerical-validation comparisons, not an architecture-quality
claim. The1021–1040 median speeds are.5295 old vs.555 new (+4.82%).
New periodic checkpoint1200 and its commit marker were verified; the RUN
continues under the original13500-step plan and4k report calendar.
The previously paused unfused RUN/checkpoint416 remains a historical timing
control. Quality evaluation continues to13.5k versus clean Loom; no interim
architectural conclusion is entered in exp.py.

Formal AOT (append `.manifest.json`):
`gs://newproject-1-llm_base_models_us-central1/log/compiled_trainsteps/8e81f50/jax081-i0ae3f58-c91425eb/v5p-16/s13500/LoomFormerMediumDME16G6Fused.pickle`.
The wrapper fingerprint c91425eb adds gzip in-flight upload only; GCS stores
raw executable bytes. No compiler TPU was acquired. Same-RUN replay uses the
previously verified handoff pattern, because the generic `hot_switch_run.py`
entrypoint handles distinct RUN names only.

Completed profile manifests on tpu-ag are under
`logs/loom-medium-dme-20261207-profile/profile-matrix-a2f994c-dmematched-20261208m2s{0,1}.tsv`.
All three diagnostic TPUs/queues were verified released; the formal trainer
was retained. The canonical profile runner fix493483f stages each arm's AOT
atomically at its launch, avoiding later-arm downloads before the first arm;
its mocked-cloud two-arm integration test passes. CPU model gates include
FP32/BF16 forward/all-parameter gradients, Adam updates, shapes and resolved
rank-replication checks (four tests,178.8s).

Local diagnostic root: `/data0/xd/bam_diagnostics/loom-medium-dme-20261207`.
Key receipts: `matched-factorial-summary.json`, `matched-direct-comparison.json`,
`matched-all-device-durations.json`, `handoff-overlap-comparison.json`,
`profile-operation.json` and `profile-backup-release.log`. Task scripts
`compare_matched_profiles.py`, `summarize_profile_costs.py`,
`check_profile_devices.py`, static-HLO analysis scripts and the source-commit
specific HLO dumps reproduce the attribution. Large raw traces are under
`gs://newproject-1-llm_base_models_us-central1/log/diagnostics/loom-medium-dme-20261207/physical-profile/a2f994c/dmematched/`;
small analysis receipts are under the sibling `performance-analysis/` prefix.

Operational provenance: an earlier task registry updater temporarily returned
None; restoration preserved queues/checkpoints, but exact endpoints of one
1019s fused lease are unavailable. `registry-repair-provenance.json` records
that limitation. Canonical guard8e8ea0f rejects non-dict updater returns before
atomic replace (100 relevant tests pass). Do not fabricate those timestamps
when closing the final training lease history.

## Optional ROM read fusion

`LoomDMEProfileROMRead` pairs with `LoomDMEProfileDirect` on one v5p-8,
per-device batch16, full remat, rank-up replication enabled, training health
enabled and internal metrics disabled. It reuses the unchanged `loom_pallas.read`
primitive for the segment ROM with `shift=None`, `m_norm=None`. Packed input
projections and all parameter names/shapes remain unchanged. An API-only dummy
standard Q/K coordinate is zero and discarded before attention; it does not
change the effective head width or positional encoding. It adds no parameters.

The primitive FP32 probe has output/gradient relative L2 errors below1.5e-7.
With BF16 inputs the errors are .00369/.00778 because the kernel retains
intermediates in FP32. Whole-model tests cover all parameter gradients, nonzero
static ROM ports, learned gates, and both full-NoPE and overwrite Q/K. The
existing parameter-free ROM/context norms and the separate RAM/ROM key norms
are preserved.

Speed bet before the paired profile: approximately .63 step/s versus .599 for
the direct JAX ROM reader, with a .60-.66 range. This is a lowering optimization,
not a new architecture or a separate training-quality experiment. Its actual
result must determine whether a formal same-RUN hot switch is justified.

The completed same-VM UC1a pair at5f59847 (worker c4985e3f) measured .598
vs .620 step/s, a3.68% improvement. All eight cores agree: device0 median
1625.63 ->1570.59ms (3.50% device speedup), minimum leaf coverage99.78%.
ROM scopes shrink205.23 ->132.32ms: forward56.77 ->33.76, remat48.76 ->24.64,
backward99.70 ->73.91. The complete step saves55.04ms, less than the ROM
scope saving72.91ms because other lowering/scheduling costs also change.
The physical bytes-accessed counter decreases571.11 ->479.16GB/step;
this is the trace counter, not a measured external HBM traffic volume.
The executed HLO buffer assignments reserve36.397GiB for JAX ROM reads
and37.149GiB for the Pallas ROM reader (+0.752GiB), with parameter bytes
unchanged; the increase is temporary heap. These are compiler allocation
estimates for the paired v5p-8/per-device16/full-remat runs, not measured
runtime peaks or v5p-16 memory figures. `rom-compiler-memory.json` records
the trace/HLO hashes and exact byte counts.
The two arms have identical initial state and batch weights over steps0-25;
maximum loss difference is9.7e-5. CPU whole-model learned-port checks yield
FP32 gradient relative L2 below3.7e-7, BF16 .00930, and identical parameter
initialization. The original fusion/budget/Adam tests also pass.

Both traces and logs are durable under the5f59847/dmeromread prefix alongside
the earlier physical profiles. All three new diagnostic resources were
verified absent. `rom-read-comparison.json`, `rom-all-device-durations.json`
and `rom-profile-operation.json` retain the pair and release receipts. This
closed speed diagnosis supported the compatible formal option at e163fe2.


## Formal fused-ROM handoff

Active runtime: `e163fe2fb6072a5d1c88e51fbb3b1a5d516f2504`, same RUN and
v5p-16/311567 in UC1a. Both workers prefetched and CRC-verified the new AOT
while8e81f50 continued training. Old final checkpoint3086 is retained; root
data cursor was pinned to committed checkpoint3000, with the original cursor
backed up. The new worker restored3000 and its actual FIRST_STEP was3001.

The same-state/batch3001-3040 replay has mean loss difference+4.375e-6,
maximum absolute difference9.4e-5, first-five maximum2.7e-5, and equal valid
token weights at every step. Stable3021-3040 median throughput improves
.554 ->.572 step/s (+3.25%), consistent with the smaller-topology profile.
New periodic checkpoint3200 and its data cursor are committed and verified.
These receipts validate the implementation transition; architecture-quality
reports still use the clean Loom parent and the original4k calendar.

AOT (append `.manifest.json`):
`gs://newproject-1-llm_base_models_us-central1/log/compiled_trainsteps/e163fe2/jax081-i0ae3f58-c91425eb/v5p-16/s13500/LoomFormerMediumDME16G6Fused.pickle`.
Local replay/cursor/ownership receipts: `rom-handoff-receipts/`,
`rom-handoff-overlap-comparison.json`, `rom-handoff-final-verification.json`,
`rom-post-switch-cursor.json` under the task root. The reusable parser is
`experiments/bam_llama2_medium/compare_train_replay.py OLD.log NEW.log
--anchor 3000 --count 40 --output RESULT.json`. It rejects missing post-anchor
steps, an incorrect first resumed step and mismatched batch token weights.

## G3 capacity/segment-sharing experiment

Class/RUN `LoomFormerMediumDME16G3Fused` derives from the current fused G6
implementation in the same worktree. Each logical bank now serves six layers
instead of three; the final segment scans five layers plus the explicit last
layer. This jointly reduces lookup capacity and depth-specific banks; it does
not isolate sparse parameter count from the degree of depth sharing.

Sparse addition181,555,200 is exactly half G6. Ports still add7,522,560 dense
parameters, while context projections/biases fall450,080 ->180,032. Repay the
270,048 saved dense parameters with FFN_x2387 ->2391 in the first17 layers,
last3781 ->3788: +270,000 parameters. Dense active371,596,020 is48 below G6;
full total613,669,620, versus795,224,868 for G6. The clean-parent residual is
+2192, consistent with the already accepted G6 integer residual+2240.
Reproduce: `python3 experiments/bam_llama2_medium/loom_dme_budget.py --groups 3
--ordinary-width 2391 --last-width 3788`. Leading added forward FLOPs are
2,695,584/token (+.2840% vs clean), essentially unchanged from G6.

No new Pallas kernel adaptation is needed: each ROM read still receives16x75,
with the same heads/ports. Group selection and the smaller packed lookup table
are outside that primitive. FP32/BF16 multi-segment full-gradient checks and
formal18-layer parameter/scan/WD checks gate launch. Training remains T4096,
global128/per-device16,13,500 steps, seed9876, full remat, tuned Splash,
training health enabled/internal metrics disabled, no validation or early stop.
Source audit against main7ad5da26 finds no divergence in train/max_utils,
checkpointing, compilation or optimizer infrastructure.

Pre-run bet: G3 retains85% of the DME improvement (range70%-100%), with terminal
loss approximately+.005 vs G6 (range0 to+.012). Throughput bet .60 step/s
(range .585-.62), compared with G6's measured ~.572. These bets are preserved
for final review rather than rewritten after intermediate reports.

Direct baselines are G6 and clean Loom. In addition to ordinary MHA-reference
multipliers, record ROM benefit retention = (L_clean-L_G3)/(L_clean-L_G6),
using native gain-ratio support with clean Loom as the explicitly named
reference. This special retention metric is distinguished from ordinary
MHA-reference gain multipliers. Report cadence4k, no reviews/early stopping.
New RUN region policy: UE5a primary/UC1a backup, leaving the older RUN's
scoped EW4b exception unchanged.

G3 launch verification: runtime6fb21a74ddaa19032d0d5ad024f70691d4dcc33a,
UC1a v5p-16 `xd-v5p-16-dme16g3-1209-maxtext`, actual FIRST_STEP0. The
sealed AOT909ad55d0c105598 was loaded; stable20-59 median .5905 step/s,
+3.23% vs G6's validated .572 (unpaired, same topology/batch/health).
Dense budget/scan checks and summary rotation tests pass. Full native-vs-fused
FP32 gradient relative L2 is5.80e-7. For BF16, isolate the ROM operation with
the same Pallas RAM backend:1.810% <the unchanged2% threshold. The initial
all-native-vs-all-Pallas six-layer comparison had2.514% cumulative error;
that failed receipt is retained rather than erased. Validation-only oracle
fix9389e2bb changes no product/config/kernel file from runtime6fb21a7.
Receipts: `g3-cpu-gate-provenance.json`, `g3-startup-verification.json` and
`g3-first-step.log`. Report group `loom-medium-dme-g3-20261209` has a separate
4k calendar/no reviews; both groups share one native monitoring watcher.


## G6 completed result

The fused G6 RUN completed 13,500 steps at2026-12-08 17:37:11 UTC.
Final checkpoint 13500 and its data cursor match the root cursor (seed 9876,
global batch 128, two infeed hosts). TensorBoard reports SYNC_OK; all six
node/queued-resource checks across UE5a/UC1a/EW4b are empty. G3 continues
on its separate TPU and is not affected by this closeout.

Native common five windows 12.6k-13.4k yield train loss 2.21425432,
gap -.03445024 vs clean Loom, and MHA-reference gain 1.19790412. The 4k gap
was -.04075; the 8k gap -.0379302. Absolute advantage gradually narrows while
the gain multiplier holds around 1.19 from 8k onward. The pre-run terminal
gap bet -.025 was conservative. This is training-loss evidence at the
confirmed 7B-token budget, not a held-out generalization measurement.

The measured architecture cost remains +363.11M sparse parameters, +2240
dense-active parameters, and a leading forward-FLOP estimate +0.28473%.
Formal validated throughput is ~.572 step/s versus the historical clean
parent's .717 (-20.2%, unpaired). The small forward-FLOP increase does not
imply small optimizer, communication, or lookup-backward cost. The original
throughput bets failed; the matched performance diagnosis above identifies
the actual costs and the limited 3.68% ROM-kernel improvement. G3 now tests
benefit retention with half the ROM capacity and longer segment reuse.

Final native report/plot, CP/cursors, lease report and TB receipts are in
`/data0/xd/bam_diagnostics/loom-medium-dme-20261207/`. The figure is
`figures/dme-g6-final-20261208-173917-276465.png`. The main registry records
seven training preemptions/eight READY leases; two additional observed
preparation-only allocations are distinguished in the regional history.
The first 1019s lease has unknown endpoint timestamps after registry repair;
no exact endpoints are inferred.


## G3 completed result

`LoomFormerMediumDME16G3Fused` completed 13,500 steps with a clean exit.
Resource closeout finished at 2026-12-09 10:24:20 UTC. Final checkpoint
13500 and the root cursor agree; TB reports SYNC_OK; node/queued-resource
pairs are absent in both configured regions. The six other DME RUNs and
the user's retained FLEX compiler are unaffected.

At the common 12.6k–13.4k five windows, G3 train loss is 2.22957828,
gap +.01532396 vs G6 and −.01912628 vs clean Loom. The normal MHA-reference
gain is 1.10988700; ROM benefit retention, with clean Loom explicitly as
reference, is .55465586. The G6 gap stabilizes near +.015 from about 3k
onward. Retention falls from .6335 at 4k to .5764 at 8k and .5547 final;
this is not continued widening of the absolute G6 gap. Both terminal bets
(.85 retention and +.005 loss gap, range 0..+.012) were too optimistic.
G3 retains a stable positive benefit at half the ROM parameters, but is
not an almost lossless budget reduction.

The intervention combines half the sparse capacity (181,555,200 vs
363,110,400) and longer per-bank depth reuse (six vs three layers). It
does not isolate one mechanism. Dense-active counts differ by only 48,
after MLP repayment. Startup .5905 step/s is +3.23% vs G6's .572 on matched
topology/batch/health, but separate leases; the late G3 lease runs around
.585. The .60 [.585, .62] speed bet is consistent with the measurements.

Native resource history has 9 preemptions and 10 fully timestamped READY
leases. Total observed READY time is 7h15m16s; the end-to-end assignment
span is 18h50m16s. READY time includes installation/restore overhead;
useful training time was not measured separately. Assignment stints include
queueing and must not be read as continuous training. The 03:14 UTC UE5a
reclaim was shared with four other RUNs, not five independent region events.
Full native lease history: `g3-final-lease-report.txt` under the diagnostic
root. Plots: `plot-g3-final-retention.json` and `plot-g3-final-common.json`.
Final report, delivery ack, checkpoint/cursors, TB and teardown proofs are
under `/data0/xd/bam_diagnostics/loom-medium-dme-20261207/`.
