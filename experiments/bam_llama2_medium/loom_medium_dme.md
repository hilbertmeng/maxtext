# Medium segment matrix embedding (DME)

## Question and plan

Can token-specific, read-only matrix capacity improve clean LoomFormer without
increasing its dense active parameter budget? This tests capacity outside the
working RAM, independently reweighted by the context at each depth segment.

Runtime worktree `/home/xd/.codex/worktrees/loom-medium-dme/maxtext`, branch
`codex/loom-medium-dme`, RUN/class `LoomFormerMediumDME16G6`. Main retains only
the experimental ledger until this implementation is validated. Base is current
main `ff5c69e2`, including the current TB rotation, checkpoint and orchestration
infrastructure; no historical training infrastructure is frozen.

Parent: `LoomFormerMedium` (completed runtime `a78f415a`, 13,500 updates).
Same D1200/L18/N16/d75, RAM32x75, R256, complete QK NoPE75+RoPE18, ordinary
SwiGLU, no QKNorm, no head gate/DC, full remat and tuned Splash/Pallas RAM.
Same original training data, seed9876, optimizer and schedule, T4096,
global128 (per-device16 on eight chips), 13,500 steps = 7,077,888,000 tokens.

Six independent ROM tables, each logical `[50432,16,75]`, are looked up once
on entry to each consecutive three-layer segment. Physical `[50432,1200]`
storage reuses embedding FSDP axes and avoids sharding a width75 axis.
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
capacity each); this is **not peak memory**. Final compiled-memory analysis
will report the temporary buffer estimate. CP200 and its data cursor were verified committed. The original physical RUN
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


## Packed startup and performance investigation

Packed runtime `3a3743bf2d6e1b0aa2cc5a3a60d2c0b1e5d21f9f` loaded its AOT
and started from0 on the retained UC1a v5p-16 (no new TPU allocation at
handoff). Same-VM steady console observations: old336–399 median .550 step/s,
mean1820.465ms; packed20–99 median .529, mean1893.085ms. Thus the .70 speed
prediction failed, and the proposed fusion did not eliminate the420ms gap.
These are successive training windows, not same-checkpoint value replay;
functional/gradient equivalence is established by the mapped CPU tests.

Actual packed CP447 `_sharding` metadata confirms feature-FSDP8 for the table
and both Adam moments. Offline optimized v5p-16 HLO independently confirms
packed projections and lookup. Logical vocabulary AllGather payload is the
same726,220,800 BF16 bytes globally: six121,036,800-byte operations become
one726,220,800-byte operation. Async collective fragments are multiple IR
representations of the same transfer, not additional complete transfers.
The changes reduce calls, not total table bytes. The loss of overlap caused
by taking all depth segments at entry is a hypothesis to test, not a measured
attribution. Optimized compiler memory reports35.53GiB original and35.94GiB
packed; these are compiler allocation reports, not first-step resident usage.

A matched physical-factorial profile is prepared at runtime `d6f0b71d`:
`LoomDMEProfileUnfused`, `LoomDMEProfilePorts`, `LoomDMEProfileTables`,
`LoomDMEProfileBoth`, plus clean `LoomFormerMedium` control. All arms use one
v5p-8, per-device16 (global64), T4096, full remat, generic healthON/internalOFF,
and real TruePile4096 data. The canonical `xd_tpu_scripts/run_profile_matrix.sh`
forwards the explicit DATASET_PATH; do not use its legacy2048 default.
No task-specific smoke wrapper is needed. Five AOTs were compiled locally;
profile loops retain the13500 LR endpoint and stop at45 after trace10–14.

Owned diagnostic races: `xd-v5p-8-dme-phys-1207-uc` (UC1a), `...-ue` (UE5a),
`...-ew` (EW4b, temporary short-profile fallback only). All cases must run on
one VM/zone; repeat the entire matrix after a cross-zone failure. EW4b does
not enter formal-training recovery defaults. The profile controller records
allocation, first verified trace and cleanup in `profile-operation.json`.
Formal training remains owned by the separate registry/group controller.

## Why the first packed version regressed

Same-VM timing is a real steady regression: old336–399 median.550 step/s,
packed20–99 median.529, with matched batch/remat/health settings. A lower
number of source projections does not establish their contribution to total
step time. The prediction of recovering almost the entire DME penalty was
unsupported: ROM contraction, vocabulary payload, dense Adam updates on the
additional363M parameters and read activation traffic remain in both versions.
Those shared costs explain the overly optimistic speed prediction; they do
**not** explain the additional packed-vs-original regression.

The optimized HLO confirms fewer convolution definitions984->606, but more
copy definitions1360->1523, and a compiler allocation increase35.53->35.94GiB.
These are static graph definitions/allocation reports, not kernel timings or
per-step traffic. All computations in these dumps are reachable. New backward
split/reshape copies of `[16,4096,16,16]` and `[16,4096,256]` occur in the ROM
projection path. The generic `_fused_x_projections` returned split per-arm
activations, which `dme_reads` immediately concatenated again. This unnecessary
round trip is a concrete candidate for avoidable layout work. Direct packed
projection now keeps gate/up outputs packed and adds a packed bias once;
parameter shapes and the mathematical model are unchanged. Validate complete
FP32/BF16 gradients and inspect its compiled layout before accepting a speedup.

The earlier suggestion that a single lookup lost overlap with layer execution
is **not supported by the actual forward schedule**. In the original HLO,
all six vocabulary lookups finish before the first layer scan (schedule
positions2637–2754 vs first scan2807); the packed lookup likewise precedes
its first scan. Therefore do not attribute the slowdown to sequential
per-segment lookup overlap that the compiler was not actually executing.
There may still be differences within embedding/gradient/optimizer scheduling,
which require measured traces rather than source-order inference.

Reproduce the static evidence using `analyze_copy_regression.py`,
`analyze_entry_schedule.py` and `analyze_reachable_hlo.py` in the diagnostic
artifact directory. The five-arm physical-factorial profile remains queued;
it is needed to separate projection packing from table packing and to assign
milliseconds to the remaining costs. No measured attribution is claimed yet.

Direct-packed candidate `8e81f506` passes the three existing packing tests
(formal parameter budget, FP32/BF16 complete-model gradients and Adam state
updates,119.3s). Its optimized graph removes the56 targeted reverse split/
reshape copy definitions; overall copies1523->1436. Compiler allocation is
38,583,692,664 bytes, essentially unchanged from38,586,492,280; the summed
logical sizes of static copy definitions do not fall. Therefore the source
simplification is validated, but its speed benefit remains unmeasured.

The eight ROM gate projections account for5,529,600 forward FLOPs/token
(about.6% of total); all gate+address projections account for14,966,784
(about1.6%). Original address projections are already256x256, so128-wide
output alignment was not missing there. These facts constrain the plausibility
of recovering the entire~420ms penalty just through projection packing.

Candidate v5p-16 and paired-profile v5p-8 AOTs are ready under
`8e81f50/jax081-i0ae3f58-c91425eb`; the new compiler-wrapper fingerprint only
adds lossless gzip upload transport (GCS stores the original executable bytes).
The existing five-arm D6 matrix keeps its explicit old AOT URIs. A sixth arm,
`LoomDMEProfileBoth` at8e81f506, runs on the same VM/zone immediately afterward.
Bet: candidate throughput/first-packed throughput1.02. Formal training remains
at3a3743bf until measured evidence supports a handoff. Full analysis and
counts are in diagnostic `performance-diagnosis.json`.

Later same-worker timing confirms the regression is not startup warmup. Using
only event files from worker identity214802bd, common steps320–399 (eight
10-step samples) have median1.817802s original vs1.893167s first-packed:
+75.37ms/step, throughput-.03981. Wall-time slopes independently give.54882
vs.52583 step/s. First-packed200–399 remains near.52827 step/s instead of
recovering toward the original. Saved `paired-timing-tb-summary.json` records
exact windows and event files. This runtime's legacy `perf/step_time_seconds`
actually stores rounded steps/s; exact seconds were reconstructed from
`perf/per_device_tflops / perf/per_device_tflops_per_sec`, then checked against
TB wall timestamps. Preserve these units when reusing the data.

The first physical attempt retained complete clean-control and unfused traces on
worker0b14dafe, then lost its spot VM during the ports arm. Both complete traces
resolve rank-up replication to false (FS4); formal v5p-16 resolves it to true
(FS8). Their internal DME-overhead comparison is valid, but they do not isolate
the formal first-packed regression. Corrected profile classes force the formal
replication policy. Run legacy Both vs Direct first, then Unfused/Ports/Tables/
Control on the same VM. No formal model/parameter change is made by these controls.
CPU gate: four tests including complete FP32/BF16 gradients for both layouts,
Adam state updates and resolved replication-policy checks pass (178.8s).
The retained raw traces have >99.8% exclusive-step coverage: parent1217ms,
unfused1637ms; estimated leaf operand/result traffic314GB vs619GB per core/step.
These are profiler estimates rather than physical HBM counters. Same-policy
legacy/direct measurements remain required before switching formal training.

Raw physical attribution, exploratory matched FS4/unreplicated pair (five
steps, all eight TPU-core medians agree within1.4ms): DME adds418.17ms of
covered leaf time. ROM-reader scopes account for234.53ms, embedding/context
46.71ms, attention-input integration/layout48.76ms, explicit other copies
12.96ms; remaining mixed scopes+80.89ms are deliberately unassigned.
Splash+0.31ms, RAM Pallas+0.30ms, FFN-3.94ms. The attention-transpose scope
contains fused additions/concatenations as well as layout work, so its49ms
must not be represented as pure transpose cost. ROM-contraction forward
scope alone contains29.37ms of copies plus11.60ms of fused computation;
remat has15.15ms copies plus11.59ms fused computation in the scanned body.
This directly identifies activation layout/materialization as a substantial
optimization target; extra vocabulary Adam work is not established as the
main culprit. The original three-packing proposal removes neither the ROM
read itself nor its output tensor, and cannot guarantee eliminating420ms.
Reproduction: `summarize_profile_costs.py`, `check_profile_devices.py` and
raw-trace summaries in the task diagnostic directory. The first-packed
regression still needs its own same-policy legacy/direct physical comparison.
