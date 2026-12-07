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

Runtime commit, TPU, manifest, FIRST_STEP, observed speed/memory and final
results will be recorded after those events are verified.
