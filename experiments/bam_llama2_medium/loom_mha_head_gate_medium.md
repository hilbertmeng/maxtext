# Context-output head gate on clean LoomFormer Medium

Implementation on main `refactor-bam`, `/home/xd/projects/maxtext`.
Configuration: `LoomFormerMediumMHAHeadGate`; direct control: completed
`LoomFormerMedium` (`a78f415`, not the RoPE-overwrite ablation).
Formal training was authorized on 2026-12-07 and launched at runtime
`51d15559b3051ecf7ea686ccb16ba543c2cb63a8`. Owned training TPU:
`xd-v5p-16-311565-maxtext`, initially allocated in UC1a after UE5a primary
queueing; recovery policy remains UE5a primary / UC1a backup. No compiler TPU
was borrowed or allocated. Monitoring group: `loom-mha-head-gate-medium-20261207`.

## Definition and research question

For the already normalized attention input h = Norm(x), add W_head_gate[D,N]:

    g = sigmoid(h @ W_head_gate)                 # [B,T,N]
    c = g[...,None] * ContextAttention(Q,K,V) + localO
    dx = W_o(c)

Every token and layer gets an independent gate value for each head. The same
scalar broadcasts over that head's 75 output coordinates. localO, Q/K/V reads,
M-shift, M pre-norm, c_qk/c_vo and the strict self-excluding causal mask remain
unchanged. Both vector projection and attention M-write content use c. The
latter still passes through its existing per-head content RMSNorm: suppressing
the context component changes its direction relative to localO; it does not
simply halve the normalized M-write strength. There is no extra input norm.

The new gate is query-token dependent, whereas the V read gates apply at each
source token before aggregation. These cannot generally absorb one another.
The earlier localO-gate-based reverse inhibition couples the two routes;
this experiment instead lets context learn its own independent selection.
The hypothesis is that forced softmax mass need not always become a useful
vector update, even when the individual memory reads are already gated.

## Initialization and sources

The official Gated Attention reference packs additional gate columns into q_proj,
then multiplies SDPA output by sigmoid(gate_score) before o_proj. It does not
special-case the gate to zero weights or a large positive opening bias. All
linear weights use normal(0, initializer_range); the public Qwen example's
initializer_range is .02, and any linear bias is zero. This public example does
not establish every initialization used in the paper's training experiments.

Sources checked on 2026-12-07:
- https://github.com/qiuzh20/gated_attention/blob/main/modeling_qwen3.py
  (`Qwen3Attention`, output gate, and `Qwen3PreTrainedModel._init_weights`).
- https://github.com/qiuzh20/gated_attention/blob/main/configuration_qwen3.py
  (initializer_range default .02).
- https://arxiv.org/html/2505.06708v1 (query-dependent SDPA output gating).

Our adaptation follows the ordinary-random-linear initialization policy but
uses the Loom backbone's existing loom_init_std=.006 and no bias. Thus expected
opening is .5, with token/head variation from the first forward. For unit-RMS
h at D=1200, the approximate initial gate-logit standard deviation is
sqrt(1200)*.006=.208; sigmoid is near its maximum learning slope. This is a
Loom-specific scale choice, not a claim that the reference initializes at .006.
No doubled sigmoid, identity compensation or .99 opening is added.

## Parameters and kernel boundary

Each layer adds 1200*16=19200 parameters (.01333 W_Q), or 345600 over 18 layers.
The total is matched exactly to the clean parent's 432112228 parameters:

    17*(2510-2505)*3*1200 + (3904-3893)*3*1200 = 345600

Ordinary MLP width is 2505 for the scanned 17 layers and 3893 in the explicit
last layer; small MLP width remains 1128. This uses existing uniform-scan/final
width settings. There is no per-layer-width mechanism. The actual full-size
parameter-tree test verifies the arithmetic, not just this symbolic count.

No low-level Pallas read/write or Splash changes are required. The gate is
outside those kernels. In the fused high-level wrapper, W_head_gate is added
to the existing packed input projection, and the elementwise multiply occurs
between attention return and localO addition. The existing write kernel then
receives the mixed content as usual. JAX differentiates the gate and both of
its downstream uses. The native LoomPythia path uses the same optional helper,
so the shared wrapper does not create a backbone-dependent semantic mismatch.

The option loom_mha_head_gate defaults to False in base.yml, LoomConfig and
LoomArchitecture. Historical classes create no gate parameters and retain
exactly their old addition. The candidate keeps Pallas reads/writes, tuned
Splash 1024/1024/512 plus fused backward, full remat, no QKNorm, 75+18 Q/K,
T4096/global128 and the parent's 13500-step schedule.

## Validation

Targeted CPU checks use the tpu-diagnostics pinned CPU environment. They cover
context-only gating (including closed gates and zero-history context), gate
logit gradients, the full-size matched budget and runtime flags, nonzero .006
initialization, and complete native/Pallas-interpreted model gradients for
both LoomFormer and LoomPythia. This is CPU interpretation of the actual
packed read/write kernels; it is not a hardware speed measurement. All four
tests passed in 83.6 seconds, including full-size budget checks and both
backbones' complete parameter gradients. The initial formal throughput check
is recorded below and is separate from those CPU checks.


## Launch verification and pre-run prediction

The confirmed parent budget is retained: 13,500 updates, T4096 TruePile4097
records, global batch 128 (per-device 16 on eight v5p-16 chips), and the same
13,500-update LR endpoint. Parameter count remains 432112228. Native Medium
loss windows retain a 200-step stride; public reports use fixed 4k milestones
with no performance stopping reviews. Direct loss baseline is clean Loom;
The initial three-way gain prediction uses candidate / LoomFormerMedium /
BamMHAMediumPropC256TruePile. With the added matched MHA arm, routine figures
show each model against its own parent and the paired multiplier below.
Cumulative figures begin at 600.

Pre-run terminal gain-multiplier bet: 1.02, range .99--1.05. Throughput prior:
parity to 2% slower. Independent query-token selection after aggregation is
expected to help modestly; the existing source-token read gates and normalized
write content may limit extra benefit. These predictions are not observations.

The main source was current at 51d15559, including the complete rotating-writer
path (period 500, begin_step before scalars), checkpoint handling and existing
preemption fixes. The task's clean detached compiler-only clone is
`/data0/xd/bam_diagnostics/loom-mha-head-gate-20261207/source`; implementation
remains on main. The CPU compiler exactly matches the verified installed worker
environment (JAX/jaxlib 0.8.1, libtpu 0.0.30 plus recorded library SHA and all pinned
dependencies). Local and deployed orchestration/installer hashes matched.

Canonical verified AOT/manifest:
`gs://newproject-1-llm_base_models_us-central1/log/compiled_trainsteps/51d1555/jax081-i0ae3f58-c2b35559/v5p-16/s13500/LoomFormerMediumMHAHeadGate.pickle`.
Executable SHA256:
`edf0f56290fc997b9b4dd4f96edd9609eb01cddb7ce90c1a74baa8d294c7f645`.
Both workers loaded the exact AOT/runtime and reached step 103. Their actual
configuration confirms the new gate, ordinary/small/final widths 2505/1128/3893,
Pallas read/write, tuned Splash, full remat, no QKNorm, default full NoPE,
global batch 128, generic health ON/internal OFF, and TB rotation 500.

Startup harmonic throughput over steps 20--99: .71230/.71227 step/s, averaging
.71228, versus the clean parent's recorded .71697 (-.65%, unpaired). This is
within the throughput prior; it is not a paired speed benchmark. Checkpoint 200
has both commit markers and a matching cursor (seed 9876/global128/two infeed
hosts, UC1a TruePile4096 replica). Model weights and optimizer are initialized
from scratch; no parent checkpoint is loaded.

Readiness/config/AOT/worker/cursor receipts and monitoring helpers are retained
under `/data0/xd/bam_diagnostics/loom-mha-head-gate-20261207/`.
Interim training reports stay in registry/figures; exp.py gets no interim
scientific conclusions before closeout.


## Paired plain-MHA gate control

The user additionally authorized `MHAMediumPropHeadGateTruePile`, runtime
`3425074be580800aa1356f41bc807a42204938db`, on owned v5p-16
`xd-v5p-16-311566-maxtext`. It uses the retained standard Attention path with
no matrix stream (`bam_enabled=False`), preserving the historical
`BamMHAMediumPropC256TruePile` control's 74 rotary coordinates plus one leading
NoPE coordinate, self-attention mask, .006 initialization and no QKNorm.
Its independent gate has the same [D,N] shape, .006 normal initialization,
no bias and post-aggregation/pre-W_O position as the Loom arm. Tuned Pallas
Splash and full remat are enabled; no low-level kernel changes are needed.

The new gate adds 345600 parameters. Uniform ordinary MLP width 3200 -> 3195
repays 324000, leaving +21600 (+.0050%) versus the parent's 432121200 parameters.
The actual model count is 432142800. This is the nearest uniform integer width;
no new per-layer-width or scan mechanism is introduced merely to erase that
small rounding residual. T4096, global batch 128, the 13500-update schedule and
other training hyperparameters match the direct MHA parent. The updated
attention kernel versus historical C256 follows the user's established tuned
Splash policy; a historical speed delta cannot isolate gate cost.

Primary paired metric, with all four losses using exactly the same updates:

    K = (L_MHA+gate - L_Loom+gate) / (L_MHA - L_Loom)

K>1 means the gate expands Loom's advantage, i.e. it helps Loom more than MHA
in absolute loss. A larger own-parent Loom gain alone does not establish that.
The pre-run paired bet is .99, range .96--1.03: both may benefit, but plain MHA
lacks the existing selective value-read/local-bypass structure and may benefit
slightly more. This is separate from the original Loom-only 1.02 gain prior.

Both RUNs belong to `loom-mha-head-gate-medium-20261207`, with Loom as the clock,
fixed 4k reports and no performance stopping. Late MHA progress does not block
Loom's calendar. Figures overlay the two own-parent loss-gap curves, with the
native four-RUN K sequence in the other panel; no custom gain arithmetic is
added. Registry `--paired-gain-ratio` is the calculation authority. The group
stores scientific parents separately from report membership.

Three targeted MHA tests passed (formal parameter count, analytic gate/weight
gradients and full-model forward/backward with the gate enabled/disabled).
All 11 retained BAM regression checks also passed; the five rotating-writer
checks are unchanged and already passed in this task. The exact CPU-compiled
v5p-16/s13500 executable and manifest were verified before requesting training:
`gs://newproject-1-llm_base_models_us-central1/log/compiled_trainsteps/3425074/jax081-i0ae3f58-c2b35559/v5p-16/s13500/MHAMediumPropHeadGateTruePile.pickle`.
Executable SHA256:
`f02b76e8b3d4cf163cf6c04b0a599d44186614f38e32d7bfd8a9ccedd7ba53b0`.

The MHA RUN allocated UC1a after primary UE5a queueing. Both workers loaded
this AOT/runtime and reached step 113. Startup harmonic speed over steps 20--99
is .78510/.78517 step/s (mean .78514), versus historical MHA ~.714; the roughly
10% difference is kernel-unmatched. Actual configuration confirms the gate,
width 3195, no QKNorm, full remat, tuned Splash, global batch 128, generic health ON and
internal activations OFF. CP200 has both commit markers and a matching
seed 9876/global128/two-host TruePile cursor. Recovery retains UE5a primary and
UC1a backup. MHA-specific proofs and AOT/launch state are retained under
`/data0/xd/bam_diagnostics/mha-head-gate-20261207/`.


## Historical MHA comparison caveat and prepared matched control

The 2026-12-07 audit found an effective loss-path difference that equal config
values did not expose. Historical MHA runtime0d31a3d ignored
`cast_logits_to_fp32=True` in `OutputHead.project_logits`, passing BF16 logits
to CE. Commit2826e91b (2026-11-03) restored the cast; gated MHA runtime3425074
therefore uses FP32 CE. Clean Loom parenta78f415 already contains this fix,
so the Loom gate/no-gate pair remains numerically matched.

The gated MHA versus historical MHA loss gap includes the gate, effective CE
precision restoration and the tuned Splash replacement of C256. The four-RUN
K series is descriptive of those combined recipes, not a causal gate interaction.
Earlier interim interpretations that treated it as isolated gate benefit are
withdrawn. FP32 small-model parity cannot detect an old BF16 CE path difference;
the BF16 probe also changed the attention kernel and CE together.

`MHAMediumPropSplashFP32CETruePile` prepares the ungated current-runtime control:
MLP3200,432121200 parameters, tuned Splash/full remat, FP32 CE, no QKNorm;
T4096/global128/13500 schedule retained. It has not been submitted for training.
A read-only numerical probe separately crosses C256/Splash with BF16/FP32 CE
on an identical trained checkpoint and a fixed32-sequence real-Pile cohort.
The probe uses formal width/head/layer/sequence geometry at batch1 on a v6e;
it does not claim to reproduce the distributed training trajectory.
