# Context-output head gate on clean LoomFormer Medium

Implementation on main `refactor-bam`, `/home/xd/projects/maxtext`.
Configuration: `LoomFormerMediumMHAHeadGate`; direct control: completed
`LoomFormerMedium` (`a78f415`, not the RoPE-overwrite ablation).
This change has not been compiled for a training TPU or launched.
No TPU, compiler, remote RUN or monitoring group is owned by this task.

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
T4096/global128 and the parent's 13500-step schedule. Training is not started.

## Validation

Targeted CPU checks use the tpu-diagnostics pinned CPU environment. They cover
context-only gating (including closed gates and zero-history context), gate
logit gradients, the full-size matched budget and runtime flags, nonzero .006
initialization, and complete native/Pallas-interpreted model gradients for
both LoomFormer and LoomPythia. This is CPU interpretation of the actual
packed read/write kernels; it is not a hardware speed measurement. All four
tests passed in 83.6 seconds, including full-size budget checks and both
backbones' complete parameter gradients. No hardware throughput claim is made.
