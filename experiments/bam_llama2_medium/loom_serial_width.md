# Serial H memory FFN capacity

Parent LoomFormerMediumRoPEOverwriteSerialFFNM (9d5e482) and MHA reference
BamMHAMediumPropC256TruePile. Five TruePile 4096 runs, 13,500 steps each.
Main snapshot bfc9a12f includes the serial parent and current training infrastructure.
Branch codex/loom-serial-width, worktree /home/xd/.codex/worktrees/loom-serial-width/maxtext, runtime 3f4085c.
Each body FFN_m reads the updated residual after its own RMSNorm. The same
activation supplies the address and write gate. Attention write normalization,
raw FFN_m content, the fixed embedding divisor, Pallas and tuned Splash stay on
the parent recipe. The final layer has FFN_x width 3904 and no memory write.

| RUN | v5p-16 ID | FFN_x | FFN_m content | Predicted gap |
|---|---|---:|---|---:|
| LoomFormerMediumRoPEOverwriteSerialFFNMLinear | xd-v5p-16-swlinear-1222-maxtext | 3238 | 1200 linear | +.006 |
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearGELU | xd-v5p-16-swgelu-1222-maxtext | 3238 | 1200 linear then GELU | +.004 |
| LoomFormerMediumRoPEOverwriteSerialFFNMRatio3to1 | xd-v5p-16-swr3-1222-maxtext | 2824 | 814 SwiGLU | -.001 |
| LoomFormerMediumRoPEOverwriteSerialFFNMRatio4to1 | xd-v5p-16-swr4-1222-maxtext | 3012 | 626 SwiGLU | +.001 |
| LoomFormerMediumRoPEOverwriteSerialFFNMGELU | xd-v5p-16-swffgelu-1222-maxtext | 2886 | 1128 GELU then output projection | +.002 |

Every run has 432,132,628 parameters. For each of 17 write layers the
branch ratio counts 458,000 address and gate parameters. FFN_x width is
3638 minus equivalent SwiGLU width for FFN_m. The two single projections
use 400 equivalent channels each, the two-matrix GELU uses 752 (3.282:1).
Pre-run speed prior .70 to .74 steps/s. Formal parameter trees, reduced
model native vs interpreted Pallas loss and full gradients, summary writer
regression and sealed runtime checks passed. Registry group loom-serial-width-1222.

A single-layer synthetic input probe at model width with common seed 0
found the initial FFN_m write RMS relative to H was 46.39x linear, 23.91x
linear then GELU, .81x and .69x for 3:1 and 4:1, and 5.08x for two-matrix
GELU. This is a mechanism check, not a training observation. Extra evidence
and probe code in /data0/xd/bam_diagnostics/loom-serial-width-1222.

The two follow-ups in the same registry group run ec213d6 on the same branch:
LoomFormerMediumRoPEOverwriteSerialFFNMLinearWriteNorm (xd-v5p-16-swln-1222-maxtext)
and LoomFormerMediumRoPEOverwriteSerialFFNMLinearGELUWriteNorm (xd-v5p-16-swgn-1222-maxtext).
Both use parameter-free per-head content RMSNorm immediately before FFN_m
writes. For GELU the normalization follows the activation. Embedding still uses
H's fixed divisor. The Pallas kernel normalizes content internally and the native
reference explicitly normalizes its last dimension. The prior against the matching
raw paths was a faster start then final deficits +.001 and +.002 respectively,
and within 1% throughput. Both compare to serial H as well.

## Delta-only content

LoomFormerMediumRoPEOverwriteSerialFFNMDeltaContent uses cfe761b on the
same branch (xd-v5p-16-swdelta-1222-maxtext). The 2:1 serial H control,
not a width variant, supplies the matched loss and speed reference. The
content branch consumes ln_m(df_x). Address and gate consume ln_m(x_out)
with the same RMSNorm weights. Fixed-input and fixed-parameter layer tests
showed a change to content only. Pre-run prediction: -.0015 gap vs serial H
and less than 1% slowdown. Log files include deltaprobe.log and deltatest.log.

## Context-conditioned local O

LoomFormerMediumRoPEOverwriteSerialFFNMContextLocalO (c5c32af,
xd-v5p-16-swctx-1222-maxtext) is a separate child of serial H. It adds a
per-head 75×32 projection (normal std .001) of unit-RMS context to raw
dynamic O addresses before port normalization. Static addresses and both gates
are unchanged. The JAX wrapper uses the masked shift and packed O ports of
the existing read, discards the early O result and computes the new O after
Splash. No TPU kernel internals change. Repayment: 18×16×75×32 = 691,200,
equal to 3×1200×(17×11+5). Widths 2499/1128/3899. Pre-run prediction
-.003 against serial H, .65 steps/s. Native and interpreted fused full-model
gradients and the parent regression passed. See ctxtest.log.

Reporting groups: loom-serial-width-1222 combines the seven FFN variants
and DeltaContent. ContextLocalO uses its own loom-context-o-1222 group and
clock because it changes attention read timing, not FFN_m. Both report every
4,000 steps with no scheduled eliminations, against the serial H parent.

DeltaContent was paused at committed checkpoint 3833. Its v5p-16 was
transferred on UC1a to LoomFormerMediumRoPEOverwriteSerialFFNMDeltaContentNoInputNorm
(f64803b, new 13,500-step plan from scratch). Input to the memory content
FFN is df_x without RMSNorm. The address and write gate still use ln_m(x_out).
The comparison with normalized DeltaContent ends at 3.6k. Serial H supplies
the complete comparison. The prior was -.008 vs normalized DeltaContent on
the shared prefix and +.012 vs serial H at the end.
