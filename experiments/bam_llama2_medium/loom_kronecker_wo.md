# Medium static and dynamic Kronecker output projections

Parent LoomFormerMediumRoPEOverwriteSerialFFNMLinear (3f4085c), dense W_o,
432,132,628 parameters. Both experiments use four modes at fixed total
budget. Each mode has a shared within-head matrix. The dynamic arm reuses
xr to adapt the cross-head factor at each token and learns two gates.
No changes to serial linear FFN_m, overwrite, 16/16 heads, or M shape.
The dynamic-minus-static contrast includes returning different amounts of
capacity to FFN_x. It measures the net benefit at matched model size.

| RUN | v5p-16 ID | FFN_x / last | Params vs parent | Predicted gap | Predicted steps/s |
|---|---|---|---:|---:|---:|
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearKroneckerWO4Static | xd-v5p-16-kron4s-1226-maxtext | 3631/4305 | −1368 | +.006 | .72 |
| LoomFormerMediumRoPEOverwriteSerialFFNMLinearKroneckerWO4 | xd-v5p-16-kron4d-1226-maxtext | 3516/4176 | +360 | +.002 | .67 |

Static uses 74d0f4c and dynamic uses fab1c87 on codex/loom-kronecker-wo, /home/xd/.codex/worktrees/loom-kronecker-wo/maxtext.
The branch is one implementation commit on main 2b2cc549. No pending runtime
infrastructure fixes. CPU algebra, initial variance, parameter tree, optimizer
decay and fused model gradients passed along with summary writer regressions.
AOT logs and comparison artifacts in /data0/xd/bam_diagnostics/loom-kron-1226.
Group loom-kron-1226, TruePile 4096, 13,500 steps, UE5a primary and UC1a
backup. Matched MHA reference BamMHAMediumPropC256TruePile.

Dynamic initially failed the pre-step sharding check. W_o/W_u2/kernel
follows rank-up replication on v5p-16. Accounting for this leaf removed
7.64 percentage points of the measured 8.53% overhead from the guard.
The same TPU launched fab1c87 with unchanged model math, sharding and 2%
threshold. The four-device guard regression passed.

On the parent step 13500 checkpoint, reshape each layer into 256 rows
of vectorized 75-by-75 blocks. Truncated SVD at rank four retains 3.75%
of squared Frobenius norm on average (random 2.24%). This measures best
static weight approximation, not output error or trainability. The local
spectrum.py reads only the two W_o kernel arrays. See wo_spectrum.json.

At user-requested handoff, static paused at CP6397 (P0) and dynamic at CP4064
(P1). The dynamic projection recovered .00830 of the .07286 static penalty
over the final five matched windows through 4k. The deficits were much larger
than expected at this point. Full-schedule endpoints remain unknown.
Both checkpoints covered all observed steps and both TB copies succeeded.

## Dense context mixer follow-up

The same two UC1a v5p-16 TPUs started fresh runs at 95786cb from the same branch.
Kron4s hosts CtxHeadMixWO, kron4d hosts CtxHeadMixBoth. Both mix context heads
before adding local O for the dense output projection. Only Both sends the
mixed version to the attention memory writer. Both have 432,133,060 parameters.
Priors vs the dense linear parent: -.002 and -.0035 respectively, .69 steps/s.
Same TruePile data and s13500 schedule. Group loom-ctxmix-1226.

The WO key variants use commit 5bd63e2 on the same branch/worktree,
xd-v5p-16-ctxkeys-1226-maxtext (Shared) and xd-v5p-16-ctxkeyd-1226-maxtext
(PerHead), in loom-ctxmix-1226. Both add context-key matching and head-specific
gate inputs to WO. The within-pair comparison changes key sharing and the
compensating FFN widths. Predicted gap vs WO: -.001 Shared, -.002 PerHead,
at .67 and .66 steps/s. Both use the supplied AOT and matched 13,500-step plan.

The WO rank-two follow-up uses 329e3bd, the same branch/worktree and group,
xd-v5p-16-ctxrank2-1226-maxtext. Its two xr-dependent factors replace both
the dense dynamic term and its independent sigmoid gate. The diagonal gate
remains. Widths 3228/3896 give 432,133,780 parameters. Pre-run expectation
was -.004 vs dense linear serial H, +.002 vs WO and .70 steps/s.

The WO dedicated bottleneck follow-ups use 45d8254 on the same branch and
worktree, xd-v5p-16-ctxdeds-1226-maxtext (64) and xd-v5p-16-ctxdedd-1226-maxtext
(128). Both replace the shared 256-wide xr input to context mixing with a
separate GELU projection. Both retain full head mixing and global dense W_o.
Predictions vs WO +.002 / +.0005 at .69 / .68 steps/s. Both used the supplied
AOT, matched 13,500-step plan and same group.
