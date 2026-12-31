# SerialLinearWriteVNorm with per-slot OSMP

Bam #5116 launches `LoomFormerMediumSerialLinearWriteVNormOsmp` from
scratch against `LoomFormerMediumSerialLinearWriteVNorm` on its exact
runtime base `a6a3e63`. The sealed source is on
`mqy/loom-serial-osmp-1231` in `.auto-agent/worktrees/loom-serial-osmp-1231`.

Each of the first 17 layers applies a learned per-token, per-slot sigmoid
decay to its incoming matrix before the two writes. The decay projection
reuses the FFN write-address features. A learned per-slot gate scales both
raw write addresses before normalization. Slow, medium and fast slots
initialize in groups of 8, 12 and 12. Memory reads retain the baseline
MShift, matrix normalization and Pallas paths. The final layer remains
read-only. Bias vectors are excluded from weight decay.

The new tensors add 140,352 parameters. Widths 3,236 and 3,899 repay
140,400, leaving 432,132,580 total and 311,095,780 non-embedding parameters
(48 fewer than the baseline). Keep 13,500 steps and the same LR horizon,
seed 9876 and the TruePile4096 budget of 524,288 tokens per update, or
7,077,888,000 tokens. Read the matched 2,000-step loss and raw gradient
norm, then review later milestones. We expect a small early loss penalty
around 0.005 from faster forgetting and moderate initial write protection.
The initial estimate is 0.69–0.72 step/s against the baseline's 0.715 step/s.

The upstream audit at `34844f5d` found no main-only training, optimizer,
checkpoint, compiler or summary-writer changes requiring a port. The
main-only model defaults concern an alternate serial FFN configuration.
The baseline already enables TensorBoard GCS rotation every 500 steps.
Use `loom-serial-osmp-1231` on spot v5p-16, us-central1-a primary and
us-east5-a backup, following the direct control and recent Medium leases.

Started on `1efcff9` in us-central1-a. Both workers loaded the exact
AOT and logged matching finite losses through step 56. Observed throughput
after initialization was about 0.692 step/s versus 0.715 step/s for the
baseline at startup. Bam #5124 requests the first loss and gradient
comparison at 1,000 steps.
