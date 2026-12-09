# DME n-gram and segment-entry gate experiments

Runtime source: `5ce619e3596f5605b53e8956e90180e0003cb054`, branch
`xd/loom-medium-dme-fast`, existing isolated checkout
`/data0/xd/loom-medium-dme-fast`. This task does not modify that checkout.
The main `exp.py` contains ledger-only registrations. Formal workers fetch
the sealed runtime from Git, not the main checkout.

All four experiments inherit the confirmed Medium budget: 18 layers,
D=1200, 16 heads, d=75, RAM 32x75, R256, T4096, global batch128,
seed9876, 13,500 steps, the same Pile data/LR schedule, and no evaluation.
Pallas RAM+ROM single-read fusion, broadcast ROM through scan, separate
physical tables, tuned Splash and full remat are enabled. Training health
is enabled, internal activation statistics disabled, TB rotation500.

## Questions and controls

The v2 variants replace eight of the sixteen unigram slots with eight
slots formed from canonical bigram/trigram multi-hash lookups. The two
orders are summed with a fixed 1/sqrt(2) factor. There are separate prime
hash tables per order and depth segment, each approximately 2x vocabulary.
The per-layer read-port count and dense-active budget stay unchanged,
but sparse capacity is approximately 2.5x same-G v1. Consequently this
comparison tests the combined n-gram/capacity intervention, not an isolated
encoding change at equal sparse capacity. Existing boundary-isolation
and causality tests are part of the launch gate.

NoWriteGate disables only the segment-entry context-dependent cosine/sigmoid
slot gate. It keeps whole-ROM MNorm, the per-layer dynamic/static read ports,
all RAM write gates, and the normal RAM architecture. Saved W_c/b_w capacity
is repaid to the ordinary MLP. Testing both G values distinguishes whether
a fixed segment-entry filter is more restrictive when reused for six rather
than three layers.

Direct controls are the corresponding trained v1 G3/G6 RUNs. The v1 G6
direction SOTA and clean Loom remain as configured comparisons. The v2 G6
class also compares against v2 G3. Native gain multipliers use the historical
`BamMHAMediumPropC256TruePile` reference by default; historical MHA uses BF16
CE whereas the clean Loom/DME runs use FP32 CE. Direct Loom/DME gaps share
the same CE implementation.

## Budget and pre-run predictions

| RUN | TPU identity | Sparse addition | Total parameters | Ordinary MLP: first17 / last | Dense-active residual vs clean | Terminal gap bet vs same-G v1 | Speed bet (step/s) |
|---|---|---:|---:|---|---:|---:|---:|
| `LoomFormerMediumDMEv2U8N8G3Fast` | `xd-v5p-16-dmev2-g3-1209-maxtext` | 454,112,400 | 886,226,820 | 2391 / 3788 | +2192 | -.012 [-.025, -.004] | .640 [.615, .665] |
| `LoomFormerMediumDMEv2U8N8G6Fast` | `xd-v5p-16-dmev2-g6-1209-maxtext` | 908,462,400 | 1,340,576,868 | 2387 / 3781 | +2240 | -.010 [-.025, 0] | .615 [.585, .640] |
| `LoomFormerMediumDME16G3NoWriteGateFast` | `xd-v5p-16-dmenwg-g3-1209-maxtext` | 181,555,200 | 613,669,588 | 2394 / 3787 | +2160 | -.005 [-.010, +.003] | .665 [.645, .685] |
| `LoomFormerMediumDME16G6NoWriteGateFast` | `xd-v5p-16-dmenwg-g6-1209-maxtext` | 363,110,400 | 795,224,788 | 2394 / 3787 | +2160 | -.002 [-.006, +.005] | .650 [.630, .670] |

Small MLP width1128 stays unchanged. Exact counts are independently checked
from initialized parameter shapes and by `loom_dme_budget.py`. Leading dense
forward-FLOP overheads vs clean are respectively .28397%, .28473%, .28346%,
.28346%; these exclude lookup/hash/optimizer/communication costs. The v2 G3
runtime docstring's .244% is a documentation typo, not a different model.

The gate-removal bet is stronger for G3: the entrance filter remains fixed
for six layers while the per-layer dynamic read ports already select slots.
The prediction is refuted if gate removal persistently degrades the matched
parent; the n-gram bet is refuted if its additional sparse capacity cannot
improve same-G v1 loss by the final budget.

## Launch and monitoring

UE5a primary, UC1a backup; original G3 queues/controller are preserved.
Training-only prequeues run while CPU checks and existing AOT manifests are
verified. Creation waiters relinquish control without deleting their accepted
queues before native auto-train takes ownership. Use the four existing v5p-16,
s13500 artifacts under `compiled_trainsteps/5ce619e/jax081-i0ae3f58-c91425eb/`;
do not compile duplicates or borrow the user FLEX compiler.

Two groups: `loom-dme-v2-20261209` and `loom-dme-nwg-20261209`. Each reports
at fixed 4k milestones, with no review/early-stop points. Share native watcher
wakes with the original G3. Overlay comparable RUNs against clean Loom and
show matched-parent gaps/gains using native report series; never recalculate
ratios in a plotting script.

Infrastructure audit: train/checkpointing/max_utils/train_compile/optimizer
and summary-writer test source match reviewed main `e4e634ae`. Reuse the
verified TB rotation regression receipt; run focused new fast-kernel
forward/all-gradient, n-gram boundary/causality, exact budget and WD tests.
The first CPU attempt exposed the generic runner omitting the repository
root from PYTHONPATH. Orchestration fix `6a9bf67` includes both root and
MaxText; its import/failure-cancellation regressions pass. No model or AOT
change was required.

Task receipts, CPU gates, AOT checks, prequeues and launch controller:
`/data0/xd/bam_diagnostics/loom-medium-dme-20261207/wave2-launch/`.


## Verified launch

All four workers loaded the sealed AOT and began at actual step0 in UE5a.
Their first periodic checkpoints and Pile data cursors are committed and
verified. Stable steps20-59 median throughput is .644 / .611 / .666 / .652
step/s in the table's RUN order. Relative to the same-G historical v1
Fused parents (.5905 / .572), changes are +9.1% / +6.8% / +12.8% / +14.0%.
These are unpaired target-topology timings, with identical batch and health
settings. Speed changes include the new fused kernel/table layout, so they
are not pure estimates of the n-gram or gate-removal cost.

The fast implementation uses separate physical vocabulary tables rather
than the old Fused RUNs' one packed table. Mathematical equivalence was
checked on matched parameters; from-scratch same-seed lookup initializations
are not guaranteed elementwise identical across the different parameter
trees. Existing v1 quality controls remain architecture-level controls.
No unrequested additional formal control RUNs are launched.

Receipts: `wave2-launch/startup-verification.json`, `first-checkpoints.json`,
`registered-startup-state.json`, `aot-verification.json`, and CPU logs.
Each group retains the fixed4k calendar and no-review policy.
