# Matched clean Loom no-DC control

The user authorized `LoomFormerMedium` after the three-way DC experiment
completed. Its purpose is to isolate the clean implementation's no-DC baseline
and bridge it to legacy V5. The original Loom DC gap of -.00898 used legacy V5;
it must not be relabeled as the matched clean-parent result. The Mudd/MHA DC
comparison is unchanged by this follow-up.

## Source, budget and ownership

- Formal RUN/class: `LoomFormerMedium`; model runtime `a78f415a2f1a692a07ae6172ecab8515e603295b`.
- Main implementation: `refactor-bam`; compiler-only clean checkout
  `/data0/xd/dc-mudd-loom-launch`, existing `codex/dc-mudd-loom-launch` branch.
  No new model implementation or experiment worktree was needed.
- TPU: `xd-v5p-16-311563-maxtext`, UE5a primary, UC1a backup.
- T4096 TruePile, global batch 128, seeds 9876, 13,500 steps and schedule.
  This is the existing size/budget: 524,288 tokens per step, 7,077,888,000 tokens.
- 432,112,228 parameters; ordinary/small/final MLP widths 2510/1128/3904.
  The DC child's accepted +2,093,184 parameter policy remains unchanged.
- Full remat, empty saved-residual name, no QKNorm, tuned Splash and Pallas.
  Generic training health enabled, internal activation metrics disabled;
  checkpoint period 200, max-to-keep 2, no permanent keep, TB rotation 500.

The numerical Loom implementation, training loop, optimizer and logging code
are unchanged from the DC child's runtime `ca9128f`. Intervening model-source
changes only cap an ungrouped DC backward tile, which the no-DC model never
uses. Resolved training/model attributes match the DC child except the DC
attention selector and DC-only settings. The parameter/WD checks, end-to-end
train-step tests and summary-writer tests passed (seven tests), as did the
sealed runtime configuration check. Both actual TPU workers loaded the AOT,
started at zero and passed through step 180 with finite loss. Startup harmonic
throughput over steps 20-99 is about .717 step/s, +5.9% versus the historical
V5 measurement .677 (unpaired).

## Comparisons and reporting

Pre-run prior: clean-parent terminal gap versus legacy V5 around zero, plausible
range -.005 to +.005; throughput .67-.72 step/s. This is a prediction to test,
not a stopping threshold. Train to 13,500 without performance stopping; report
every fixed 2k milestone in `dc-clean-parent-medium-20261201`.

The parent compares directly with the original V5 control. The completed
`LoomFormerMediumDC2G4R1` now retains both the clean and legacy controls in
`compare_runs`. Reuse native registry calculations for:

- The clean-parent versus legacy loss gap and MHA-reference gain multiplier.
- DC's matched-parent gap and multiplier, alongside the original comparison.
- `K=(MuddDC-LoomDC)/(MuddParent-LoomParent)`, comparing clean and legacy
  Loom controls at the same available steps.
- `(MHADC-LoomDC)/(MHA-LoomParent)` with the clean control.

The new control can revise the Loom-specific DC complementarity conclusion.
For example, a worse clean parent would mean DC's original legacy-based gain
understates its true matched-parent gain. The G4/R1 versus G1/R2 module/budget
difference still remains. Plot cumulative data from step 600 with explicit
comparator columns; do not infer full-run metrics from partial control data.

## AOT transport and startup recovery

Artifacts and receipts: `/data0/xd/bam_diagnostics/loom-clean-parent-20261201`.
CPU-host compilation used the verified worker-matching JAX 0.8.1 environment.
Large-object uploads stalled and a serial attempt returned HTTP 400. Retaining
the first compiled file avoided losing the original executable. Of a 25-part
upload, 24 components were already in GCS; only the missing component was
retransmitted, then metadata-only server-side composition completed the object.
The complete CRC32C, source, environment and manifest were verified.

That composite artifact exposed a second startup issue: the worker's `gsutil`
lacks its fast CRC extension and refuses composite downloads by default. Worker
0 downloaded it with CRC-capable `gcloud storage`, verified the full SHA256,
and uploaded a non-composite representation directly to GCS. No executable
bytes changed: SHA256 `164db946fc2d3ee842bf8db6a3249b84ee30b7c8d22868ea0a2f0e20605aa6a6`,
CRC32C `2+o5mw==`, size 208,935,144 bytes. This version also has an MD5, so the
existing controller could stage it normally. Checksums were never disabled.
The canonical artifact and manifest remain under
`compiled_trainsteps/a78f415/jax081-i0ae3f58-c2b35559/v5p-16/s13500/LoomFormerMedium.pickle`.

Orchestration commit `bd859a3` fixes future staging: prefer CRC-capable
`gcloud storage cp`, with `gsutil check_hashes=always` as a verified fallback.
Ten existing controller/recovery tests and shell syntax validation passed;
the real worker composite download/re-upload supplies transport integration
evidence. The exact script was deployed without interrupting the current
trainer or changing the model/AOT runtime. No user-owned FLEX was available
or modified. An auto-owned UC1a compiler fallback was canceled after recovery;
its node and queued-resource absence were verified. Startup stayed on UE5a; the later recovery path is recorded
below.

## Completed matched-control result (2026-12-01)

`LoomFormerMedium` completed all 13,500 updates at the sealed runtime. Final
statistics below use native registry window means, five centers 12,600-13,400;
gain summaries are means of window ratios, not ratios of the five-window means.

| Comparison | Mean loss gap | MHA-reference gain multiplier |
|---|---:|---:|
| Clean Loom no DC vs legacy V5 | +.00492580 | .97250171 |
| Loom + DC vs clean Loom no DC | -.01390452 | 1.07986200 |
| Loom + DC vs legacy V5 (historical) | -.00897872 | 1.05017094 |

Mean terminal losses are clean Loom 2.24870456, legacy V5 2.24377876 and Loom +
DC 2.23480004. The clean-parent gap narrows from about +.011 early to about
+.005, then stabilizes; the DC gap versus its clean parent holds near -.014
through the second half. The clean parent preserves 97.25% of legacy V5's
MHA-reference gain. It is not a numerically identical training reproduction.
The pre-run zero-gap prior missed the small persistent deficit, though the
result lies at the upper edge of its stated +/- .005 range. Startup throughput
.717 and later .72-.725 step/s met the .67-.72 prior approximately; the historical
V5 startup comparison is +5.9%, unpaired.

Matched `K=(MuddDC-LoomDC)/(MuddParent-CleanLoomParent)` is **.53977869**;
legacy K remains .50942795. The matched Loom lead over MHA retains .69044423
after DC, versus Mudd's .82595367. The absolute DC loss reduction is .01390452
for Loom, .05184620 for Mudd and .06780136 for MHA. Correcting the control
increases Loom's estimated DC benefit by about 55%, but does not reverse the
relative ordering. The old K~.98 prior remains decisively wrong. A visual gap
at 11.2k in K is a missing matched reference window, not an interpolated value;
all final five windows are available.

The new control resolves the clean-implementation versus legacy-parent
confound. It does not resolve the accepted G4/R1 versus G1/R2 modules and their
budget differences. The result supports overlap/redundancy as a useful working
hypothesis, not a proof that Loom inherently benefits less from every DC
variant. If pursuing Loom + DC further, reducing duplicated mixing in the
already-defined fused/shared-XR derivative is more targeted than enlarging the
standalone DC module; this remains an untested recommendation, not a new RUN.

## Recovery, final evidence and resource closeout

Two UE5a preemptions occurred. Automatic same-zone recovery used the committed
state at 11,690; the second recovery migrated to UC1a with state 12,094. Both
new workers loaded the same AOT at the same runtime; UC1a's first recorded step
was 12,095. Checkpoint 12,400 committed with seed 9876, global batch 128, two infeed
hosts and the UC1a TruePile replica paths. Final checkpoint 13,500 has both top
and items commit markers and a cursor with checkpoint_step 13,500. No optimizer,
model or schedule reset occurred.

Assignments (UTC): UE5a 01:21:41-06:47:58, then UC1a 06:47:58-07:26:46.
Every READY lease on 2026-12-01:

| Zone | Start UTC | End UTC | Duration | End reason |
|---|---|---|---|---|
| UE5a | 01:26:04 | 06:16:20 | 4h50m16s | preempted |
| UE5a | 06:24:11 | 06:36:23 | 12m12s | preempted |
| UC1a | 06:48:01 | 07:26:46 | 38m45s | completed 13,500 |

Node and queued-resource absence were independently verified in UE5a and UC1a.
Native closeout returned already_closed with no failures or resource mutation.
TensorBoard sync returned SYNC_OK; the local loss export verifies the last
scheduled loss sample at step 13,490 (1,349 available samples). The final checkpoint, canonical AOT and TensorBoard remain in
GCS; only owned temporary preparation objects/compiler resources were cleaned.

The public-SSH transport failed during monitoring while training continued
normally. A private foreground IAP master restored read access, with bounded
connection and process timeouts; this was not a training preemption. A native
reporting bug also surfaced when adding a late control to a completed RUN.
Orchestration commit `0f2fbfc` rebuilds explicitly selected completed reports
from cached raw losses after comparator changes, preserving old published
snapshots and per-comparison cursors. All 41 registry tests passed and the exact
deployed source was verified. No model/AOT change was needed.

Final native report, summaries and recovery/cleanup receipts:
`/data0/xd/bam_diagnostics/loom-clean-parent-20261201/final-13500-20261201/`;
`final-registry.json`, `final-leases.json`, `final-cursor.json`,
`RECOVERY_ACCEPTED.json`, `FINAL_RESOURCES.json` and `closeout.log` alongside it.
Cumulative PNG/provenance files are under
`/home/xd/.codex/visualizations/2026/10/12/01a12f6f-6eac-7373-9064-16a8d4349af6/loom-clean-parent-medium/`.

Curated GCS evidence backup (native reports, figures/provenance, SHA256 manifest,
checkpoint/leases/resource/TB receipts):
`gs://newproject-1-llm_base_models_us-central1/log/diagnostics/loom-clean-parent-20261201/final-artifacts/`.
The native group was archived after terminal delivery/acknowledgement; its
watcher was stopped. No training or compiler resource remains owned by this task.
