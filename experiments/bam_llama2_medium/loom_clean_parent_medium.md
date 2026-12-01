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
its node and queued-resource absence were verified. Training stayed on UE5a.
