# RoPE overwrite on clean LoomFormer Medium

The user authorized implementation and formal training directly on main
`refactor-bam`, `/home/xd/projects/maxtext`. Formal RUN/class:
`LoomFormerMediumRoPEOverwrite`; direct comparator: completed clean
`LoomFormerMedium` (runtime `a78f415`). No new experimental worktree or model
lineage is introduced; a clean compiler-only source snapshot may be used.

## Intervention and hypothesis

`rope_overwrite=False` remains the default. With True, M-derived Q/K retain
coordinates 0:57; the 18 standard vector-projection RoPE coordinates replace
57:75. Q/K width becomes 75 instead of 93. V, localO, M75x32, R256, all read/write
projections and initializers are unchanged. The attention logit scale remains
1/sqrt75; no QKNorm. The overwrite applies to complete M-derived Q/K, including
both dynamic and static terms, before any full-head QKNorm when used by other
Loom variants. It does not apply RoPE directly to M-derived coordinates.

The existing Pallas token-major read supports qk_cols57 and appends standard
coordinates inside the kernel. Both read and write remain enabled, as does
tuned Splash (q/kv1024, kv_compute512, backward q/kv/compute1024, fused backward).
The native path and the fused wrapper use the same retained-coordinate width;
LoomPythia and DC full-head QKNorm paths resolve their scale dimensions from it.
No low-level read/write or Splash kernel arithmetic changes are required.

The Medium parameter tree is unchanged: 432,112,228 parameters; ordinary/small/
final MLP 2510/1128/3904. Extra cost is zero W_Q, so no MLP adjustment. K-cache
width drops93->75; V stays75, reducing ordinary K+V storage by10.7%; persistent
M-cache is unchanged. Logical QK score contractions shrink by19.35%, not total
attention or model FLOPs by that amount.

Pre-run prediction relative to clean parent: terminal MHA-reference gain
multiplier .98, plausible range .96-1.00; throughput parity to a small gain
(roughly 0-3%). Earlier pre-norm-free, normalized-write independent-VO controls
favored complete 75 NoPE coordinates: restoring them on the negative-diagonal
base gave final gap -.00435 and gain 1.02532. That is directional evidence, not
an assumption that it transfers unchanged to M pre-norm/learned scales/raw MLP
writes. The purpose is a matched current-backbone ablation, not SOTA selection.

## Budget, ownership and validation gates

- T4096 TruePile4097 records; global 128/per-device 16 on v5p-16.
- 13,500 updates and LR endpoint, seeds 9876, matching the parent.
- Planned TPU: `xd-v5p-16-311564-maxtext`, UE5a primary and UC1a backup.
  The latest parent had a long UE5a lease then one short lease; UC1a completed
  its final 38m45s. EW4b remains outside the default candidates.
- Generic training health enabled, internal/BAM activation stats disabled;
  full remat, single-layer scan17+explicit final1, CP200/latest2, TB rotation 500.
- Fixed 4k group reports, cumulative plots from 600, no performance stopping.
  Native gain triple: experiment / `LoomFormerMedium` / `BamMHAMediumPropC256TruePile`.

Changed source paths are the Loom configuration/native paths and fused wrapper;
focused tests cover the full-size unchanged Medium parameter tree, defaults,
native/fused-model forward and all parameter gradients, including Pythia/DC
full-head normalization, packed reads, shift/pre-norm and both writers.
Existing clean-Loom merge/WD/train-step regressions and summary-writer tests
are launch gates. The source is current main, including the writer-rotation and
checkpoint infrastructure; formal runtime seal, exact worker-environment AOT,
actual AOT load and FIRST_STEP remain mandatory.

Task artifacts: `/data0/xd/bam_diagnostics/loom-rope-overwrite-20261201/`.

## Launch verification

Runtime `b7724d4d8eb3fd76fe061e3d16fef460785d7a57`, pushed main. The compiler-only
snapshot is the exact clean detached checkout at
`/data0/xd/bam_diagnostics/loom-rope-overwrite-20261201/source`; all implementation
and configuration edits were made on main. The retained FLEX candidate in EW4a
was SUSPENDED; no user compiler was borrowed, modified or deleted. AOT used the
pinned CPU-host environment matching worker JAX 0.8.1/libtpu 0.0.30 and dependency
fingerprint. Compilation succeeded once; the 210,157,505-byte artifact SHA256
is `98296fb6bda346224bd4a386bbdd65d9dd21ca429218ffc907d508199fcf3dee`, CRC32C
`+mnrWg==`. Its metadata/source/environment manifest was verified before launch.
A slow original upload completed while a fallback was being prepared; the
redundant fallback was canceled. The retained executable was not recompiled.
Canonical AOT/manifest prefix:
`gs://newproject-1-llm_base_models_us-central1/log/compiled_trainsteps/b7724d4/jax081-i0ae3f58-c2b35559/v5p-16/s13500/LoomFormerMediumRoPEOverwrite.pickle`.

Both workers loaded the AOT, started at step 0 and passed step 109. Actual worker
configuration confirms `rope_overwrite=True`, `loom_pallas=True`,
`loom_splash=True`, `loom_attention=splash`, all six tuned tile settings and
fused backward, global 128, full remat, no QKNorm, generic health ON/internal OFF,
and TB rotation 500. The dataset path is the UE5a TruePile4096 replica.
Startup harmonic speed over steps 20-99 is .72439/.72445 step/s (two workers),
about +1.0% versus the completed clean parent's .71697 (unpaired).

Targeted checks passed: three overwrite tests including full-size identical
parameter-tree counts and native/Pallas all gradients for ordinary/DC-QKNorm/
Pythia-QKNorm; two existing clean-Loom CPU regressions (one TPU-only test skipped);
five summary-writer regressions. A final finite-gradient rerun at the sealed
source also passed. Formal runtime config seal passed. Local/deployed hashes of
run_exp, auto_train and registry agree, including the verified AOT staging and
late completed-control reporting fixes.

Native group `loom-rope-overwrite-medium-20261201`: cadence 4000, no review steps;
only the direct clean parent is a loss comparator, with matched MHA as the
registered gain reference. A cached-state watcher handles quiet waiting.


## Completed result (2026-12-02)

Completed the authorized 13,500 updates without performance stopping. The fixed
4k cadence followed an initial 2k report; subsequent reports were at 4k, 8k,
12k and completion. Main implementation remains runtime `b7724d4`; all source
changes were made on main, not an experimental worktree.

Native matched 200-step windows, with five loss samples within +/-25 updates:

| Report horizon | Mean gap vs clean Loom | Mean MHA-reference gain multiplier |
|---:|---:|---:|
| 2,000 | +.00823368 | .98012907 |
| 4,000 | +.00723396 | .97159161 |
| 8,000 | +.00647700 | .96704574 |
| 12,000 | +.00615676 | .96475595 |
| Final 12,600--13,400 | +.00602904 | .96538206 |

The final five-window train loss is 2.25473360 versus the parent's 2.24870456.
The multiplier is the mean of native per-window ratios, not a ratio of rounded
aggregate losses. The 8k row averages the five available centers
6,800/7,000/7,600/7,800/8,000; preemption gaps were not interpolated. A one-time
TB repair added five missing raw points; completion sync recovered another 72.
Both imports preserved every existing console point; unavailable windows remain
blank. The final curve starts at 600.

The overwrite arm retains 96.5% of the clean parent's improvement over MHA.
Its absolute deficit slowly contracts, while the multiplier drops from about
.980 to .965 and then stabilizes late. Thus the extra 18 M-derived NoPE
coordinates provide a small, persistent increment; most of Loom's gain survives
at the same 75-coordinate Q/K width as MHA. This does not isolate information
content from score geometry, since dropping coordinates changes both. Full
NoPE remains the quality choice in this matched control. Truncation offers a
K+V cache reduction with zero parameter savings and about 1.0% historical
startup throughput improvement. The .98 point prediction was mildly optimistic;
.96538 falls inside the stated .96--1.00 range. No extra seed or causal mechanism
has been established by this single paired run.

### Completion and operational evidence

Checkpoint 13500 has both top-level and items commit markers. Its cursor agrees
on step 13500, seed 9876, global batch 128, two infeed hosts and the active UE5a
TruePile4096 replica. TensorBoard sync reports `SYNC_OK`; the final exported loss
reaches 13490, the expected ten-step logging grid. The complete registry and
independent cloud descriptions verify both node and queued-resource absence in
UE5a and UC1a. Native closeout returned `already_closed=true` with no resource
operations and no failures. Checkpoints, AOT and TB were retained.

The RUN incurred 8 preemptions and 9 observed READY leases, with active-zone path
UE5a -> UC1a -> UE5a. All assignments and every chronological lease are recorded
in `experiments/tpu_region_preemption_history.md` and `final-leases.json`.
Lease boundaries are observation times; the first end was delayed by an obsolete
checkpoint rescue against an already-preempted worker and is not an exact
physical preemption timestamp. EW4b was never requested; a scoped exception was
asked about but not approved. Passive queues do not count as zone switches.

During P1, the orchestration controller entered checkpoint rescue before noticing
its worker had become terminal. The authoritative scripts fix `8fdee23` checks
terminal resource state before rescue and bounds rescue by the native resource
watch. All 25 selected maintenance/rescue tests passed. Only the controller was
adopted in attach mode; worker PIDs, model runtime, AOT, optimizer and data cursor
were unchanged. After repeated short leases, the existing per-RUN candidate
retention was set to 200 resumed updates plus a newer committed checkpoint, with
a 600s cap; no extra zones or compiler/training resources were added.

Local evidence root: `/data0/xd/bam_diagnostics/loom-rope-overwrite-20261201/`.
Curated completion artifacts, native report/plot provenance, checkpoint/cursor,
full leases, startup/recovery receipts and resource proofs are backed up under
`gs://newproject-1-llm_base_models_us-central1/log/diagnostics/loom-rope-overwrite-20261201/`.
The 210MB executable stays at the canonical AOT path above and is not duplicated
in the diagnostic archive. Generic health was retained, internal activations were
off; no new large health collection was added for this ablation.
