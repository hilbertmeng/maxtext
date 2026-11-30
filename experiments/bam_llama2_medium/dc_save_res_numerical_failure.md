# DC Pallas SaveRes numerical failure and full-remat control

2026-11-30. Task: `/data0/xd/bam_diagnostics/dc-mudd-loom-20261130`.
The two affected formal configurations have QKNorm disabled, T4096, global batch
128, 18 layers, 16 heads of width75, G1/R2 DC, v5p-16 in UE5a. Retain both TPUs.

| Configuration | Failed runtime | First nonfinite loss | Recovery |
|---|---|---:|---|
| `DC2MHAMediumPropTruePile` | `2e5d3e63` | 251 | Full remat, restart from0 |
| `DC2MuddLlama2MediumPropRouterFixedPostNormTruePile` | `f81f3be0` | 4611 | Full remat, resume healthy pre-switch4000 |

Mudd originally used native QChunk at `a952ea5d`. Its same-TPU Pallas/SaveRes
handoff at4000 passed a30-step loss-overlap check but later diverged. This short
check established immediate continuation, not longer-term numerical stability.
The controller kept training after NaN, so ordinary two-checkpoint retention
removed earlier finite states. Restore the exact200/4000/4600 checkpoints from
GCS soft deletion and verify object size/CRC before use. Preserve failed-state
archives under `quarantine-structured` in the diagnostic prefix below; exclude
the failed MHA trajectory and Mudd's post4000 branch from comparison caches.

## Same-state, same-batch v5p-16 A/B

Runner: `bounded_aot_replay.py`, runtime host source `8df888c869fe73f3629a83b062d96f1b7ccd6e72`.
Only host-loop length/metrics capture changes. Each arm restores its own copy of
the same full TrainState and cursor and loads the corresponding formal serialized
AOT: failed SaveRes binaries from2e5d3e6/f81f3be versus full-remat8df888c.
The kernel, architecture, optimizer, sharding, data and13500-step schedule are
unchanged. The full variant only selects `remat_policy='full'` and an empty
`bam_splash_residual_name`.

The SaveRes replay matches every finite original console loss to its six-decimal
printing precision:50 MHA steps and10 Mudd steps, maximum rounding error<5e-7.
Thus the following comparisons preserve the actual batch and optimizer state.

| Same-state control | SaveRes | Full remat |
|---|---:|---:|
| Mudd4601 loss | 8.7836942673 | 8.7836942673 |
| Mudd4601 raw grad norm | Inf | 56.847805 |
| Mudd4613 loss | NaN | 2.6077375 |
| Mudd4613 raw grad norm | NaN | .8540449 |
| MHA201 loss | 5.8136072159 | 5.8136072159 |
| MHA201 raw grad norm | 2.9333813 | 2.9365182 |
| MHA255 loss | NaN | 5.5321999 |
| Full MHA201--255 maximum raw grad norm | — | 5.9171758 |

This causally isolates the saved-residual/rematerialization execution path.
It does not implicate DC's mathematical architecture or establish an intrinsic
no-QKNorm instability. A likely mechanism is a mismatch between saved LSE/O_bar
and rematerialized Q/K/DC composition inputs, analogous to the prior XL Splash
incident. That precise tensor mismatch has not been directly instrumented here.
Full remat recomputes the forward with its backward inputs and removes the
failure in both matched controls. Restoring SaveRes speed would require a
separate consistency fix and learned-checkpoint, multi-host backward validation.

`LoomFormerMediumDC2G4R1` at `ca9128f7` was separately verified on the actual
worker: `remat_policy=full`, empty residual name. It therefore continues without
a source change or reset. Its G4/R1 DC settings remain the user-selected ones.

## Reproduction and artifacts

- Exact launcher, worker scripts, restoration manifests and per-step raw/clipped
  norms: `TASK/numerical-failure/`.
- Native AOTs: `gs://newproject-1-llm_base_models_us-central1/log/compiled_trainsteps/8df888c/jax081-i0ae3f58-c2b35559/v5p-16/s13500/<CONFIG>.pickle`.
- Diagnostic checkpoint copies, cursor, runner and worker results:
  `gs://newproject-1-llm_projects_us-east5/log/diagnostics/dc-save-res-nan-20261130/`.
- Local summary: `TASK/numerical-failure/replay-summary.json`.
- Formal TPU ownership: MHA311562, Mudd311560, Loom311561; all UE5a at recovery,
  UC1a backup. No node was released for the numerical recovery.

The orchestration fix `xd_tpu_scripts/b4e22c5` checks nonfinite console metrics,
kills only that RUN's trainers without forcing a poisoned rescue save, marks it
paused, and retains its TPU for investigation. Controller integration and
ownership/parser tests passed14 checks. This is a numerical-failure guard,
not a finite-gradient-spike or performance stopping rule.
