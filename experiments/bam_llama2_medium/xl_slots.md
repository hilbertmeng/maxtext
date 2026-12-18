# XL Loom V5 slot reads and SwiGLU

Diagnostic for BamXLPropV5FastKernelFullRemat. No optimizer or checkpoint mutation.
Training runtime d54c4c5f1339b01e406932ec28be0e398722b918, diagnostic branch mqy/xl-slots-3223 in .auto-agent/worktrees/xl-slots-3223. Runner experiments/bam_llama2_medium/xl_slots.py. The full Chinese report and per-arm tables are in [the project report](/data0/mengqy/Projects/Bam/training_reports/xl_slots_20261218/plan.md).

## Onset

The L5-input to L7-output residual adjoint norm ratio at position 1211 was 92.32 in the archived run and 92.75 here. The matrix entering L5 had spectral norm 47.30, below the within-prefix P99 of 55.45. The normalized read matrix had spectral norm 35.88, rank 579 of 1212. Changing the direction entering the ordinary FFN through W_O was sufficient for large conditional effects. Row numbers are coordinates shared by many signed writes. All indices are zero based.

The most suppressive individual write in an eight-row scan was L1 attention head 12 into row 10. Subtracting this term only for L5 reads and recomputing MShift and whole-matrix RMS gave 20.59. Subtracting the source at 1208 alone gave 32.69. Exposing only L5 V head 5 to the changed read gave 29.66, and keeping only that head clean gave 89.03. In the all-reader intervention, restoring W_O or the contribution of nine ordinary L5 FFN units recovered 95.56 or 94.94. This experiment includes the common denominator effect.

The most suppressive single address access out of 3200 at L5 was V head 5 reading row 23. Blocking it with the denominator fixed gave 15.28. Restoring the clean W_O vector, L5 nine-unit output or L6 four-unit output separately gave 90.43, 93.50 and 96.53. Inserting only the altered derivatives of seven L7 units into the clean trajectory gave 12.31. Ordinary FFN clusters are listed below.

|Layer|Units|Within-cluster gate cosine|Gain with cluster derivative removed|
|---|---|---|---|
|5|284 3484 1064 1777 79 2741 845 3976 3118|0.939–0.973|24.38|
|6|1291 1751 301 51|0.976–0.980|24.19|
|7|1481 316 636 3011 3940 625 939|0.956–0.970|24.20|

For every listed L5 and L6 output row, the next cluster occupies exactly the top absolute-cosine ranks among all 4048 ordinary gate columns and also among all 4048 value columns. At this target the most consequential individual derivative branches were L5 gate, L6 value and L7 gate. The four L6 preactivations rose on average when V23.h5 was blocked, but all seven L7 gates switched from positive to negative. A single gate average misses this effect.

## Peak

For a different example at 35676, local measurements of L6, L10, L13, L14 showed no high target spectral norm. The raw matrices at L13 and L14 were in the low tail. Propagating the native terminal residual and memory cotangents from the L14 exit, the validated L6 residual gain was 421159. Stopping ordinary FFN derivatives throughout reduced it to 1.56. On this fixed-prefix replay, 39 of 40 whole-row read ablations at L5 reduced the gain by over 90%. No unique, invariant row can be inferred from these large finite changes. This is a local mechanism for sampled events. It does not establish which training updates created the geometry or predict a retraining benefit.

## Replay

The GCS root for the input cohort and original arrays is `gs://newproject-1-llm_base_models_us-central1/log/diagnostics/xlprop-v5-a35650-20261109/`. The checkpoint suffix is `ASpikeReplayTail35599/checkpoints/35635/items/` for onset, internal step 35636. Peak uses `gs://newproject-1-llm_base_models_us-central1/log/diagnostics/xlprop-v5-lossloc-20261112/ASpikeReplayLossLoc/checkpoints/35675/items/`, internal step 35676. Onset sequence 9 uses prefix length 1212 and peak sequence 104 uses 1221. Cohort files are original isolated sequences from onset/t1v-n-efa3d921-w-1 and peak-isolation/t1v-n-664a732b-w-0. SHA256 values are 85c9ab5bda7e60839658db1b806567855b63d63d8818a02eb0bd0c06f12ab5d6 and the archived peak input fingerprint 492eddc2d58fba0bd32faf217ae270a5f3c6168970cd97f927314167774efd7d. The random directions use seed 3223.

Use the paths in worker.sh and peak_input.sh in the report folder to stage cohort.npz and the corresponding tensor-onset and tensor-peak files, prefixed with layer number and a hyphen, under sibling cache and peak directories. Keep these caches specific to their checkpoint. On europe-west4-a spot v6e-1 with JAX 0.8.1 and the historical runtime, create a fresh output directory per stage and invoke

```bash
python experiments/bam_llama2_medium/xl_slots.py --root /tmp/xl-slots-3223/cache --out "$out" --stage "$stage"
```

Use the unique artifact prefix `gs://newproject-1-llm_base_models_us-central1/log/diagnostics/xl-slots-3223-20261218/` for the archived results, with scripts under code/. The project report holds the same output directory names and sha256 manifests. Local mirror under /data0/mengqy/bam_diagnostics/xl-slots-3223-20261218/. R5 and R6 were preempted. R10 exported extra live tensors and exceeded the preset L6 residual error bound of 4%, so its stronger attribution stage was skipped. Exact stage inputs and outputs are preserved by version.

The independent peak writer extraction in stage peak_writers reproduced all four unmodified gains. Subtracting 10% of the projected L3 attention h3 signal through slot 26 and L4 V h16 gave 42.10, versus a minimum of 1720 among 48 norm-matched random directions. For embedding h4 through slot 36 and L5 V h3 the corresponding numbers were 42.05 and 196. These are selected projected contributions with fixed address coefficients, denominator and attention, from screens of 180 and 220 writers. The peak is also highly sensitive to random perturbations. Avoid interpreting these post-selection controls as evidence of a unique initiating writer.

|Output|Stage|Runner|Script SHA256 prefix|Dec 18 UTC|Approx seconds|Objects|
|---|---|---|---|---|---:|---:|
|r1|screen|screen|8123f0ebe2f8|02:38:42|183|6|
|r2|all|58fd491f|5397362c7c7e|02:42:03|200|10|
|r3|peak|snapshot|5d2e78d750ad|02:45:44|71|3|
|r4|detail|snapshot|0a9ecca34988|02:47:14|149|6|
|r5b|joint|cfc29d63|37050a68856f|02:57:37|324|8|
|r6c|chain|cfc29d63|37050a68856f|03:16:50|132|3|
|r9|routes|69b38a83|1bb9fd9de359|03:12:56|215|4|
|r11|peak_writers|e3762331|8f3bea2ccae9|03:32:45|223|4|

Elapsed times cover script entry through the last emitted JSON including compilation, with cached weights on subsequent runs. They exclude provisioning, separately staged peak data and upload.
