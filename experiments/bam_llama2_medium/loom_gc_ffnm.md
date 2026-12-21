# Medium overwrite memory write normalization

The two completed H controls use LoomFormerMediumRoPEOverwrite (b7724d4)
and its SerialFFNM variant (9d5e482). Each new comparison uses the matched
H and BamMHAMediumPropC256TruePile for the gain reference. Compare aligned
windows. In each row G minus H tests embedding write normalization, C minus
G tests FFN_m write normalization, and C minus H measures the joint cost.
Compare those gaps between serial and parallel to measure the interaction.
Serial includes the independent RMSNorm on the updated vector residual.

| Timing | Write recipe | RUN | v5p-16 ID | Predicted final gap vs matched H |
|---|---|---|---|---:|
| Parallel | G | LoomFormerMediumRoPEOverwriteEmbedNorm | xd-v5p-16-gcpg-1221-maxtext | +.0005 |
| Serial | G | LoomFormerMediumRoPEOverwriteSerialFFNMEmbedNorm | xd-v5p-16-gcsg-1221-maxtext | +.0005 |
| Parallel | C | LoomFormerMediumRoPEOverwriteEmbedAndFFNMNorm | xd-v5p-16-gcpc-1221-maxtext | +.005 |
| Serial | C | LoomFormerMediumRoPEOverwriteSerialFFNMEmbedAndFFNMNorm | xd-v5p-16-gcsc-1221-maxtext | +.007 |

All four use parameter-free per-head RMSNorm on projected embedding content.
C also normalizes FFN_m write content per head. G keeps the raw FFN_m content.
Both preserve attention content normalization and all address normalization and
gating. Widths 2510/1128/final 3904 remain unchanged. Predicted throughput within
2% of matched H. The small expected G penalty reflects the current whole-M pre-norm.

Branch codex/loom-gc-ffnm in /home/xd/.codex/worktrees/loom-gc-ffnm/maxtext, runtime 5c04204.
The branch starts from main 76a27a5a and restores only serial model, config
and test changes from 9d5e482. It retains main training infrastructure.
All four use TruePile 4096, full remat, Pallas read/write and tuned Splash.
Native vs interpreted Pallas model loss and gradients checked for every cell.
Registry group loom-gc-ffnm-1221, 13,500 steps, shared 4k reports, no early elimination.
Artifacts in /data0/xd/bam_diagnostics/loom-gc-ffnm-1221.
