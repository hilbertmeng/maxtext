# MediumProp MHA symmetric head composition

Runtime a76d237 on codex/mha-compose in /home/xd/.codex/worktrees/mha-compose/maxtext.
Registry group mha-compose-1229. All runs started on us-east5-a v5p-16, TruePile4096, 13500 steps.
The plain control uses the same FP32 CE as the three variants. The older C256 MHA used BF16 CE.

| RUN | TPU | FFN | Parameter delta | Predicted loss reduction |
|---|---|---:|---:|---:|
| MHAMediumPropSplashFP32CETruePile | xd-v5p-16-mhach-1229-maxtext | 3200 | 0 | – |
| MHAMediumPropSymWOR128TruePile | xd-v5p-16-mhacw-1229-maxtext | 3137 | -31392 | .014 |
| MHAMediumPropSymPreDCG2R128TruePile | xd-v5p-16-mhacp-1229-maxtext | 3142 | -4608 | .025 |
| MHAMediumPropSymWOPreDCG2R128TruePile | xd-v5p-16-mhacb-1229-maxtext | 3122 | -14400 | .036 |

Both mixers initialize diagonal and dynamic gates at .9 and .05. The joint run shares one D to R128 projection, so its interaction includes the saved FFN budget. Standard MHA retains inclusive causal masking and RoPE74 without QKNorm.

Track gain over plain MHA, combined gain divided by the sum of individual gains, and the fraction of LoomFormer's lead retained after adding both mixers to each architecture. Compare LoomFormerMediumRoPEOverwriteSerialFFNMLinear with its CtxHeadMixWOSymPreDCG2 variant. The earlier standalone Loom WO used different gates. Use matched steps and five-window trailing averages. Source reports and plots live in /data0/xd/bam_diagnostics/mha-compose-1229.
