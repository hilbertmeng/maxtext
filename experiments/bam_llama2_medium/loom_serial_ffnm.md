# Serial memory FFN on Medium overwrite

LoomFormerMediumRoPEOverwriteSerialFFNM uses codex/loom-serial-ffnm at 9d5e482,
worktree /home/xd/.codex/worktrees/loom-serial-ffnm/maxtext.
The assigned v5p-16 is xd-v5p-16-sffnm-1220-maxtext (UE5a primary, UC1a backup).
The direct control is LoomFormerMediumRoPEOverwrite (b7724d4).
Training uses TruePile T4096 for 13,500 steps. The registry group
loom-serial-ffnm-1220 reports every 4,000 steps without scheduled elimination.

FFN_m and both of its write controls see an independent RMSNorm of the
post-FFN_x vector residual. The 17 normalizers add 20,400 parameters.
The attention write, final layer and FFN widths remain unchanged.
The first subsequent attention read can use this layer's FFN_x update via M.
The prediction before training was a final gap of −.004 and throughput
2–5% below the parallel parent's .7244 steps/s. Interpret the result as
a joint change to content and routing, including a separate normalization.

The formal tree test checks 432,132,628 parameters. On a reduced model the
native and interpreted Pallas loss and gradients matched. Zeroing the vector
FFN output in one layer changed all three memory write factors only in serial
mode. The probe and validation logs are in /data0/xd/bam_diagnostics/loom-serial-ffnm-1220/.
