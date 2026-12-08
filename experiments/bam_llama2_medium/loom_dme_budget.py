#!/usr/bin/env python3
"""Exact DME16/G6 parameter budget and leading forward FLOPs (two FLOPs/MAC).

Whole-model parameter shapes are independently checked by loom_dme_test.py.
Lookup tables are excluded only from the active-parameter convention, not
from memory or Adam costs. FLOPs omit elementwise ops, padding and optimizer.
"""
import json


def budget(groups=6, ordinary_width=None, last_width=None):
  L, D, N, d, k, r, V, T, e, G = 18, 1200, 16, 75, 32, 256, 50432, 4096, 16, groups
  parent_total = 432_112_228
  # W_r2, its bias, W_rg+b_rg, q_bar, W_rg_bar+b_rg_bar.
  port = r*N*e + N*e + D*N + N + N*e + D*N + N
  ports = 4*L*port
  context = (G-1)*(D*d+e)
  dense = ports+context
  tables = G*V*e*d
  shrink = dense//(3*D*L)
  ordinary_width = 2510-shrink if ordinary_width is None else ordinary_width
  last_width = 3904-shrink if last_width is None else last_width
  repayment = 3*D*((L-1)*(2510-ordinary_width)+(3904-last_width))
  # Actual parent forward linear contractions; gates/biases/norms excluded.
  linear = dict(lm_head=60_518_400, embedding_write=1_897_472,
                attention=56_784_384, attention_write=7_777_024,
                memory_mlp=76_810_624, ordinary_mlp=167_666_400)
  ram_reads = 4*L*N*k*d
  ram_writes = (1+2*(L-1))*N*k*d
  context_attention = L*N*((d+18)+d)*(T-1)//2
  parent_flops = 2*(sum(linear.values())+ram_reads+ram_writes+context_attention)
  added_projection = 4*L*(r*N*e+2*D*N)+(G-1)*D*d
  # One contraction per effective port: dynamic+static keys are added FIRST.
  rom_read = 4*L*N*e*d
  slot_score = (G-1)*e*d
  delta_flops = 2*(added_projection+rom_read+slot_score-repayment)
  return dict(sparse_added=tables, dense_added=dense, dense_ports=ports,
              dense_context=context, parameters_per_port=port,
              ordinary_widths=[ordinary_width,last_width],
              active_parameter_residual=dense-repayment,
              parent_total=parent_total, new_total=parent_total+tables+dense-repayment,
              dense_active_parent=parent_total-V*D,
              dense_active_dme=parent_total-V*D+dense-repayment,
              added_dense_W_Q_units=dense/(D*D),
              linear_macs_per_token=linear,
              baseline_forward_flops_per_token=parent_flops,
              net_added_forward_flops_per_token=delta_flops,
              overhead_percent=100*delta_flops/parent_flops,
              trunk_overhead_percent=100*delta_flops/(parent_flops-2*V*D),
              tokens=13500*128*T)


if __name__ == '__main__':
  import argparse
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--groups',type=int,default=6)
  parser.add_argument('--ordinary-width',type=int)
  parser.add_argument('--last-width',type=int)
  args = parser.parse_args()
  print(json.dumps(budget(args.groups,args.ordinary_width,args.last_width),indent=2))
