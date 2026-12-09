#!/usr/bin/env python3
"""Exact DME parameter budget and leading forward FLOPs (two FLOPs/MAC).

Whole-model parameter shapes are independently checked by loom_dme_test.py and
loom_dme_fast_and_v2_test.py. Lookup tables are excluded only from the
active-parameter convention, not from memory or Adam costs. FLOPs omit
elementwise ops, padding and optimizer.
"""
import argparse
import json


def budget(groups=6, ordinary_width=None, last_width=None, slots=16,
           write_gate=True, ngram_slots=0, ngram_mult=2):
  L, D, N, d, k, r, V, T, e, G = 18, 1200, 16, 75, 32, 256, 50432, 4096, slots, groups
  parent_total = 432_112_228
  # W_r2, its bias, W_rg+b_rg, q_bar, W_rg_bar+b_rg_bar.
  port = r*N*e + N*e + D*N + N + N*e + D*N + N
  ports = 4*L*port
  ctx_segments = (G - 1) if write_gate and G > 1 else 0
  context = ctx_segments*(D*d+e)
  dense = ports+context
  uni_slots = e - ngram_slots
  tables = G * V * uni_slots * d
  if ngram_slots > 0:
    from MaxText.layers.engram import find_nth_prime_after
    for g in range(G):
      p_bi = find_nth_prime_after(ngram_mult * V - 1, 2 * g)
      p_tri = find_nth_prime_after(ngram_mult * V - 1, 2 * g + 1)
      tables += (p_bi + p_tri) * ngram_slots * d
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
  added_projection = 4*L*(r*N*e+2*D*N)+ctx_segments*D*d
  # One contraction per effective port: dynamic+static keys are added FIRST.
  rom_read = 4*L*N*e*d
  slot_score = ctx_segments*e*d
  delta_flops = 2*(added_projection+rom_read+slot_score-repayment)
  return dict(groups=G, slots=e, write_gate=write_gate, ngram_slots=ngram_slots,
              sparse_added=tables, dense_added=dense, dense_ports=ports,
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
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--groups', type=int, default=6)
  parser.add_argument('--ordinary-width', type=int)
  parser.add_argument('--last-width', type=int)
  parser.add_argument('--slots', type=int, default=16)
  parser.add_argument('--no-write-gate', action='store_true')
  parser.add_argument('--ngram-slots', type=int, default=0)
  parser.add_argument('--ngram-mult', type=int, default=2)
  args = parser.parse_args()
  print(json.dumps(budget(
      groups=args.groups,
      ordinary_width=args.ordinary_width,
      last_width=args.last_width,
      slots=args.slots,
      write_gate=not args.no_write_gate,
      ngram_slots=args.ngram_slots,
      ngram_mult=args.ngram_mult,
  ), indent=2))
