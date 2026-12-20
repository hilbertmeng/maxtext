"""PYTHONPATH=MaxText python scripts/granite/bench_moe.py [--tiny].

Local expert kernels only. Same router, inputs, top-k, seed and precision.
Measures synchronized forward, inputs-only VJP, and full VJP. No optimizer.
"""
import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

import m3_reference
from layers.granite_moe import dispatch


def moe(kind, x, wi, wo, r):
  logits = jnp.matmul(x.astype(jnp.float32), r, precision=jax.lax.Precision.HIGHEST)
  raw, ids = jax.lax.top_k(logits, 8)
  w = jax.nn.softmax(raw, axis=-1)
  n, d = x.shape
  if kind == 'm3':
    return m3_reference._local_ragged_swiglu(
        x, ids, w, wi.reshape(32, d, 2, -1), wo, expert_offset=0, num_local_experts=32, top_k=8,
        precision=jax.lax.Precision.DEFAULT, is_tpu=jax.default_backend() == 'tpu')
  out, _ = dispatch(x, ids, wi, wo, jax.default_backend() == 'tpu' and kind != 'ragged',
                    inverse=kind != 'initial', tile=256 if kind == 'tile256' else 512)
  return jnp.einsum('nk,nkd->nd', w.astype(x.dtype), out)


def run(kind, mode, x, wi, wo, r, dy):
  def forward(*args):
    return moe(kind, *args)
  if mode == 'teacher':
    return forward(x, wi, wo, r)
  if mode == 'frozen':
    y, back = jax.vjp(lambda h: forward(h, wi, wo, r), x)
  else:
    y, back = jax.vjp(forward, x, wi, wo, r)
  return y, back(dy)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--tiny', action='store_true')
  parser.add_argument('--arms', nargs='+', default=['initial', 'inverse', 'm3', 'ragged', 'tile256'])
  opt = parser.parse_args()
  n, d, f = (128, 32, 16) if opt.tiny else (32768, 1024, 512)
  dtype = jnp.float32 if opt.tiny else jnp.bfloat16
  print(jax.__version__, jax.devices(), n, d, f, dtype, flush=True)
  def rand(i, shape, scale=1., dt=dtype):
    return (jax.random.normal(jax.random.key(i), shape) * scale).astype(dt)
  args = (rand(1, (n, d)), rand(2, (32, d, 2*f), d**-.5), rand(3, (32, f, d), f**-.5),
          rand(4, (d, 32), d**-.5, jnp.float32), rand(5, (n, d)))
  def rel(a, b):
    a, b = a.astype(jnp.float32), b.astype(jnp.float32)
    return float(jnp.linalg.norm(a-b) / jnp.maximum(jnp.linalg.norm(b), 1e-12))
  for mode in ('teacher', 'frozen', 'full'):
    ref = None
    executables = {}
    for kind in opt.arms:
      print('compiling', mode, kind, flush=True)
      try:
        fn = jax.jit(lambda *a: run(kind, mode, *a)).lower(*args).compile()
        output = jax.block_until_ready(fn(*args))
        if ref is None:
          ref = output
        errors = jax.tree.leaves(jax.tree.map(rel, output, ref))
        print('relative L2', mode, kind, errors, 'temporary', fn.memory_analysis().temp_size_in_bytes, flush=True)
        if not np.isfinite(errors).all() or max(errors) > (1e-5 if opt.tiny else .04):
          raise AssertionError(errors)
        executables[kind] = fn
      except Exception as exc:
        if opt.tiny:
          raise
        print('failed', mode, kind, str(exc)[:600], flush=True)
    times = {k: [] for k in executables}
    for i in range(2 if opt.tiny else 4):
      for kind in (list(executables) if i%2 == 0 else reversed(executables)):
        fn = executables[kind]
        for _ in range(3):
          jax.block_until_ready(fn(*args))
        for _ in range(1 if opt.tiny else 15):
          start = time.perf_counter()
          jax.block_until_ready(fn(*args))
          times[kind].append(1000*(time.perf_counter()-start))
    for kind, values in times.items():
      print(mode, kind, 'ms p10,p50,p90', np.percentile(values, [10, 50, 90]), flush=True)
    print(json.dumps(dict(mode=mode, milliseconds=times)), flush=True)


if __name__ == '__main__':
  main()
