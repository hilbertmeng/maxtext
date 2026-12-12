"""Tiled post-O head history reads and source-gradient accumulation.

Each decoder layer reads the same four dense MUDD routes. The history and its
cotangents use separate per-source buffers, with token/depth tiles held in VMEM
only while multiplying by gates. In reverse, the read kernel adds directly to
the cotangent from later readers before passing it back to the source writer.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from layers.attnres_pallas import _row_major_local, _shard, _tile, row_major


@jax.custom_vjp
def _gradient_slot(source):
  return jnp.zeros_like(source)


def _slot_fwd(source):
  return jnp.zeros_like(source), None


def _slot_bwd(_, cotangent):
  return (cotangent,)


_gradient_slot.defvjp(_slot_fwd, _slot_bwd)


def append(sources, slots, source, *, head_major=False, row_major_slot=False):
  if source.ndim == 5:
    # The O projection produced [B, block, H, tile, D] directly. Retain the
    # logical slot shape for the original reverse accumulation and router.
    batch, blocks, heads, tile, width = source.shape
    slot_source = source.swapaxes(2, 3).reshape(batch, blocks * tile, heads, width)
    if row_major_slot:
      slot_source = row_major(slot_source)
    return (*sources, row_major(source)), (*slots, _gradient_slot(slot_source))
  if head_major and source.shape[1] % 8 == 0:
    def pack(x):
      batch, length, heads, width = x.shape
      tiled = x.reshape(batch, length // 8, 8, heads, width)
      return (_row_major_local(tiled.swapaxes(2, 3)),)

    stored = _shard(pack, (source,), (0,), ((0, 5),))[0]
    slot_source = row_major(source) if row_major_slot else source
    return (*sources, stored), (*slots, _gradient_slot(slot_source))
  source = row_major(source)
  return (*sources, source), (*slots, _gradient_slot(source))


def _forward_kernel(count, heads, routes, head_major, *refs):
  source_refs = refs[:count]
  gate_ref, out_ref = refs[count:]
  tokens = gate_ref.shape[0]
  gates = gate_ref[...].astype(jnp.float32)
  sums = [jnp.zeros((tokens, out_ref.shape[-1]), jnp.float32) for _ in range(routes)]
  for j, source_ref in enumerate(source_refs):
    source = source_ref[...].astype(jnp.float32)
    source_gates = jax.lax.slice_in_dim(gates, j, j + 1, axis=1).reshape(tokens, routes * heads)
    for c in range(routes):
      gate = jax.lax.slice_in_dim(source_gates, c * heads, (c + 1) * heads, axis=1)
      if head_major:
        sums[c] += jnp.sum(source * gate.T[..., None], axis=0)
      else:
        sums[c] += jnp.sum(source * gate[..., None], axis=1)
  out_ref[...] = jnp.stack(sums, axis=1).astype(out_ref.dtype)


def _backward_kernel(count, heads, routes, head_major, packed_gate_grad, *refs):
  sources = refs[:count]
  previous = refs[count:2 * count]
  gate_ref, dout_ref = refs[2 * count:2 * count + 2]
  outputs = refs[2 * count + 2:-1]
  dgate_ref = refs[-1]
  tokens = gate_ref.shape[0]
  gates = gate_ref[...].astype(jnp.float32)
  dout = dout_ref[...].astype(jnp.float32)
  gate_grads = []
  for j, (source_ref, previous_ref, out_ref) in enumerate(zip(sources, previous, outputs)):
    source = source_ref[...].astype(jnp.float32)
    contribution = jnp.zeros(out_ref.shape, jnp.float32)
    per_route = []
    source_gates = jax.lax.slice_in_dim(gates, j, j + 1, axis=1).reshape(tokens, routes * heads)
    for c in range(routes):
      adjoint = jax.lax.slice_in_dim(dout, c, c + 1, axis=1)
      gate = jax.lax.slice_in_dim(source_gates, c * heads, (c + 1) * heads, axis=1)
      contribution += gate[..., None] * adjoint
      if head_major:
        gate_grad = jnp.sum(source * adjoint.reshape(1, tokens, -1), axis=-1)
        per_route.append(gate_grad if packed_gate_grad else gate_grad.T)
      else:
        per_route.append(jnp.sum(source * adjoint, axis=-1))
    # Match the source dtype's accumulation in the unfused VJP.
    out_ref[...] = previous_ref[...] + contribution.astype(out_ref.dtype)
    if packed_gate_grad:
      gate_grads.append(jnp.stack(per_route))
    else:
      gate_grads.append(jnp.concatenate(per_route, axis=1))
  source_axis = 0 if packed_gate_grad else 1
  dgate_ref[...] = jnp.stack(gate_grads, axis=source_axis).reshape(dgate_ref.shape).astype(dgate_ref.dtype)


def _specs(sources, gates, tile, head_major):
  heads, width = sources[0].shape[1], sources[0].shape[-1]
  _, count, packed_routes = gates.shape
  routes = packed_routes // heads
  row = pl.BlockSpec((tile, heads, width), lambda t: (t, 0, 0))
  source = pl.BlockSpec((None, heads, tile, width), lambda t: (t, 0, 0, 0)) if head_major else row
  gate = pl.BlockSpec((tile, count, packed_routes), lambda t: (t, 0, 0))
  mix = pl.BlockSpec((tile, routes, width), lambda t: (t, 0, 0))
  return heads, routes, row, source, gate, mix


def _params():
  return pltpu.CompilerParams(dimension_semantics=("parallel",), vmem_limit_bytes=60 * 1024 * 1024)


def _forward(sources, gates, tile, interpret, head_major):
  count = len(sources)
  tokens, width = gates.shape[0], sources[0].shape[-1]
  heads, routes, _, source, gate, mix = _specs(sources, gates, tile, head_major)
  return pl.pallas_call(
      functools.partial(_forward_kernel, count, heads, routes, head_major),
      grid=(tokens // tile,), in_specs=[source] * count + [gate], out_specs=mix,
      out_shape=jax.ShapeDtypeStruct((tokens, routes, width), sources[0].dtype),
      compiler_params=_params(), interpret=interpret,
  )(*sources, gates)


def _backward(sources, slots, gates, dout, tile, interpret, head_major, packed_gate_grad):
  count = len(sources)
  heads, routes, row, source, gate, mix = _specs(sources, gates, tile, head_major)
  blocks = gates.shape[0] // tile
  if packed_gate_grad:
    # Flatten [head, token] so the BF16 DMA window is contiguous and 128-wide.
    dgate_spec = pl.BlockSpec((None, count, routes, heads * tile), lambda t: (t, 0, 0, 0))
    dgate_shape = (blocks, count, routes, heads * tile)
  else:
    dgate_spec, dgate_shape = gate, gates.shape
  results = pl.pallas_call(
      functools.partial(_backward_kernel, count, heads, routes, head_major, packed_gate_grad),
      grid=(blocks,),
      in_specs=[source] * count + [row] * count + [gate, mix], out_specs=[row] * count + [dgate_spec],
      out_shape=[jax.ShapeDtypeStruct(x.shape, x.dtype) for x in slots]
      + [jax.ShapeDtypeStruct(dgate_shape, gates.dtype)],
      compiler_params=_params(), interpret=interpret,
  )(*sources, *slots, gates, dout)
  dgates = results[-1]
  if packed_gate_grad:
    dgates = dgates.reshape(blocks, count, routes, heads, tile).transpose(0, 4, 1, 2, 3)
    dgates = dgates.reshape(gates.shape)
  return tuple(results[:-1]), dgates


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7))
def _read(sources, slots, gates, forward_tile, backward_tile, interpret, head_major, packed_gate_grad):
  return _forward(sources, gates, forward_tile, interpret, head_major), slots


def _read_fwd(sources, slots, gates, forward_tile, backward_tile, interpret, head_major, packed_gate_grad):
  return (_forward(sources, gates, forward_tile, interpret, head_major), slots), (sources, gates)


def _read_bwd(forward_tile, backward_tile, interpret, head_major, packed_gate_grad, residual, cotangents):
  sources, gates = residual
  dout, dslots = cotangents
  dslots, dgates = _backward(
      sources, tuple(_row_major_local(x) for x in dslots), gates, _row_major_local(dout),
      backward_tile, interpret, head_major, packed_gate_grad,
  )
  # The slot's custom transpose returns the combined cotangent to the source.
  return None, dslots, dgates


_read.defvjp(_read_fwd, _read_bwd)


def read(weights, sources, slots, *, forward_tile=8, head_major=False, packed_gate_grad=False, interpret=False):
  """Read [batch, time, route, source, head] weights over raw [B,T,H,D] sources."""
  routes, count, heads = weights.shape[-3:]
  weights = jnp.moveaxis(weights, -3, -2)
  sources = tuple(jax.lax.stop_gradient(source) for source in sources)
  head_major = head_major and weights.shape[1] % 8 == 0
  if head_major and forward_tile != 8:
    raise ValueError("Packed head history requires forward tile 8")

  def local(gates, xs, gs):
    batch, length, _, width = gs[0].shape
    tokens = batch * length
    source_shape = (tokens // 8, heads, 8, width) if head_major else (tokens, heads, width)
    values = tuple(x.reshape(source_shape) for x in xs)
    accumulators = tuple(g.reshape(tokens, heads, width) for g in gs)
    out, accumulators = _read(
        values, accumulators, _row_major_local(gates.reshape(tokens, count, routes * heads)),
        _tile(tokens, forward_tile), _tile(tokens, 8), interpret, head_major,
        packed_gate_grad and head_major,
    )
    return (out.reshape(batch, length, routes, width), *(
        g.reshape(batch, length, heads, width) for g in accumulators))

  out = _shard(local, (weights, sources, slots), (0, 0, 0), ((0, 4),) * (1 + count))
  return out[0], tuple(out[1:])
