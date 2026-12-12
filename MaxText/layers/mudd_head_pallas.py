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


def append(sources, slots, source, *, defer=False, interpret=False):
  source = row_major(source)
  if defer:
    return (*sources, source), _register_source(slots, source, len(sources), interpret)
  return (*sources, source), (*slots, _gradient_slot(source))


def _forward_kernel(count, heads, routes, *refs):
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
      sums[c] += jnp.sum(source * gate[..., None], axis=1)
  out_ref[...] = jnp.stack(sums, axis=1).astype(out_ref.dtype)


def _backward_kernel(count, heads, routes, *refs):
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
    contribution = jnp.zeros_like(source)
    per_route = []
    source_gates = jax.lax.slice_in_dim(gates, j, j + 1, axis=1).reshape(tokens, routes * heads)
    for c in range(routes):
      adjoint = jax.lax.slice_in_dim(dout, c, c + 1, axis=1)
      gate = jax.lax.slice_in_dim(source_gates, c * heads, (c + 1) * heads, axis=1)
      contribution += gate[..., None] * adjoint
      per_route.append(jnp.sum(source * adjoint, axis=-1))
    # Match the source dtype's accumulation in the unfused VJP.
    out_ref[...] = previous_ref[...] + contribution.astype(out_ref.dtype)
    gate_grads.append(jnp.concatenate(per_route, axis=1))
  dgate_ref[...] = jnp.stack(gate_grads, axis=1).reshape(dgate_ref.shape).astype(dgate_ref.dtype)


def _specs(sources, gates, tile):
  _, heads, width = sources[0].shape
  _, count, packed_routes = gates.shape
  routes = packed_routes // heads
  row = pl.BlockSpec((tile, heads, width), lambda t: (t, 0, 0))
  gate = pl.BlockSpec((tile, count, packed_routes), lambda t: (t, 0, 0))
  mix = pl.BlockSpec((tile, routes, width), lambda t: (t, 0, 0))
  return heads, routes, row, gate, mix


def _params():
  return pltpu.CompilerParams(dimension_semantics=("parallel",), vmem_limit_bytes=60 * 1024 * 1024)


def _forward(sources, gates, tile, interpret):
  count = len(sources)
  tokens, _, width = sources[0].shape
  heads, routes, row, gate, mix = _specs(sources, gates, tile)
  return pl.pallas_call(
      functools.partial(_forward_kernel, count, heads, routes),
      grid=(tokens // tile,), in_specs=[row] * count + [gate], out_specs=mix,
      out_shape=jax.ShapeDtypeStruct((tokens, routes, width), sources[0].dtype),
      compiler_params=_params(), interpret=interpret,
  )(*sources, gates)


def _backward(sources, slots, gates, dout, tile, interpret):
  count = len(sources)
  heads, routes, row, gate, mix = _specs(sources, gates, tile)
  results = pl.pallas_call(
      functools.partial(_backward_kernel, count, heads, routes),
      grid=(sources[0].shape[0] // tile,),
      in_specs=[row] * (2 * count) + [gate, mix], out_specs=[row] * count + [gate],
      out_shape=[jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (*slots, gates)],
      compiler_params=_params(), interpret=interpret,
  )(*sources, *slots, gates, dout)
  return tuple(results[:-1]), results[-1]


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _read(sources, slots, gates, tile, interpret):
  return _forward(sources, gates, tile, interpret), slots


def _read_fwd(sources, slots, gates, tile, interpret):
  return (_forward(sources, gates, tile, interpret), slots), (sources, gates)


def _read_bwd(tile, interpret, residual, cotangents):
  sources, gates = residual
  dout, dslots = cotangents
  dslots, dgates = _backward(
      sources, tuple(_row_major_local(x) for x in dslots), gates, _row_major_local(dout), tile, interpret,
  )
  # The slot's custom transpose returns the combined cotangent to the source.
  return None, dslots, dgates


_read.defvjp(_read_fwd, _read_bwd)


def read(weights, sources, slots, *, defer=False, interpret=False):
  """Read [batch, time, route, source, head] weights over raw [B,T,H,D] sources."""
  routes, count, heads = weights.shape[-3:]
  weights = jnp.moveaxis(weights, -3, -2)
  sources = tuple(jax.lax.stop_gradient(source) for source in sources)
  if defer:
    gates = weights.reshape(*weights.shape[:2], count, routes * heads)
    return _read_deferred(gates, sources, slots, interpret)

  def local(gates, xs, gs):
    batch, length, _, width = xs[0].shape
    tokens = batch * length
    values = tuple(x.reshape(tokens, heads, width) for x in xs)
    accumulators = tuple(g.reshape(tokens, heads, width) for g in gs)
    out, accumulators = _read(
        values, accumulators, _row_major_local(gates.reshape(tokens, count, routes * heads)),
        _tile(tokens, 8), interpret,
    )
    return (out.reshape(batch, length, routes, width), *(
        g.reshape(batch, length, heads, width) for g in accumulators))

  out = _shard(local, (weights, sources, slots), (0, 0, 0), ((0, 4),) * (1 + count))
  return out[0], tuple(out[1:])


def reader_slots(x, heads, readers):
  """Reserve cotangent-only slots for each pending reader's dout and gates."""
  batch, length, width = x.shape
  dout = jnp.zeros((batch, length, 4, width), x.dtype)
  return tuple(
      value
      for count in range(1, readers + 1)
      for value in (dout, jnp.zeros((batch, length, count, 4 * heads), jnp.float32))
  )


def _read_values(gates, sources, interpret):
  def local(gates, sources):
    batch, length, count, packed = gates.shape
    tokens = batch * length
    values = tuple(value.reshape(tokens, *value.shape[-2:]) for value in sources)
    out = _forward(
        values, _row_major_local(gates.reshape(tokens, count, packed)), _tile(tokens, 8), interpret,
    )
    return (out.reshape(batch, length, *out.shape[-2:]),)

  return _shard(local, (gates, sources), (0, 0), ((0, 4),))[0]


def _gate_gradient_kernel(heads, routes, *refs):
  sources, dout_ref, dgate_ref = refs[:-2], refs[-2], refs[-1]
  dout = dout_ref[...].astype(jnp.float32)
  gate_grads = []
  for source_ref in sources:
    source = source_ref[...].astype(jnp.float32)
    per_route = []
    for route in range(routes):
      adjoint = jax.lax.slice_in_dim(dout, route, route + 1, axis=1)
      per_route.append(jnp.sum(source * adjoint, axis=-1))
    gate_grads.append(jnp.concatenate(per_route, axis=1))
  dgate_ref[...] = jnp.stack(gate_grads, axis=1).reshape(dgate_ref.shape).astype(dgate_ref.dtype)


def _gate_gradient(gates, sources, dout, interpret):
  def local(sources, dout):
    batch, length, routes, width = dout.shape
    tokens = batch * length
    heads = sources[0].shape[-2]
    count = len(sources)
    tile = _tile(tokens, 8)
    row = pl.BlockSpec((tile, heads, width), lambda t: (t, 0, 0))
    mix = pl.BlockSpec((tile, routes, width), lambda t: (t, 0, 0))
    gate = pl.BlockSpec((tile, count, routes * heads), lambda t: (t, 0, 0))
    dgates = pl.pallas_call(
        functools.partial(_gate_gradient_kernel, heads, routes),
        grid=(tokens // tile,), in_specs=[row] * count + [mix], out_specs=gate,
        out_shape=jax.ShapeDtypeStruct((tokens, count, routes * heads), gates.dtype),
        compiler_params=_params(), interpret=interpret,
    )(
        *(source.reshape(tokens, heads, width) for source in sources),
        _row_major_local(dout.reshape(tokens, routes, width)),
    )
    return (dgates.reshape(batch, length, count, routes * heads),)

  return _shard(local, (sources, dout), (0, 0), ((0, 4),))[0]


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _read_deferred(gates, sources, slots, interpret):
  return _read_values(gates, sources, interpret), slots[2:]


def _read_deferred_fwd(gates, sources, slots, interpret):
  return _read_deferred(gates, sources, slots, interpret), (gates, sources)


def _read_deferred_bwd(interpret, residual, cotangents):
  gates, sources = residual
  dout, pending = cotangents
  dgates = _gate_gradient(gates, sources, dout, interpret)
  return dgates, None, (dout, gates.astype(jnp.float32), *pending)


_read_deferred.defvjp(_read_deferred_fwd, _read_deferred_bwd)


def _source_gradient_kernel(*refs):
  *readers, out_ref = refs
  tokens, heads, width = out_ref.shape
  combined = jnp.zeros((tokens, heads, width), out_ref.dtype)
  for dout_ref, gate_ref in zip(readers[::2], readers[1::2]):
    dout = dout_ref[...].astype(jnp.float32)
    gates = gate_ref[...].astype(jnp.float32)
    contribution = jnp.zeros((tokens, heads, width), jnp.float32)
    for route in range(dout.shape[1]):
      adjoint = jax.lax.slice_in_dim(dout, route, route + 1, axis=1)
      gate = jax.lax.slice_in_dim(gates, route * heads, (route + 1) * heads, axis=1)
      contribution += gate[..., None] * adjoint
    # Each reader narrows its contribution, then adds in source dtype.
    combined = combined + contribution.astype(out_ref.dtype)
  out_ref[...] = combined


def _source_gradient(pending, source_index, dtype, interpret):
  # The original history cotangent is threaded from the last reader to the first.
  douts = tuple(reversed(pending[::2]))
  gates = tuple(reversed(pending[1::2]))

  def local(douts, gates):
    batch, length, routes, width = douts[0].shape
    tokens = batch * length
    packed = gates[0].shape[-1]
    heads = packed // routes
    tile = _tile(tokens, 8)
    row = pl.BlockSpec((tile, heads, width), lambda t: (t, 0, 0))
    mix = pl.BlockSpec((tile, routes, width), lambda t: (t, 0, 0))
    gate = pl.BlockSpec((tile, packed), lambda t: (t, 0))
    operands = []
    for dout, reader_gates in zip(douts, gates):
      operands.append(_row_major_local(dout.reshape(tokens, routes, width)))
      operands.append(_row_major_local(reader_gates[:, :, source_index, :].reshape(tokens, packed)))
    gradient = pl.pallas_call(
        _source_gradient_kernel, grid=(tokens // tile,),
        in_specs=[spec for _ in douts for spec in (mix, gate)], out_specs=row,
        out_shape=jax.ShapeDtypeStruct((tokens, heads, width), dtype),
        compiler_params=_params(), interpret=interpret,
    )(*operands)
    return (gradient.reshape(batch, length, heads, width),)

  return _shard(local, (douts, gates), (0, 0), ((0, 4),))[0]


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def _register_source(pending, source, source_index, interpret):
  return pending


def _register_source_fwd(pending, source, source_index, interpret):
  return pending, jnp.zeros((), source.dtype)


def _register_source_bwd(source_index, interpret, source_dtype, pending):
  return pending, _source_gradient(pending, source_index, source_dtype.dtype, interpret)


_register_source.defvjp(_register_source_fwd, _register_source_bwd)
