"""Granite dropless local MoE with optional independent x/M IA3 adapters."""
from jax import lax
import jax
import jax.numpy as jnp

from layers import m3_permute


def dispatch(h, ids, wi, wo, tpu, alpha_x=None, alpha_m=None, shared_top=False, frozen=False, *, inverse=True, tile=512):
  """Dropless, local dispatch. No [tokens, experts, hidden] or gathered weight tensors."""
  flat = ids.reshape(-1)
  order = jnp.argsort(flat, stable=False)
  counts = jnp.bincount(flat, length=wi.shape[0])
  tokens = h.reshape(-1, h.shape[-1])
  if inverse:
    inv = jnp.zeros_like(order).at[order].set(jnp.arange(order.size), unique_indices=True)
    x = m3_permute._gather_repeat_permute_rows(tokens, order, inv, ids.shape[-1])
  else:
    x = tokens[order // ids.shape[-1]]

  def gmm(a, w):
    if tpu:
      from jax.experimental.pallas.ops.tpu import megablox
      return megablox.gmm(lhs=a, rhs=w, group_sizes=counts, tiling=(tile, 512, 512),
                           preferred_element_type=a.dtype)
    return lax.ragged_dot(a, w, counts)
  gate, up = jnp.split(gmm(x, wi), 2, -1)
  hidden = jax.nn.silu(gate) * up
  expert = flat[order]

  def project(alpha):
    scaled = hidden if alpha is None else (hidden * (1. + alpha)).astype(hidden.dtype)
    y = gmm(scaled, wo)
    if inverse:
      return m3_permute._permute_rows_with_inv(y, inv, order).reshape(*ids.shape, h.shape[-1])
    return jnp.zeros_like(y).at[order].set(y, unique_indices=True).reshape(*ids.shape, h.shape[-1])

  if alpha_x is None:
    return project(None), None
  if alpha_m is None:
    return project(alpha_x[expert]), None
  if shared_top:
    # Keep the second grouped down projection outside device control flow.
    # The frozen adapters are both exactly zero so both values agree in stage 1.
    return project(alpha_x[expert]), project(alpha_m[expert])
  # E retains the destination tag when x and M independently choose the same expert.
  to_memory = order % ids.shape[-1] >= ids.shape[-1]-2
  alpha = jnp.where(to_memory[:, None], alpha_m[expert], alpha_x[expert])
  out = project(alpha)
  return out[..., :-2, :], out[..., -2:, :]
