# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reference for numerical tests and single-device ragged_dot timing only.

Extracted from AI-Hypercomputer/maxtext@ba1f5ecc715c9ee922909cd51be42cb6d24a9d5d
src/maxtext/m3/models/granitemoe/modeling_granitemoe.py. No NNX dependencies.
Only the default local ragged_dot path is included, with no capacity limits.
"""
from types import SimpleNamespace
import jax
import jax.numpy as jnp

m3_moe = SimpleNamespace(SHARDED_EXECUTOR_KINDS=("gmm_v2", "tokamax"))


def _local_ragged_swiglu(
    x_tokens: jax.Array,
    top_k_indices: jax.Array,
    top_k_weights: jax.Array,
    gu_w: jax.Array,
    down_w: jax.Array,
    *,
    expert_offset: jax.Array | int,
    num_local_experts: int,
    top_k: int,
    precision: jax.lax.Precision,
    backend: str = "ragged_dot",
    is_tpu: bool = False,
    capacity_factor: float = -1.0,
    ragged_buffer_factor: float = -1.0,
    use_ragged_sort: bool = False,
    num_total_experts: int | None = None,
) -> jax.Array:
  """Executes SwiGLU grouped matmul for experts `[expert_offset, expert_offset + num_local_experts)`."""
  dt = x_tokens.dtype
  num_tokens, hidden_size = x_tokens.shape
  total_slots = num_tokens * top_k

  flat_idx = top_k_indices.reshape(total_slots)
  flat_w = top_k_weights.astype(dt).reshape(total_slots)

  local_idx = flat_idx - expert_offset
  is_local = (local_idx >= 0) & (local_idx < num_local_experts)
  safe_local_idx = jnp.where(is_local, local_idx, 0).astype(jnp.int32)
  n_tot = num_total_experts if num_total_experts is not None else num_local_experts
  if capacity_factor > 0.0:
    cap = max(1, int(math.ceil((total_slots / n_tot) * capacity_factor)))
    is_local = m3_moe.truncate_slots_by_capacity(safe_local_idx, is_local, num_experts=num_local_experts, expert_cap=cap)
  if ragged_buffer_factor > 0.0:
    buf_cap = max(1, int(math.ceil((total_slots * num_local_experts / n_tot) * ragged_buffer_factor)))
    is_local = m3_moe.truncate_slots_by_buffer(safe_local_idx, is_local, num_experts=num_local_experts, buf_cap=buf_cap)
  bucket = jnp.where(is_local, safe_local_idx, num_local_experts)
  masked_w = jnp.where(is_local, flat_w, jnp.zeros_like(flat_w))

  perm = jnp.argsort(bucket, stable=True)
  inv_perm = jnp.argsort(perm)
  sorted_valid = is_local[perm][:, None]
  group_sizes = jnp.bincount(safe_local_idx, weights=is_local.astype(jnp.int32), length=num_local_experts).astype(
      jnp.int32
  )
  # Explicitly zero non-local tail rows [sum(group_sizes):total_slots] on both inputs and outputs of
  # `jax.lax.ragged_dot`: on TPU XLA, `ragged-dot` lhs VJP does not zero rows past `sum(group_sizes)`.
  zero_scalar = jnp.zeros((), dtype=dt)
  if use_ragged_sort:
    slot_rows = jnp.repeat(x_tokens, top_k, axis=0)
    valid_count = jnp.sum(group_sizes)
    sorted_rows = m3_moe.permute_ragged_rows(slot_rows, perm, valid_count, use_ragged_sort=True, is_tpu=is_tpu)
    sorted_x = jnp.where(sorted_valid, sorted_rows, zero_scalar)
  else:
    token_positions = perm // top_k
    sorted_x = jnp.where(sorted_valid, x_tokens[token_positions], zero_scalar)

  gu = gu_w.astype(dt)
  dn = down_w.astype(dt)
  if backend in m3_moe.SHARDED_EXECUTOR_KINDS:
    gate = m3_moe.grouped_matmul(
        sorted_x, gu[:, :, 0, :], group_sizes, backend=backend, is_tpu=is_tpu, precision=precision
    )
    up = m3_moe.grouped_matmul(sorted_x, gu[:, :, 1, :], group_sizes, backend=backend, is_tpu=is_tpu, precision=precision)
    act = jnp.where(sorted_valid, jax.nn.silu(gate) * up, zero_scalar)
    sorted_out = m3_moe.grouped_matmul(act, dn, group_sizes, backend=backend, is_tpu=is_tpu, precision=precision)
  else:
    gate = jax.lax.ragged_dot(
        sorted_x,
        gu[:, :, 0, :],
        group_sizes=group_sizes,
        preferred_element_type=dt,
        precision=precision,
    )
    up = jax.lax.ragged_dot(
        sorted_x,
        gu[:, :, 1, :],
        group_sizes=group_sizes,
        preferred_element_type=dt,
        precision=precision,
    )
    act = jnp.where(sorted_valid, jax.nn.silu(gate) * up, zero_scalar)
    sorted_out = jax.lax.ragged_dot(
        act,
        dn,
        group_sizes=group_sizes,
        preferred_element_type=dt,
        precision=precision,
    )
  sorted_out = jnp.where(sorted_valid, sorted_out, zero_scalar)
  if use_ragged_sort:
    unsorted_rows = m3_moe.unpermute_ragged_rows(sorted_out, inv_perm, total_slots, use_ragged_sort=True, is_tpu=is_tpu)
  else:
    unsorted_rows = sorted_out[inv_perm]
  unsorted_out = unsorted_rows * masked_w[:, None]
  return jnp.sum(unsorted_out.reshape(num_tokens, top_k, hidden_size), axis=1)


def compute_granitemoe_lb_loss(
    router_logits: jax.Array,
    num_experts: int,
    top_k: int,
    attention_mask: jax.Array | None = None,
) -> jax.Array:
  """Switch Transformer load-balancing loss matching HF `modeling_granitemoe.load_balancing_loss_func`.

  Note: `tokens_per_expert` divides by `num_valid_tokens` (NOT `num_valid_tokens * top_k`), so
  `sum_e f_e = top_k` and uniform routing over `num_experts` yields `aux_loss = top_k`.

  Args:
    router_logits: Stacked router logits of shape `(num_layers, batch, seq_len, num_experts)` or `(L, T, E)`.
    num_experts: Number of routed experts (`E`).
    top_k: Number of experts selected per token (`k`).
    attention_mask: Optional mask of shape `(batch, seq_len)` where non-zero marks valid tokens.

  Returns:
    Scalar `float32` unscaled load-balancing auxiliary loss.
  """
  num_layers = router_logits.shape[0]
  logits_3d = router_logits.reshape(num_layers, -1, num_experts).astype(jnp.float32)
  num_tokens = logits_3d.shape[1]

  routing_weights = jax.nn.softmax(logits_3d, axis=-1)
  _, selected_experts = jax.lax.top_k(routing_weights, top_k)
  expert_mask = jax.nn.one_hot(selected_experts, num_experts, dtype=jnp.float32)  # (L, T, k, E)

  if attention_mask is None:
    denom = jnp.asarray(max(num_layers * num_tokens, 1), dtype=jnp.float32)
    tokens_per_expert = jnp.sum(expert_mask, axis=(0, 1, 2)) / denom
    router_prob_per_expert = jnp.sum(routing_weights, axis=(0, 1)) / denom
  else:
    valid_2d = (attention_mask.reshape(1, num_tokens) != 0).astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(valid_2d) * float(num_layers), 1.0)
    tokens_per_expert = jnp.sum(expert_mask * valid_2d[:, :, None, None], axis=(0, 1, 2)) / denom
    router_prob_per_expert = jnp.sum(routing_weights * valid_2d[:, :, None], axis=(0, 1)) / denom

  return (jnp.sum(tokens_per_expert * router_prob_per_expert) * float(num_experts)).astype(jnp.float32)
