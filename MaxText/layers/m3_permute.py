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

"""Extracted from AI-Hypercomputer/maxtext@ba1f5ecc715c9ee922909cd51be42cb6d24a9d5d
src/maxtext/m3/core/moe.py. Kept only the row-permutation VJPs for Linen.
"""

import functools
import jax
import jax.numpy as jnp


@jax.custom_vjp
def _permute_rows_with_inv(inputs: jax.Array, perm: jax.Array, inv_perm: jax.Array) -> jax.Array:
  """Permutes axis 0 by bijection `perm` with gather-only inverse VJP reusing `inv_perm`."""
  del inv_perm
  return inputs[perm]


def _permute_rows_with_inv_fwd(
    inputs: jax.Array, perm: jax.Array, inv_perm: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  return inputs[perm], (perm, inv_perm)


def _permute_rows_with_inv_bwd(residuals: tuple[jax.Array, jax.Array], grad: jax.Array) -> tuple[jax.Array, None, None]:
  perm, inv_perm = residuals
  return _permute_rows_with_inv(grad, inv_perm, perm), None, None


_permute_rows_with_inv.defvjp(_permute_rows_with_inv_fwd, _permute_rows_with_inv_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _gather_repeat_permute_rows(inputs: jax.Array, perm: jax.Array, inv_perm: jax.Array, top_k: int) -> jax.Array:
  """Fuses `jnp.repeat(inputs, top_k, axis=0)[perm]` with a gather+sum VJP.

  Avoids materializing the `(num_tokens * top_k, d_dim)` repeated tensor in forward
  and replaces the default float scatter-add + backward argsort with a single gather
  using `inv_perm` followed by a contiguous `(num_tokens, top_k, ...)` reduction.
  """
  del inv_perm
  if top_k == 1:
    return inputs[perm]
  return inputs[perm // top_k]


def _gather_repeat_permute_rows_fwd(
    inputs: jax.Array, perm: jax.Array, inv_perm: jax.Array, top_k: int
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  return _gather_repeat_permute_rows(inputs, perm, inv_perm, top_k), (perm, inv_perm)


def _gather_repeat_permute_rows_bwd(
    top_k: int, residuals: tuple[jax.Array, jax.Array], grad: jax.Array
) -> tuple[jax.Array, None, None]:
  perm, inv_perm = residuals
  unsorted = _permute_rows_with_inv(grad, inv_perm, perm)
  if top_k == 1:
    return unsorted, None, None
  num_tokens = perm.shape[0] // top_k
  return jnp.sum(jnp.reshape(unsorted, (num_tokens, top_k, *grad.shape[1:])), axis=1), None, None


_gather_repeat_permute_rows.defvjp(_gather_repeat_permute_rows_fwd, _gather_repeat_permute_rows_bwd)
