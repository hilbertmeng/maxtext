# Copyright 2023–2026 Google LLC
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

"""Pure functions extracted from AI-Hypercomputer/maxtext@ba1f5ecc715c9ee922909cd51be42cb6d24a9d5d
src/maxtext/trainers/post_train/distillation/distillation_utils.py for the shared-weight Linen scan.
"""

import jax
import jax.numpy as jnp
import optax


def compute_schedule(
    step: jax.Array,
    max_steps: int,
    start_value: float,
    end_value: float | None,
    schedule_type: str,
) -> jax.Array:
  """Computes a scheduled value based on training progress.

  Args:
    step: Current training step as a JAX array.
    max_steps: Total number of training steps.
    start_value: Value at the beginning of training.
    end_value: Value at the end of training. If None, returns start_value.
    schedule_type: One of "constant", "linear", or "cosine".

  Returns:
    The scheduled value as a JAX scalar.
  """
  if end_value is None or schedule_type == "constant":
    return jnp.array(start_value, dtype=jnp.float32)

  progress = jnp.clip(step.astype(jnp.float32) / max_steps, 0.0, 1.0)

  if schedule_type == "linear":
    return start_value + (end_value - start_value) * progress
  elif schedule_type == "cosine":
    return end_value + (start_value - end_value) * 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
  else:
    raise ValueError(f"Unsupported schedule_type: {schedule_type!r}. Must be 'constant', 'linear', or 'cosine'.")


def _masked_sum(values: jax.Array, mask: jax.Array) -> jax.Array:
  """Sums `values * mask`, avoiding `inf * 0 = NaN` at positions where `mask == 0`."""
  return jnp.sum(jnp.where(mask > 0, values, 0.0) * mask)


def _kl_divergence_with_log_targets(log_predictions: jax.Array, log_targets: jax.Array) -> jax.Array:
  """Computes KL(exp(log_targets) || exp(log_predictions)), masking -inf log targets.

  Older optax releases (<= 0.2.7) compute ``exp(log_targets) * (log_targets - log_predictions)``
  directly, which yields ``0 * -inf = NaN`` in both forward values and gradients when any
  target logit is ``-inf`` (e.g. masked vocabulary tokens under reverse KL).
  """
  is_zero_target = jnp.isneginf(log_targets)
  safe_log_targets = jnp.where(is_zero_target, 0.0, log_targets)
  safe_log_predictions = jnp.where(is_zero_target, 0.0, log_predictions)
  return jnp.sum(
      jnp.where(is_zero_target, 0.0, jnp.exp(safe_log_targets) * (safe_log_targets - safe_log_predictions)),
      axis=-1,
  )


def _logit_loss_sums(
    s_logits: jax.Array,
    t_logits: jax.Array,
    targets: jax.Array,
    mask: jax.Array,
    temperature: jax.Array,
    *,
    unit_temperature: bool,
    zero_hard_loss_weight: bool,
    reverse_kl_weight: float = 0.0,
    kl_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Masked sums of (KL at T, KL at T=1, student CE, teacher CE) over full-vocabulary logits.

  Args:
    s_logits: Student logits, [batch, seq, vocab].
    t_logits: Teacher logits, [batch, seq, vocab]. No gradient flows into them.
    targets: Integer targets, [batch, seq].
    mask: Validity mask, [batch, seq].
    temperature: Softmax temperature for the soft loss.
    unit_temperature: True if the temperature is 1 for the whole run; the T=1 KL
      metric then equals the soft KL and is not recomputed.
    zero_hard_loss_weight: True if the hard (student CE) loss has weight 0 for the
      whole run; the student CE is then a metric only and gets no backward pass.
    reverse_kl_weight: Weight w of the reverse KL(S || T) in the soft loss
      (1 - w) * KL(T || S) + w * KL(S || T), both at `temperature`. 0 (default)
      is the plain forward KL. The T=1 KL metric is always the forward KL.
    kl_mask: Optional mask [batch, seq] applied only to `kl_soft_sum` (defaults to `mask`).
      The T=1 KL metric and CE losses always use `mask`.

  Returns:
    (kl_at_T_sum, kl_T1_sum, student_ce_sum, teacher_ce_sum).
  """
  valid = (mask > 0)[..., None]
  s = jnp.where(valid, s_logits.astype(jnp.float32), 0.0)
  t = jnp.where(valid, jax.lax.stop_gradient(t_logits).astype(jnp.float32), 0.0)
  log_s_t = jax.nn.log_softmax(s / temperature, axis=-1)
  log_t_t = jax.nn.log_softmax(t / temperature, axis=-1)
  if reverse_kl_weight >= 1.0:
    kl_soft_pos = _kl_divergence_with_log_targets(log_t_t, log_s_t)
    forward_kl_pos = (
        _kl_divergence_with_log_targets(jax.lax.stop_gradient(log_s_t), log_t_t) if unit_temperature else None
    )
  else:
    forward_kl_pos = _kl_divergence_with_log_targets(log_s_t, log_t_t)
    if reverse_kl_weight > 0.0:
      reverse_kl_pos = _kl_divergence_with_log_targets(log_t_t, log_s_t)
      kl_soft_pos = (1.0 - reverse_kl_weight) * forward_kl_pos + reverse_kl_weight * reverse_kl_pos
    else:
      kl_soft_pos = forward_kl_pos
  kl_weights = mask if kl_mask is None else kl_mask
  kl_soft_sum = _masked_sum(kl_soft_pos, kl_weights)
  if unit_temperature:
    assert forward_kl_pos is not None
    kl_t1_sum = jax.lax.stop_gradient(_masked_sum(forward_kl_pos, mask))
  else:
    log_s_1 = jax.nn.log_softmax(jax.lax.stop_gradient(s), axis=-1)
    log_t_1 = jax.nn.log_softmax(t, axis=-1)
    kl_t1_sum = _masked_sum(_kl_divergence_with_log_targets(log_s_1, log_t_1), mask)
  s_for_ce = jax.lax.stop_gradient(s) if zero_hard_loss_weight else s
  ce_student_sum = _masked_sum(optax.softmax_cross_entropy_with_integer_labels(logits=s_for_ce, labels=targets), mask)
  ce_teacher_sum = _masked_sum(optax.softmax_cross_entropy_with_integer_labels(logits=t, labels=targets), mask)
  return kl_soft_sum, kl_t1_sum, ce_student_sum, ce_teacher_sum
