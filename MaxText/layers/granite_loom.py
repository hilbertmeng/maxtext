"""Granite 3.1 Base GQA and Loom replacement with shared, frozen online teacher."""
from typing import Any, NamedTuple

import flax.linen as nn
import jax
from jax import lax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from layers import loomformer as loom
from layers import loom_pallas, m3_distill
from layers.granite_moe import dispatch


def norm(x, scale):
  y = x.astype(jnp.float32)
  return (y * lax.rsqrt(jnp.mean(y*y, -1, keepdims=True) + 1e-6) * scale).astype(x.dtype)


def base_attention(h, position, segments, params, cfg, lc, mesh):
  """HF split-half RoPE and inclusive causal attention with Granite's 1/64 multiplier."""
  d = cfg.head_dim
  angle = position[..., None, None] * cfg.rope_theta ** (-jnp.arange(0, d, 2, dtype=jnp.float32) / d)

  def project(name):
    y = (h @ params[name].astype(h.dtype)).reshape(*h.shape[:2], -1, d)
    if name == 'v':
      return y
    a, b = jnp.split(y, 2, -1)
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.concatenate((a*c-b*s, b*c+a*s), -1).astype(h.dtype)

  q, k, v = map(project, ('q', 'k', 'v'))
  q = q * 0.015625
  if lc.loom_splash and loom.is_tpu_target(cfg, mesh):
    out = loom_pallas.strict_causal_splash(q, k, v, segments, cfg, lc, mesh, include_self=True)
  else:
    out = jax.nn.dot_product_attention(q, k, v, scale=1., is_causal=True,
        mask=None if segments is None else segments[:, None, :, None] == segments[:, None, None, :])
  return out.reshape(h.shape) @ params['o'].astype(h.dtype)


def router_logits(h, router):
  # M3 GraniteMoeTopKRouter. BF16 dots can change which experts make the cut.
  return jnp.matmul(h.astype(jnp.float32), router.astype(jnp.float32), precision=lax.Precision.HIGHEST)


def router_kl(student_logits, teacher_logits):
  """T=1 KL(teacher || student) on every expert before top-k. All packed tokens are valid."""
  t = jax.nn.log_softmax(lax.stop_gradient(teacher_logits).astype(jnp.float32), axis=-1)
  s = jax.nn.log_softmax(student_logits.astype(jnp.float32), axis=-1)
  return jnp.mean(jnp.sum(jnp.exp(t) * (t - s), axis=-1))


def routing_stats(logits, selected):
  # Every packed token is valid. Reduce before leaving the scan to avoid storing L*B*T*E logits.
  count = jnp.bincount(selected.reshape(-1), length=logits.shape[-1])
  return count / logits[..., 0].size, jnp.mean(jax.nn.softmax(logits), axis=(0, 1))


def experts(h, weights, router_m, cfg, mesh, alpha_x=None, alpha_m=None, frozen=False, monitor=False):
  """D reweights all eight. E independently selects two out of 32, overlap permitted."""
  logits = router_logits(h, weights['router'])
  vals, main = lax.top_k(logits, cfg.num_experts_per_tok)
  ids = main
  if router_m is not None:
    ml = router_logits(h, router_m)
    if cfg.granite_arm == 'D':
      mv = jnp.take_along_axis(ml, main, axis=-1)
    else:
      mv, chosen = lax.top_k(ml, 2)
      ids = jnp.concatenate((main, chosen), -1)

  def local(x, indices, wi, wo, ax, am, frozen):
    return dispatch(x, indices, wi, wo, tpu, ax, am, cfg.granite_arm == 'D', frozen)

  tpu = loom.is_tpu_target(cfg, mesh)
  if tpu:
    from jax.experimental.shard_map import shard_map
    batch = nn.logical_to_mesh_axes(('activation_batch',))
    local = shard_map(local, mesh=mesh, in_specs=(batch, batch, P(), P(), P() if alpha_x is not None else None,
                      P() if alpha_m is not None else None, P()),
                      out_specs=(batch, batch if alpha_m is not None else None), check_rep=False)
  outputs, memory_outputs = local(h, ids, weights['wi'].astype(h.dtype), weights['wo'].astype(h.dtype),
                                  alpha_x, alpha_m, jnp.asarray(frozen))
  def combine(v, y):
    return jnp.einsum('btk,btkd->btd', jax.nn.softmax(v).astype(h.dtype), y)
  dx = combine(vals, outputs[..., :main.shape[-1], :])
  dm = None
  if router_m is not None:
    dm = combine(mv, memory_outputs)
  contribution = None
  if monitor:
    # Reuse the dispatched expert outputs. Preserve the actual mixture weights, including IA3.
    coeff = jnp.where(main == 21, jax.nn.softmax(vals).astype(h.dtype), 0)
    contribution = jnp.einsum('btk,btkd->btd', coeff, outputs[..., :main.shape[-1], :])
  return dx, dm, routing_stats(logits, main), main, contribution, logits


def last_health(x, top, contribution):
  """Pre-final-norm token tails and fixed-routing subtraction. The pack has no padding."""
  x, top, contribution = jax.tree.map(lax.stop_gradient, (x, top, contribution))
  x = x.astype(jnp.float32)
  delta = .22*contribution.astype(jnp.float32)
  power = jnp.mean(x*x, axis=-1)
  without = jnp.mean(jnp.square(x-delta), axis=-1)
  routed = jnp.any(top == 21, axis=-1)
  tail = power > 100.
  return {
      'last/rms': jnp.sqrt(jnp.mean(power)),
      'last/peak': jnp.sqrt(jnp.max(power)),
      'last/tail': jnp.mean(tail),
      'last/tail_power': jnp.mean(jnp.where(tail, power, 0.)) / jnp.maximum(jnp.mean(power), 1e-20),
      'last/e21_rate': jnp.mean(routed),
      'last/e21_tail': jnp.mean(routed & tail),
      'last/e21_rms': jnp.sqrt(jnp.mean(jnp.square(delta))),
      'last/without21_rms': jnp.sqrt(jnp.mean(without)),
      'last/without21_tail': jnp.mean(without > 100.),
  }


class Block(nn.Module):
  config: Any
  mesh: Any
  loom_cfg: Any
  quant: Any = None
  write_M: bool = True
  is_last_layer: bool = False
  observe: Any = None  # Optional read-only layer probe, outside the training scan.

  @nn.compact
  def __call__(self, carry, pos, seg, distill, attention_scale=0.22):
    cfg, lc = self.config, self.loom_cfg
    D, F, E = cfg.emb_dim, cfg.mlp_dim, cfg.num_experts
    arm = cfg.granite_arm
    x, memory, teacher = carry

    def weight(name, shape, axes, init=nn.initializers.zeros):
      return self.param(name, nn.with_logical_partitioning(init, axes), shape, cfg.weight_dtype)

    def matrix(name, a, b):
      return weight(name, (a, b), ('embed', None))

    kv = cfg.num_kv_heads * cfg.head_dim
    attn = {s: matrix('original_'+s, D, kv if s in ('k', 'v') else D) for s in 'qkvo'}
    weights = dict(router=matrix('router', D, E),
                   wi=weight('wi', (E, D, F*2), (None, 'embed', None)),
                   wo=weight('wo', (E, F, D), (None, None, 'embed')))
    ln1, ln2 = [weight(s, (D,), ('norm',), nn.initializers.ones) for s in ('ln1', 'ln2')]

    def original(z, alpha_x=None):
      delta = base_attention(norm(z, ln1), pos, seg, attn, cfg, lc, self.mesh)
      mid = z + 0.22 * delta
      y, _, lb, top, e21, logits = experts(norm(mid, ln2), weights, None, cfg, self.mesh,
                                    alpha_x=alpha_x, monitor=self.is_last_layer and arm in ('base', 'mha_ia3'))
      return mid + 0.22 * y, delta, lb, top, e21, logits

    zero = jnp.zeros((), jnp.float32)
    if arm in ('base', 'mha_ia3'):
      alpha = weight('alpha_x', (E, F), (None, 'embed')) if arm == 'mha_ia3' else None
      x, _, balance, top, e21, _ = original(x, alpha)
      stats = zero, balance, zero, zero
      return (x, memory, teacher), ((stats, last_health(x, top, e21)) if self.is_last_layer else stats)

    def target(z):
      out, delta, _, top, _, logits = original(z)
      return out, delta, top, logits if cfg.granite_router_kl else None
    def skip(z):
      dummy = jnp.zeros((*z.shape[:2], E), jnp.float32) if cfg.granite_router_kl else None
      return z, jnp.zeros_like(z), jnp.zeros((*z.shape[:2], cfg.num_experts_per_tok), jnp.int32), dummy
    teacher, target_dx, target_top, target_logits = jax.tree.map(
        lax.stop_gradient, lax.cond(distill, target, skip, teacher))
    delta, memory, attn_write = loom.LoomMHA(cfg, lc, self.mesh, write_M=self.write_M, name='loom_mha')(
        norm(x, ln1), pos, seg, memory, x.shape[1])
    mid = x + jnp.asarray(attention_scale, delta.dtype) * delta
    h = norm(mid, ln2)
    router_m = matrix('router_m', D, E) if self.write_M and arm in ('D', 'E') else None
    alpha_x = weight('alpha_x', (E, F), (None, 'embed'))
    alpha_m = weight('alpha_m', (E, F), (None, 'embed')) if router_m is not None else None
    dx, dm, balance, top, e21, main_logits = experts(h, weights, router_m, cfg, self.mesh, alpha_x, alpha_m, distill,
                                      monitor=self.is_last_layer and self.observe is None)
    x = mid + 0.22 * dx
    if self.write_M:
      init = nn.initializers.normal(lc.loom_init_std)
      src = norm(x, ln2) if arm == 'B' else h
      if arm in ('A', 'B'):
        gate, up = jnp.split(loom.dense_proj(2*lc.loom_ffn_m_dim, init, ('embed', None), cfg,
                                            name='memory_up')(src), 2, -1)
        dm = jax.nn.silu(gate) * up
      values = loom.dense_proj(D, init, (None, 'embed'), cfg, name='memory_out')(dm)
      values = values.reshape(*x.shape[:2], D//cfg.head_dim, cfg.head_dim)
      addresses = nn.gelu(loom.dense_proj(lc.loom_d_r, init, ('embed', None), cfg, name='ffn_W_w1')(src))
      writer = loom.MWrite(cfg, lc, up_lead_axis=None, name='ffn_m_write')
      fused = lc.loom_pallas and loom.is_tpu_target(cfg, self.mesh)
      if fused or self.observe is not None:
        ffn_write = writer.factors(values, src, addresses)
      if fused:
        memory = loom_pallas.write(memory, [attn_write, ffn_write],
            epsilon=1e-6, content_divisors=(None, 1.), forward_tile=128, reverse_tile=128,
            vmem_mib=lc.loom_pallas_vmem_mib)
      else:
        content, gate, key = attn_write
        key = loom.rms_norm_unit(key, 1e-6) * jax.nn.sigmoid(gate)[..., None]
        write = jnp.einsum('btnk,btnd->btkd', key, loom.rms_norm_unit(content, 1e-6))
        memory = (memory + write + writer(values, src, addresses)).astype(cfg.dtype)
    if self.observe is not None:
      return (x, memory, teacher), self.observe(
          carry, target_dx, delta, mid, x, teacher, memory, top, target_top,
          attn_write, ffn_write if self.write_M else None, attention_scale)
    def measure(_):
      a = target_dx.astype(jnp.float32)
      feature = jnp.mean(jnp.square(delta.astype(jnp.float32)-a)) / (jnp.mean(a*a)+1e-8)
      overlap = jnp.mean(jnp.any(top[..., :, None] == target_top[..., None, :], -1))
      route_loss = router_kl(main_logits, target_logits) if cfg.granite_router_kl else zero
      return feature, overlap, route_loss
    feature, overlap, route_loss = lax.cond(distill, measure, lambda _: (zero, zero, zero), None)
    stats = feature, balance, overlap, route_loss
    return (x, memory, teacher), ((stats, last_health(x, top, e21)) if self.is_last_layer else stats)


def logit_loss(student, teacher, table, labels, mask, active):
  """Chunk over time, preserving the sharded batch dimension. T=1 full-vocabulary forward KL."""
  b, length, d = student.shape
  chunk = min(64, length)
  assert length % chunk == 0

  def chunks(x):
    return x.reshape(b, -1, chunk, *x.shape[2:]).swapaxes(0, 1)

  def logits(h):
    return (h @ table.T).astype(jnp.float32) / 6.

  def step(tensors):
    xs, xt, y, w = tensors
    s = logits(xs)
    def distill(_):
      kl, _, ce, teacher_ce = m3_distill._logit_loss_sums(
          s, logits(xt), y, w, jnp.float32(1.), unit_temperature=True, zero_hard_loss_weight=False)
      return ce, kl, teacher_ce
    def hard(_):
      ce = -jnp.take_along_axis(jax.nn.log_softmax(s), y[..., None], axis=-1)[..., 0]
      return jnp.sum(w * ce), jnp.float32(0.), jnp.float32(0.)
    ce, kl, teacher_ce = lax.cond(active, distill, hard, None)
    correct = jnp.sum(w * (jnp.argmax(s, -1) == y))
    return jnp.stack([ce, kl, correct, teacher_ce])

  return jnp.sum(lax.map(jax.checkpoint(step), tuple(map(chunks, (student, teacher, labels, mask)))), axis=0)


class Decoder(nn.Module):
  config: Any
  shared_embedding: Any
  mesh: Any
  deep_embedding: Any = None
  quant: Any = None

  @nn.compact
  def __call__(self, decoder_input_tokens, decoder_positions, decoder_target_tokens=None,
               decoder_target_mask=None, decoder_segment_ids=None, deterministic=False,
               model_mode=None, granite_distill=False):
    cfg = self.config
    lc = loom.LoomConfig.from_config(cfg)
    lc.validate(cfg.num_query_heads, cfg.head_dim, cfg.emb_dim, cfg.num_kv_heads)
    if not cfg.scan_layers or cfg.param_scan_axis != 0 or cfg.granite_arm not in ('base', 'mha_ia3', 'A', 'B', 'D', 'E'):
      raise ValueError('Invalid Granite arm or scan configuration')
    x = self.shared_embedding(decoder_input_tokens) * 12.
    original_attention = cfg.granite_arm in ('base', 'mha_ia3')
    active = jnp.asarray(False if original_attention else granite_distill)
    memory = None if original_attention else loom.LoomEmbedWrite(cfg, lc, name='embed_write')(loom.rms_norm_unit(x, 1e-6))
    carry = (x, memory, lax.stop_gradient(x))
    layer = nn.remat(Block, prevent_cse=False) if cfg.remat_policy == 'full' else Block
    args = decoder_positions, decoder_segment_ids, active
    layers = loom.scan_loom_layers(self, cfg, layer, cfg.num_decoder_layers-1, 'layers', self.mesh, self.quant, lc)
    carry, stats = layers(carry, *args)
    last = layer(cfg, self.mesh, lc, write_M=False, is_last_layer=True, name='last_layer')
    (x, _, teacher), (end, health) = last(carry, *args)
    feat, (counts, prob), overlap, route_loss = jax.tree.map(
        lambda a, b: (a.sum(axis=0) + b) / cfg.num_decoder_layers, stats, end)
    # HF/M3: dot product after reducing over ALL layers. Uniform routing yields top_k.
    lb = cfg.num_experts * jnp.dot(counts, prob)
    scale = self.param('final_norm', nn.initializers.ones, (cfg.emb_dim,), cfg.weight_dtype)
    table = self.shared_embedding.embedding.astype(cfg.dtype)
    x = norm(x, scale)
    if decoder_target_tokens is None:
      return (x @ table.T).astype(jnp.float32) / 6.
    teacher = lax.stop_gradient(norm(teacher, scale))
    mask = (decoder_target_mask != 0).astype(jnp.float32)
    ce, kl, correct, teacher_ce = logit_loss(x, teacher, table, decoder_target_tokens, mask, active)
    health['distill/router_kl'] = route_loss
    return ce, kl, correct, teacher_ce, feat, lb, overlap, health


def group(path, arm, train_router=False):
  if arm == 'base':
    return 'base'
  name = path[-1]
  if arm == 'mha_ia3':
    if name in ('original_q', 'original_k', 'original_v', 'original_o'):
      return 'pretrained_mha'
    if name not in ('alpha_x', 'ln1', 'ln2', 'final_norm'):
      return 'frozen'
  if name.startswith('original_'):
    return 'teacher'
  if train_router and name == 'router':
    return 'main_router'
  if name in ('router', 'wi', 'wo', 'embedding'):
    return 'frozen'
  if name in ('alpha_x', 'alpha_m'):
    return 'adapter'
  if name in ('ln1', 'ln2', 'final_norm'):
    return 'norm'
  return 'new'


def labels(tree, arm, train_router=False):
  from flax.traverse_util import flatten_dict, unflatten_dict
  return unflatten_dict({p: group(p, arm, train_router) for p in flatten_dict(tree)})


class Recovery(NamedTuple):
  # Scalars in the optimizer checkpoint. A negative switch step means "still observing".
  ce_sum: Any
  tokens: Any
  initial_gap: Any
  last_gap: Any
  progress: Any
  streak: Any
  switch_step: Any

  @classmethod
  def initial(cls):
    z = jnp.float32(0.)
    return cls(z, z, z, z, z, jnp.int32(0), jnp.int32(-1))

  def active(self, step):
    return (self.switch_step < 0) | (step < self.switch_step)


class GraniteOptState(NamedTuple):
  inner: Any
  recovery: Recovery


def observe_gap(state, step, ce_difference_sum, tokens, cfg):
  """Update a token-weighted, non-overlapping window after a training batch."""
  next_step = jnp.asarray(step, jnp.int32) + 1
  total = state.ce_sum + ce_difference_sum
  count = state.tokens + tokens
  complete = (next_step % cfg.granite_recovery_window) == 0
  gap = total / jnp.maximum(count, 1.)
  target = cfg.granite_recovery_gap
  # A recovery may precede the end of warmup. Never take a log of a negative gap.
  initial = jnp.where(state.initial_gap > 0., state.initial_gap, jnp.maximum(gap, 2.*target))
  progress = jnp.clip(jnp.log(initial / jnp.maximum(gap, target)) / jnp.log(initial / target), 0., 1.)
  streak = jnp.where((count > 0) & (gap <= target), state.streak+1, 0)
  switch = jnp.where(streak >= cfg.granite_recovery_windows, next_step+cfg.granite_fade_steps, -1)
  finished = Recovery(jnp.float32(0.), jnp.float32(0.), initial, gap,
                      jnp.maximum(state.progress, progress), streak, switch)
  partial = state._replace(ce_sum=total, tokens=count)
  return jax.tree.map(lambda old,a,b: jnp.where(state.switch_step >= 0, old, jnp.where(complete,a,b)),
                      state, finished, partial)


def distill_weights(state, step, cfg):
  """Cosine by best completed log-gap progress, then fade the final KL weight to zero."""
  def anneal(initial, final, duration):
    return m3_distill.compute_schedule(state.progress, duration, initial, final, "cosine")
  alpha = anneal(cfg.granite_kl, .2, 1.)
  beta = anneal(cfg.granite_beta, 0., .8)
  remaining = (state.switch_step - step) / max(1, cfg.granite_fade_steps)
  fade = jnp.where(state.switch_step < 0, 1., jnp.clip(remaining, 0., 1.))
  return alpha*fade, beta*fade


def optimizer(cfg, schedule, wd):
  import optax
  from flax.traverse_util import flatten_dict, unflatten_dict
  decay = unflatten_dict({p: bool(v) and p[-1] not in ('ln1', 'ln2', 'final_norm', 'alpha_x', 'alpha_m')
                          for p, v in flatten_dict(wd).items()})
  def adam(lr):
    return optax.adamw(lr, b1=cfg.adam_b1, b2=cfg.adam_b2, eps=cfg.adam_eps,
                       weight_decay=cfg.adam_weight_decay, mask=decay)
  if cfg.granite_arm == 'base':
    return adam(schedule)
  if min(cfg.granite_recovery_window, cfg.granite_recovery_windows, cfg.granite_recovery_gap) <= 0 or cfg.granite_fade_steps < 0:
    raise ValueError("Invalid Granite recovery policy")

  def delayed(scale):
    # The inner counter and moments start at unfreeze. The outer LR always follows global time.
    inner = optax.chain(optax.scale_by_adam(b1=cfg.adam_b1, b2=cfg.adam_b2, eps=cfg.adam_eps),
                        optax.scale_by_schedule(lambda t: scale * jnp.minimum((t+1)/100., 1.)))
    masked = optax.conditionally_mask(inner, lambda t, recovery: ~recovery.active(t), forward_extra_args=True)
    return optax.chain(masked, optax.scale_by_learning_rate(schedule))

  transforms = {'teacher': optax.set_to_zero(), 'frozen': optax.set_to_zero(),
                'new': adam(schedule), 'adapter': delayed(cfg.granite_ia3_lr_scale),
                'norm': delayed(cfg.granite_lr_scale)}
  if cfg.granite_arm == 'mha_ia3':
    transforms['pretrained_mha'] = adam(lambda t: cfg.granite_mha_lr_scale * schedule(t))
  if cfg.granite_router_lr_scale > 0:
    transforms['main_router'] = delayed(cfg.granite_router_lr_scale)
  tx = optax.partition(transforms, lambda tree: labels(tree, cfg.granite_arm, cfg.granite_router_lr_scale > 0))

  def init(params):
    rec = Recovery.initial()
    if cfg.granite_arm == 'mha_ia3':
      rec = rec._replace(switch_step=jnp.int32(0))
    return GraniteOptState(tx.init(params), rec)

  def update(grads, state, params=None):
    updates, inner = tx.update(grads, state.inner, params, recovery=state.recovery)
    return updates, GraniteOptState(inner, state.recovery)

  return optax.GradientTransformation(init, update)


def router_parent_template(state):
  """Restore the pre-fork partition, which had no Adam slots for main routers."""
  groups = dict(state.opt_state.inner.inner_states)
  del groups['main_router']
  inner = state.opt_state.inner._replace(inner_states=groups)
  return state.replace(opt_state=state.opt_state._replace(inner=inner))


def add_router_slots(state, target):
  """Preserve the two global clocks. Adam and ramp clocks start at unfreeze."""
  if not bool(jax.device_get(state.opt_state.recovery.active(state.step))):
    raise ValueError('Router fork requires a stage-1 checkpoint')
  groups = dict(state.opt_state.inner.inner_states)
  shape = target.opt_state.inner.inner_states['main_router']
  zeros = jax.jit(lambda: jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shape),
                  out_shardings=jax.tree.map(lambda x: x.sharding, shape))()
  conditional, _ = zeros.inner_state
  # Donated training state cannot share the same clock buffer across partitions.
  old_conditional, global_schedule = groups['adapter'].inner_state
  groups['main_router'] = zeros._replace(
      inner_state=(conditional._replace(step=jnp.copy(old_conditional.step)), jax.tree.map(jnp.copy, global_schedule)))
  inner = state.opt_state.inner._replace(inner_states=groups)
  return state.replace(opt_state=state.opt_state._replace(inner=inner))


def loss_fn(model, cfg, data, rng, params, step=0, is_train=True, recovery=None):
  n = cfg.micro_batch_size_to_train_on if is_train else cfg.micro_batch_size_to_eval_on
  data = {k: v[:n] for k, v in data.items()}
  if is_train and cfg.granite_arm not in ('base', 'mha_ia3'):
    active = recovery.active(step)
    alpha, beta = distill_weights(recovery, step, cfg)
  else:
    active, alpha, beta = jnp.asarray(False), jnp.float32(0.), jnp.float32(0.)
  if cfg.granite_arm != 'base':
    def freeze(path, value):
      tag = group(tuple(k.key for k in path), cfg.granite_arm, cfg.granite_router_lr_scale > 0)
      if tag in ('teacher', 'frozen'):
        return lax.stop_gradient(value)
      if tag in ('adapter', 'norm', 'main_router'):
        return lax.cond(active, lax.stop_gradient, lambda x: x, value)
      return value
    params = jax.tree_util.tree_map_with_path(freeze, params)
  ce, kl, correct, teacher_ce, feat, lb, overlap, health = model.apply(
      params, data['inputs'], data['inputs_position'], data['targets'], data['targets_segmentation'],
      decoder_segment_ids=data['inputs_segmentation'], granite_distill=active)
  weight = jnp.maximum(jnp.sum(data['targets_segmentation'] != 0), 1)
  balance = jnp.where(active | (not is_train), 0., cfg.load_balance_loss_weight*lb)
  loss = ((1-alpha)*ce + alpha*kl) / weight + beta*feat + balance
  if cfg.granite_router_kl:
    if cfg.granite_beta <= 0:
      raise ValueError('Router KL shares the positive feature loss decay schedule')
    gamma = (cfg.granite_router_kl / cfg.granite_beta) * beta
    loss = loss + gamma * health['distill/router_kl']
    health['distill/router_weight'] = gamma
  return loss, dict(total_loss=ce, total_weights=weight, paired_gap_sum=ce-teacher_ce, correct=correct, accuracy=correct/weight,
                    intermediate_outputs={}, moe_lb_loss=balance, mtp_loss=0., mtp_accept_rate=0.,
                    granite_metrics={**health, 'distill/kl': kl/weight, 'distill/feature': feat, 'distill/alpha': alpha,
                                     'distill/beta': beta, 'distill/route_overlap': overlap,
                                     'distill/teacher_ce': teacher_ce/weight, 'distill/objective': loss, 'distill/main_balance': lb})
