"""Phase boundary, routed IA3, and Granite integration tests on CPU."""
import dataclasses
import os
import runpy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from flax.linen import partitioning as nn_partitioning
from flax.traverse_util import flatten_dict, unflatten_dict
from loomformer_merge_test import _init_cfg, _make_model_and_mesh
from layers import granite_loom as g
import max_utils
import train


class GraniteTest(unittest.TestCase):
  def test_gqa_fused_read(self):
    from layers import loomformer as lf, loom_pallas as lp
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / 'loom_merge_test').mkdir()
      cfg = _init_cfg(tmp, ['exp_name=LoomGranite31A10B', 'max_target_length=128', 'per_device_batch_size=1',
                            'dtype=float32', 'weight_dtype=float32', 'remat_policy=none',
                            'loom_splash=False', 'loom_pallas=False'])
      _, mesh = _make_model_and_mesh(cfg)
      lc = lf.LoomConfig.from_config(cfg)
      self.assertEqual((lc.loom_d_k, lc.loom_d_r, lc.qk_nope_dim(cfg.head_dim)), (32, 256, 48))
      native = lf.LoomMHA(cfg, lc, mesh)
      fused = lf.LoomMHA(cfg, dataclasses.replace(lc, loom_pallas=True), mesh)
      x = jax.random.normal(jax.random.key(1), (1, 128, 1024))
      pos = jnp.arange(128)[None]
      mem = jax.random.normal(jax.random.key(2), (1, 128, 32, 64))
      seg = jnp.ones_like(pos)
      params = native.init(jax.random.key(0), x, pos, seg, mem, 128)

      def run(model):
        def loss(p, h, m):
          dx, carry, factors = model.apply(p, h, pos, seg, m, 128)
          return (dx**2).mean() + sum((a**2).mean() for a in factors) + (carry**2).mean()
        return jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))(params, x, mem)

      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        expected, g_ref = run(native)
        read = lp.read
        with mock.patch.object(lf, 'is_tpu_target', return_value=True), mock.patch.object(
            lp, 'read', side_effect=lambda *a, **k: read(*a, **k, interpret=True)):
          actual, grads = run(fused)
      np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
      for (path, ref), grad in zip(jax.tree.leaves_with_path(g_ref), jax.tree.leaves(grads)):
        np.testing.assert_allclose(grad, ref, rtol=5e-4, atol=2e-7, err_msg=jax.tree_util.keystr(path))

  def test_m3_balance(self):
    ref = runpy.run_path(str(Path(__file__).resolve().parents[2]/'scripts/granite/m3_reference.py'))
    x = jax.random.normal(jax.random.key(99), (3, 2, 64, 32))
    def loss(x):
      _, top = jax.lax.top_k(x, 8)
      f, p = jax.vmap(g.routing_stats)(x, top)
      return 32*jnp.dot(f.mean(0), p.mean(0))
    expected = jax.value_and_grad(lambda x: ref['compute_granitemoe_lb_loss'](x, 32, 8))(x)
    actual = jax.value_and_grad(loss)(x)
    for a, b in zip(actual, expected):
      np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-8)

  def test_router_kl(self):
    # Student and teacher differ even outside the selected top-8.
    t = jnp.linspace(-2., 2., 32)[None,None,:]
    s = t.at[..., 0].add(1.)
    value, (gs, gt) = jax.value_and_grad(g.router_kl, argnums=(0,1))(s, t)
    self.assertGreater(float(value), 0.)
    np.testing.assert_allclose(gs, jax.nn.softmax(s)-jax.nn.softmax(t), atol=5e-8)
    np.testing.assert_array_equal(gt, 0.)
    np.testing.assert_allclose(g.router_kl(s, s), 0., atol=1e-7)
    np.testing.assert_allclose(g.router_kl(jnp.tile(s,(2,4,1)),jnp.tile(t,(2,4,1))),value,atol=1e-7)

  def test_last_health(self):
    x = jnp.array([[[12., 12.], [1., 1.]]])
    top = jnp.array([[[21, 3], [4, 2]]])
    contribution = jnp.array([[[50., 50.], [0., 0.]]])
    m = g.last_health(x, top, contribution)
    for key in ('tail', 'e21_rate', 'e21_tail'):
      self.assertEqual(float(m['last/'+key]), .5)
    self.assertAlmostEqual(float(m['last/tail_power']), 144/145, places=6)
    self.assertAlmostEqual(float(m['last/without21_rms']), 1., places=6)
    self.assertEqual(float(m['last/without21_tail']), 0.)

  def test_overlapping_experts(self):
    r = np.random.default_rng(3)
    h, wi, wo, ax, am = [jnp.asarray(r.normal(size=shape), jnp.float32) for shape in
                           [(1, 2, 8), (4, 8, 12), (4, 6, 8), (4, 6), (4, 6)]]
    main = jnp.array([[[2, 3], [1, 3]]])
    for shared in (True, False):
      ids = main if shared else jnp.concatenate((main, main[..., ::-1]), -1)
      x, m = g.dispatch(h, ids, wi, wo, False, ax, am, shared)
      for a, y, selected in [(ax, x, main), (am, m, ids[..., -2:])]:
        gate, up = jnp.split(jnp.einsum('btd,btkdf->btkf', h, wi[selected]), 2, -1)
        expected = jnp.einsum('btkf,btkfd->btkd', jax.nn.silu(gate)*up*(1+a[selected]), wo[selected])
        np.testing.assert_allclose(y, expected, atol=5e-6, rtol=1e-5)

  def test_adapter_schedule_and_zero_decay(self):
    # Nonzero parameters expose weight decay even when all gradients are zero.
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / 'loom_merge_test').mkdir()
      cfg = _init_cfg(tmp, ['exp_name=LoomGranite31D10B', 'only_eval=True'])
      schedule = max_utils.create_learning_rate_schedule(cfg)
      start = 437  # Arbitrary switch, deliberately off the old schedule.
      p = {k:jnp.array([.5], jnp.float32) for k in ('alpha_x', 'alpha_m', 'ln1', 'kernel', 'router')}
      tx = g.optimizer(cfg, schedule, train.get_wd_tree(cfg, p))

      def updates(first):
        def one(state, i):
          grads = jax.tree.map(lambda v: jnp.full_like(v, (i < start) | (i >= first)), p)
          delta, state = tx.update(grads, state, p)
          return state, delta
        state = tx.init(p)
        state = state._replace(recovery=state.recovery._replace(switch_step=jnp.int32(start)))
        return jax.lax.scan(one, state, jnp.arange(start+101))[1]

      zeros = updates(start+101)
      actual = updates(start)
      for name in ('alpha_x', 'alpha_m', 'ln1'):
        np.testing.assert_array_equal(zeros[name], 0.)
        np.testing.assert_array_equal(actual[name][:start], 0.)
        multiplier = cfg.granite_lr_scale if name == 'ln1' else 1.
        expected = -multiplier * jax.vmap(schedule)(jnp.arange(start, start+101)) * jnp.minimum(1., jnp.arange(1,102)/100.)
        np.testing.assert_allclose(actual[name][start:,0], expected, rtol=2e-5)
      np.testing.assert_array_equal(actual['router'], 0.)
      self.assertGreater(float(jnp.max(jnp.abs(zeros['kernel']))), 0.)

  def test_pretrained_mha_stage2(self):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / 'loom_merge_test').mkdir()
      def get_config(name):
        return _init_cfg(tmp, ['exp_name='+name, 'base_emb_dim=64', 'base_num_query_heads=4',
            'base_num_kv_heads=2', 'base_mlp_dim=32', 'head_dim=16', 'base_num_decoder_layers=3',
            'num_experts=8', 'num_experts_per_tok=4', 'max_target_length=64', 'vocab_size=256',
            'per_device_batch_size=1', 'dtype=float32', 'loom_splash=False', 'loom_pallas=False'])
      cfg = get_config('Granite31MHAIA3Stage2At10k')
      self.assertEqual((cfg.steps, cfg.learning_rate_schedule_steps), (10000, 38147))
      self.assertEqual(cfg.load_balance_loss_weight, .001)
      schedule = max_utils.create_learning_rate_schedule(cfg)
      model, mesh = _make_model_and_mesh(cfg)
      key = jax.random.PRNGKey(13)
      # A constant LR lets the very first update expose masking and ramp errors.
      tx = train.create_model_optimizer(cfg, model, lambda _: .001, key)
      state, _, _, _ = max_utils.setup_training_state(model, None, tx, cfg, key, mesh, None)
      self.assertFalse(bool(state.opt_state.recovery.active(0)))
      flat = flatten_dict(state.params)
      self.assertEqual({p[-1] for p in flat},
                       {'original_q','original_k','original_v','original_o','wi','wo','router',
                        'embedding','ln1','ln2','final_norm','alpha_x'})
      for path, value in flat.items():
        if path[-1] == 'alpha_x':
          np.testing.assert_array_equal(value, 0.)
        elif path[-1] not in ('ln1','ln2','final_norm'):
          key, sub = jax.random.split(key)
          flat[path] = jax.random.normal(sub, value.shape)*.1
      state = state.replace(params=unflatten_dict(flat))
      tok = jax.random.randint(key, (1,64), 0, 256)
      batch = dict(inputs=tok, inputs_position=jnp.arange(64)[None], inputs_segmentation=jnp.ones_like(tok),
                   targets=jnp.roll(tok,-1), targets_segmentation=jnp.ones_like(tok))
      result, metrics = jax.jit(lambda s: train.train_step(model, cfg, None, s, batch, key))(state)
      for path, leaf in flatten_dict(result.params).items():
        self.assertEqual(np.array_equal(leaf, flat[path]), path[-1] in ('wi','wo','router','embedding'), path)
      m = metrics['scalar']
      for tag in ('active','alpha','beta','kl','router_kl','feature','teacher_ce'):
        self.assertEqual(float(m['distill/'+tag]), 0., tag)
      np.testing.assert_allclose(m['distill/objective'], m['learning/loss']+m['learning/moe_lb_loss'], rtol=1.e-6)
      self.assertGreater(float(m['learning/moe_lb_loss']), 0.)
      base = get_config('Granite31Base10B')
      base_model, _ = _make_model_and_mesh(base)
      base_params = unflatten_dict({p:v for p,v in flat.items() if p[-1] != 'alpha_x'})
      _, aux = g.loss_fn(base_model, base, batch, key, base_params)
      np.testing.assert_allclose(m['learning/loss'], aux['total_loss']/64, rtol=1e-6)
      base_schedule = max_utils.create_learning_rate_schedule(base)
      for t in (0, 20, 381, 9999):
        np.testing.assert_allclose(schedule(t)*cfg.granite_mha_lr_scale, base_schedule(t), rtol=1.e-6)

  def test_mha_stage2_lr_and_decay(self):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / 'loom_merge_test').mkdir()
      cfg = _init_cfg(tmp, ['exp_name=Granite31MHAIA3Stage2At10k', 'only_eval=True'])
      p = {k:jnp.array([.5], dtype=jnp.float32) for k in ('original_v','alpha_x','final_norm','wi','router','embedding')}
      tx = g.optimizer(cfg, lambda t: .001, train.get_wd_tree(cfg, p))
      def run(grad):
        def update(state, i):
          delta, next_state = tx.update(jax.tree.map(lambda x: jnp.full_like(x, grad), p), state, p)
          return next_state, delta
        return jax.lax.scan(update, tx.init(p), jnp.arange(102))[1]
      full, decay = run(1.), run(0.)
      for k in ('router','embedding','wi'):
        np.testing.assert_array_equal(full[k], 0.)
      np.testing.assert_allclose(decay['original_v'], -.001*.15*.1*.5, rtol=1e-5)
      np.testing.assert_allclose(full['original_v'], -.001*.15*1.05, rtol=2e-5)
      for k,mult in [('alpha_x',1.), ('final_norm',.15)]:
        np.testing.assert_array_equal(decay[k], 0.)
        np.testing.assert_allclose(full[k][:,0], -.001*mult*np.minimum(1.,np.arange(1,103)/100.),rtol=2e-5)

  def test_router_fork(self):
    from flax.training.train_state import TrainState
    from flax import serialization
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / 'loom_merge_test').mkdir()
      old = _init_cfg(tmp, ['exp_name=LoomGranite31BRouterKL10B', 'only_eval=True'])
      params = {k:jnp.array([.5], jnp.float32) for k in ('router','wi','alpha_x','ln2','kernel')}
      parent = g.optimizer(old, max_utils.create_learning_rate_schedule(old), train.get_wd_tree(old, params))
      cfg = _init_cfg(tmp, ['exp_name=LoomGranite31BRouterKLUnfreeze01x10B', 'only_eval=True'])
      self.assertEqual(cfg.learning_rate_schedule_steps, 38147)
      self.assertEqual(cfg.granite_router_lr_scale, .1)
      schedule = max_utils.create_learning_rate_schedule(cfg)
      child = g.optimizer(cfg, schedule, train.get_wd_tree(cfg, params))
      def setup(tx):
        return TrainState.create(apply_fn=None, params=params, tx=tx)
      state = setup(parent)
      grads = jax.tree.map(jnp.ones_like, params)
      def update(state, _):
        return state.apply_gradients(grads=grads), None
      state = jax.lax.scan(update, state, None, length=4801)[0]
      rec = state.opt_state.recovery._replace(switch_step=jnp.int32(5000))
      state = state.replace(opt_state=state.opt_state._replace(recovery=rec))
      target = jax.eval_shape(lambda: setup(child))
      restored = serialization.from_state_dict(g.router_parent_template(target), serialization.to_state_dict(state))
      fork = g.add_router_slots(restored, target)
      def advance(s):
        return jax.lax.scan(update, s, None, length=199)[0]
      fork = jax.jit(advance, donate_argnums=0)(jax.tree.map(jnp.copy, fork))
      control = advance(state)
      for k in params:
        np.testing.assert_array_equal(fork.params[k], control.params[k])
      for i in (0,1):
        delta, _ = child.update(jax.tree.map(lambda g:g*i, grads), fork.opt_state, fork.params)
        np.testing.assert_allclose(delta['router'], -i*schedule(5000)*.1/100, rtol=2e-5)
        np.testing.assert_array_equal(delta['wi'], 0.)
      trained = advance(fork)
      self.assertNotEqual(float(trained.params['router'][0]), .5)
      np.testing.assert_array_equal(trained.params['wi'], .5)

  def test_recovery_resume_and_relapse(self):
    from flax import serialization
    from types import SimpleNamespace
    cfg = SimpleNamespace(granite_recovery_window=2, granite_recovery_windows=3,
                          granite_recovery_gap=.02, granite_fade_steps=4, granite_kl=.8, granite_beta=1.)
    rec = g.Recovery.initial()
    # Second window's arithmetic mean is .025, its paired token mean is .01.
    gaps = [5., 5., .05, 0., .01, .01, .04, .04, .01, .01, .01, .01, .01, .01]
    weights = [1,1,1,4] + [1]*10
    update = jax.jit(lambda r, i, v, n:g.observe_gap(r,i,v*n,n,cfg))
    for i,(gap,n) in enumerate(zip(gaps,weights)):
      if i == 0:
        np.testing.assert_allclose(g.distill_weights(rec,i,cfg), [.8,1.])
      rec = update(rec, i, gap, n)
      if i == 3:
        self.assertEqual(int(rec.streak), 1)
      if i == 7:
        self.assertEqual(int(rec.streak), 0)
      if i == 10:
        rec = serialization.from_bytes(g.Recovery.initial(),serialization.to_bytes(rec))
      if i != 13:
        self.assertEqual(int(rec.switch_step), -1)
    self.assertEqual(int(rec.switch_step), 18)
    rec = serialization.from_bytes(g.Recovery.initial(),serialization.to_bytes(rec))
    for i,coef in enumerate([.2,.15,.1,.05,0.,0.],14):
      self.assertEqual(bool(rec.active(i)), i < 18)
      np.testing.assert_allclose(g.distill_weights(rec,i,cfg), [coef,0.],atol=1e-7)
      rec=update(rec,i,20.,1)
      self.assertEqual(int(rec.switch_step),18)

  def test_transition(self):
    with tempfile.TemporaryDirectory() as path:
      os.mkdir(path+'/loom_merge_test')
      for arm in os.environ.get('GRANITE_ARMS', 'DEABXbeu'):
        with self.subTest(arm=arm):
          self.transition(path, arm)

  def transition(self, path, arm):
    use_kl = arm.islower()
    unfreeze = arm == 'u'
    arm = 'B' if unfreeze else arm.upper()
    name = 'Granite31Base10B' if arm == 'X' else f"LoomGranite31{arm}{'RouterKL' if use_kl else ''}10B"

    if unfreeze:
      name = 'LoomGranite31BRouterKLUnfreeze01x10B'
    cfg = _init_cfg(path, ['exp_name='+name, 'granite_router_fork_checkpoint=-1', 'base_emb_dim=64', 'base_num_query_heads=4',
        'base_num_kv_heads=2', 'base_mlp_dim=32', 'head_dim=16', 'base_num_decoder_layers=3',
        'num_experts=8', 'num_experts_per_tok=4', 'loom_d_r=16', 'loom_d_k=8', 'loom_rope_dim=4',
        'loom_ffn_m_dim=32', 'max_target_length=64', 'vocab_size=256', 'per_device_batch_size=1',
        'dtype=float32', 'loom_splash=False', 'loom_pallas=False', 'granite_recovery_window=1', 'granite_recovery_windows=1', 'granite_recovery_gap=2.0',
        'granite_fade_steps=0'])
    model, mesh = _make_model_and_mesh(cfg)
    k = jax.random.PRNGKey(4)
    tx = train.create_model_optimizer(cfg, model, lambda _: .001, k)
    state, _, _, _ = max_utils.setup_training_state(model, None, tx, cfg, k, mesh, None)
    flat = flatten_dict(state.params)
    for p, v in flat.items():
      if p[-1] in ('wi','wo','router','router_m') or p[-1].startswith('original_'):
        k, sub = jax.random.split(k)
        flat[p] = jax.random.normal(sub, v.shape)*.1
      elif p[-1].startswith('alpha_'):
        np.testing.assert_array_equal(v, 0.)
    state = state.replace(params=unflatten_dict(flat))
    tok = jax.random.randint(k, (1,64), 0, 256)
    batch = dict(inputs=tok, inputs_position=jnp.arange(64)[None], inputs_segmentation=jnp.ones_like(tok),
                 targets=jnp.roll(tok,-1), targets_segmentation=jnp.ones_like(tok))
    step = jax.jit(lambda s: train.train_step(model, cfg, None, s, batch, k))
    for i in range(2):
      state, metrics = step(state)
      m = metrics['scalar']
      assert np.isfinite(m['learning/loss'])
      self.assertEqual(float(m['last/e21_rate']), 0.)  # Toy shape has only 8 experts.
      self.assertAlmostEqual(float(m['last/rms']), float(m['last/without21_rms']), places=5)
      after = flatten_dict(state.params)
      changed = {p[-1] for p in flat if not np.array_equal(after[p], flat[p])}
      if arm == 'X':
        self.assertIn('wi', changed)
      else:
        self.assertFalse(changed & {'wi','wo','embedding','original_q'})
        self.assertEqual('router' in changed, unfreeze and bool(i))
        self.assertIn('c_vo', changed)
        self.assertEqual('ln1' in changed, bool(i))
        self.assertEqual('alpha_x' in changed, bool(i))
        self.assertEqual('alpha_m' in changed, bool(i) and arm in 'DE')
        self.assertEqual(float(m['distill/kl']) > 0, not i)
        if use_kl:
          self.assertEqual(float(m['distill/router_weight']), float(not i))
          self.assertEqual(float(m['distill/router_kl']) > 0, not i)
          if not i:
            expected = (.2*m['learning/loss'] + .8*m['distill/kl'] + m['distill/feature']
                        + m['distill/router_kl'])
            np.testing.assert_allclose(m['distill/objective'], expected, atol=1e-6)
        else:
          self.assertEqual(float(m['distill/router_kl']), 0.)
      flat = after
      print(name, i, float(m['learning/loss']), float(m['distill/kl']), flush=True)


if __name__ == '__main__':
  unittest.main()
