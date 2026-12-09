"""Plain MHA control for Loom's per-head query-token output gating."""
from pathlib import Path
import sys
import tempfile
import unittest

from flax import linen as nn
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, 'MaxText')
sys.path.insert(0, 'MaxText/tests')
import max_utils
from layers import attentions
from loomformer_merge_test import _init_cfg, _make_model_and_mesh


class GateOnly(attentions.Attention):
  @nn.compact
  def __call__(self, h, output):
    return self.gate_mha_output(h, output)


class MHAHeadGateTest(unittest.TestCase):
  def test_formal_budget_and_matched_configuration(self):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / 'loom_merge_test').mkdir()
      cfg = _init_cfg(tmp, ['exp_name=MHAMediumPropHeadGateTruePile',
                           'per_device_batch_size=1', 'max_target_length=128'])
      model, mesh = _make_model_and_mesh(cfg)
      tok = jnp.ones((1, 128), jnp.int32)
      pos = jnp.arange(128)[None]
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        tree = jax.eval_shape(lambda key: model.init({'params': key}, tok, pos, tok,
            jnp.ones_like(tok, jnp.float32), tok, enable_dropout=False), jax.random.PRNGKey(0))
      params = max_utils.unbox_logicallypartioned(tree['params'])
      leaves = jax.tree.leaves_with_path(params)
      self.assertEqual(sum(np.prod(v.shape) for _, v in leaves), 432142800)
      self.assertEqual(sum(np.prod(v.shape) for p, v in leaves
                           if 'mha_head_gate' in jax.tree_util.keystr(p)), 345600)
      self.assertFalse(cfg.bam_enabled or cfg.qk_norm)
      self.assertEqual(cfg.mlp_dim, 3195)
      self.assertEqual(cfg.bam_partial_rope_nope_dim, 1)
      self.assertEqual(cfg.attention, 'flash')
      self.assertEqual(cfg.remat_policy, 'full')
      self.assertTrue(cfg.sa_use_fused_bwd_kernel)
      self.assertEqual((cfg.sa_block_q, cfg.sa_block_kv, cfg.sa_block_kv_compute), (1024, 1024, 512))

  def test_ungated_current_runtime_control_budget(self):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / 'loom_merge_test').mkdir()
      cfg = _init_cfg(tmp, ['exp_name=MHAMediumPropSplashFP32CETruePile',
                           'per_device_batch_size=1', 'max_target_length=128'])
      model, mesh = _make_model_and_mesh(cfg)
      tok = jnp.ones((1, 128), jnp.int32)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        tree = jax.eval_shape(lambda key: model.init({'params': key}, tok,
            jnp.arange(128)[None], tok, jnp.ones_like(tok, jnp.float32), tok,
            enable_dropout=False), jax.random.PRNGKey(0))
      params = max_utils.unbox_logicallypartioned(tree['params'])
      self.assertEqual(sum(np.prod(v.shape) for v in jax.tree.leaves(params)), 432121200)
      self.assertFalse(cfg.mha_head_gate or cfg.qk_norm or cfg.bam_enabled)
      self.assertTrue(cfg.cast_logits_to_fp32)
      self.assertEqual((cfg.mlp_dim, cfg.attention, cfg.remat_policy), (3200, 'flash', 'full'))

  def test_gate_value_and_weight_gradient(self):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / 'loom_merge_test').mkdir()
      cfg = _init_cfg(tmp, ['exp_name=MHAMediumPropHeadGateTruePile'])
      _, mesh = _make_model_and_mesh(cfg)
      gate = GateOnly(config=cfg, num_query_heads=16, num_kv_heads=16, head_dim=75,
                      max_target_length=4096, mesh=mesh, attention_kernel='dot_product',
                      sliding_window_size=4096, dtype=jnp.float32, weight_dtype=jnp.float32)
      h = jax.random.normal(jax.random.PRNGKey(3), (1, 4, 1200))
      output = jax.random.normal(jax.random.PRNGKey(4), (1, 4, 16, 75))
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        variables = gate.init(jax.random.PRNGKey(5), h, output)
        params = max_utils.unbox_logicallypartioned(variables['params'])
        w = params['mha_head_gate']['kernel']
        self.assertEqual(w.shape, (1200, 16))
        self.assertEqual(list(params['mha_head_gate']), ['kernel'])
        self.assertAlmostEqual(float(jnp.std(w)), .006, delta=.0002)
        actual, grad = jax.value_and_grad(
            lambda p: jnp.sum(gate.apply({'params': p}, h, output)))(params)
        expected, ref = jax.value_and_grad(
            lambda v: jnp.sum(output * jax.nn.sigmoid(h @ v)[..., None]))(w)
        np.testing.assert_allclose(actual, expected, rtol=1e-6)
        np.testing.assert_allclose(grad['mha_head_gate']['kernel'], ref, rtol=1e-5, atol=1e-6)

  def test_full_model_backward_and_gate_off(self):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / 'loom_merge_test').mkdir()
      for enabled in (False, True):
        cfg = _init_cfg(tmp, ['exp_name=MHAMediumPropHeadGateTruePile',
            f'mha_head_gate={enabled}', 'attention=dot_product', 'base_emb_dim=124',
            'base_num_query_heads=4', 'base_num_kv_heads=4', 'head_dim=31',
            'base_mlp_dim=128', 'base_num_decoder_layers=2',
            'vocab_size=64', 'max_target_length=128', 'per_device_batch_size=1',
            'dtype=float32', 'weight_dtype=float32', 'remat_policy=none'])
        model, mesh = _make_model_and_mesh(cfg)
        tok = jax.random.randint(jax.random.PRNGKey(7), (1, 128), 1, 64)
        target, pos = jnp.roll(tok, -1, axis=1), jnp.arange(128)[None]
        mask, seg = jnp.ones_like(tok, jnp.float32), jnp.ones_like(tok)
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          variables = model.init({'params': jax.random.PRNGKey(0)}, tok, pos, target, mask, seg,
                                 enable_dropout=False)
          def loss(p):
            return jnp.mean(model.apply({'params': p}, tok, pos, target, mask, seg, enable_dropout=False)[0])
          value, grads = jax.jit(jax.value_and_grad(loss))(variables['params'])
        grads = max_utils.unbox_logicallypartioned(grads)
        self.assertTrue(bool(jnp.isfinite(value)))
        self.assertTrue(all(bool(jnp.all(jnp.isfinite(v))) for v in jax.tree.leaves(grads)))
        gate_grads = [v for p, v in jax.tree.leaves_with_path(grads)
                      if 'mha_head_gate' in jax.tree_util.keystr(p)]
        self.assertEqual(bool(gate_grads), enabled)
        if enabled:
          self.assertGreater(sum(float(jnp.linalg.norm(v)) for v in gate_grads), 0.)


if __name__ == '__main__':
  unittest.main()
