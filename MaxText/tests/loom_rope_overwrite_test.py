"""RoPE overwrite: retained coordinates, unchanged Medium budget and fused-read gradients."""
import dataclasses
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.linen import partitioning as nn_partitioning

sys.path.insert(0, 'MaxText')
sys.path.insert(0, 'MaxText/tests')
import max_utils
from layers import loomformer as lf
from layers import loom_pallas as lp
from loomformer_merge_test import _init_cfg, _make_model_and_mesh


class RoPEOverwriteTest(unittest.TestCase):
  def test_default_and_geometry_validation(self):
    lc = lf.LoomConfig()
    self.assertFalse(lc.rope_overwrite)
    self.assertEqual(lc.qk_nope_dim(75), 75)
    lc = dataclasses.replace(lc, rope_overwrite=True)
    self.assertEqual(lc.qk_nope_dim(75), 57)
    lc.validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, 'loom_rope_dim <= head_dim'):
      lc.validate(16, 16, 256)

  def test_formal_medium_parameter_tree_and_kernel_settings(self):
    trees = []
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      for exp in ('LoomFormerMedium', 'LoomFormerMediumRoPEOverwrite'):
        cfg = _init_cfg(tmp, [f'exp_name={exp}', 'per_device_batch_size=1',
                              'max_target_length=128', 'loom_pallas=False', 'loom_splash=False'])
        model, mesh = _make_model_and_mesh(cfg)
        tok = jnp.ones((1, 128), jnp.int32)
        pos = jnp.arange(128)[None]
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          tree = jax.eval_shape(lambda key: model.init({'params': key, 'dropout': key, 'aqt': key},
              tok, pos, tok, jnp.ones_like(tok, dtype=jnp.float32), tok, enable_dropout=False), jax.random.PRNGKey(0))
        leaves = jax.tree.leaves(max_utils.unbox_logicallypartioned(tree['params']))
        self.assertEqual(sum(np.prod(x.shape) for x in leaves), 432112228)
        trees.append(jax.tree.map(lambda x: (x.shape, str(x.dtype)), tree))
      self.assertEqual(trees[0], trees[1])
      cfg = _init_cfg(tmp, ['exp_name=LoomFormerMediumRoPEOverwrite'])
      self.assertTrue(cfg.rope_overwrite and cfg.loom_pallas and cfg.loom_splash)
      self.assertEqual(cfg.loom_attention, 'splash')
      self.assertEqual(cfg.remat_policy, 'full')
      self.assertFalse(cfg.qk_norm)
      self.assertEqual(cfg.sa_block_q, 1024)
      self.assertEqual(cfg.sa_block_kv, 1024)
      self.assertEqual(cfg.sa_block_kv_compute, 512)
      self.assertTrue(cfg.sa_use_fused_bwd_kernel)

  def test_native_and_fused_model_all_gradients(self):
    cases = [('LoomFormerMedium', []),
             ('LoomFormerMediumDC2G4R1', ['loom_attention=dc_ref', 'loom_dc_qk_norm=True']),
             ('LoomPythia2p8B', [])]
    self._check_gradients(cases)

  def test_serial_ffn_m(self):
    self._check_serial('LoomFormerMediumRoPEOverwriteSerialFFNM')

  def test_serial_ffn_m_linear(self):
    self._check_serial('LoomFormerMediumRoPEOverwriteSerialFFNMLinear')

  def _check_serial(self, exp):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      cfg = _init_cfg(tmp, [f'exp_name={exp}', 'per_device_batch_size=1', 'max_target_length=128'])
      linear = exp.endswith("Linear")
      self.assertEqual(cfg.loom_ffn_m_type, "linear" if linear else "swiglu")
      self.assertEqual(cfg.mlp_dim, 3238 if linear else 2510)
      self.assertEqual(cfg.loom_last_ffn_x_dim, 3904)
      self.assertTrue(cfg.loom_serial_ffn_m and cfg.rope_overwrite and cfg.loom_pallas and cfg.loom_splash)
      model, mesh = _make_model_and_mesh(cfg)
      tok = jnp.ones((1, 128), jnp.int32)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        tree = jax.eval_shape(lambda key: model.init({'params': key}, tok, jnp.arange(128)[None],
            tok, tok.astype(jnp.float32), tok, enable_dropout=False), jax.random.PRNGKey(0))
      params = max_utils.unbox_logicallypartioned(tree['params'])
      self.assertEqual(sum(np.prod(x.shape) for x in jax.tree.leaves(params)), 432112228 + 17 * 1200)
      if linear:
        kernels = [v.shape for path, v in jax.tree.leaves_with_path(params)
                   if any(getattr(key, "key", None) == "ffn_m" for key in path)]
        shape = [cfg.emb_dim, cfg.emb_dim]
        shape.insert(cfg.param_scan_axis, cfg.num_decoder_layers - 1)
        self.assertEqual(kernels, [tuple(shape)])
    self._check_gradients([(exp, [])])

  def test_serial_linear_gqa(self):
    for exp, delta, mix in [
        ('LoomFormerMediumRoPEOverwriteSerialFFNMLinearGQA8Q32', -896, 'none'),
        ('LoomFormerMediumRoPEOverwriteSerialFFNMLinearGQA8Q32CtxHeadMixWO', -320, 'wo_only')]:
      with self.subTest(exp=exp), tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "loom_merge_test").mkdir()
        cfg = _init_cfg(tmp, [f'exp_name={exp}', 'per_device_batch_size=1', 'max_target_length=128'])
        self.assertEqual((cfg.num_query_heads, cfg.num_kv_heads, cfg.emb_dim, cfg.head_dim), (32, 8, 1200, 75))
        self.assertEqual((cfg.loom_ffn_m_type, cfg.loom_ctx_head_mix), ('linear', mix))
        self.assertTrue(cfg.loom_serial_ffn_m and cfg.loom_pallas and cfg.loom_splash and cfg.rope_overwrite)
        model, mesh = _make_model_and_mesh(cfg)
        tok = jnp.ones((1, 128), jnp.int32)
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          tree = jax.eval_shape(lambda key: model.init({'params': key}, tok, jnp.arange(128)[None],
              tok, tok.astype(jnp.float32), tok, enable_dropout=False), jax.random.PRNGKey(0))
        params = max_utils.unbox_logicallypartioned(tree['params'])
        self.assertEqual(sum(np.prod(x.shape) for x in jax.tree.leaves(params)), 432132628 + delta)
        self._check_gradients([(exp, [])])

  def test_qr_modulation(self):
    for exp, delta, mode in [
        ('LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOQRScale', 1728, 'scale'),
        ('LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOQRHeadMix', 432, 'head_mix')]:
      with self.subTest(exp=exp), tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "loom_merge_test").mkdir()
        cfg = _init_cfg(tmp, [f'exp_name={exp}', 'per_device_batch_size=1', 'max_target_length=128'])
        self.assertEqual((cfg.num_query_heads, cfg.num_kv_heads, cfg.emb_dim, cfg.head_dim), (16, 16, 1200, 75))
        self.assertEqual((cfg.loom_ffn_m_type, cfg.loom_ctx_head_mix), ('linear', 'wo_only'))
        self.assertTrue(cfg.loom_serial_ffn_m and cfg.loom_pallas and cfg.loom_splash and cfg.rope_overwrite)
        self.assertEqual(cfg.loom_qr_modulation, mode)
        model, mesh = _make_model_and_mesh(cfg)
        tok = jnp.ones((1, 128), jnp.int32)
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          tree = jax.eval_shape(lambda key: model.init({'params': key}, tok, jnp.arange(128)[None],
              tok, tok.astype(jnp.float32), tok, enable_dropout=False), jax.random.PRNGKey(0))
        params = max_utils.unbox_logicallypartioned(tree['params'])
        self.assertEqual(sum(np.prod(x.shape) for x in jax.tree.leaves(params)), 432133060 + delta)
        self._check_gradients([(exp, [])])

  def _check_gradients(self, cases):
    # CPU interpretation exercises the real packed read, shift, pre-norm and both writers.
    original_read, original_write = lp.read, lp.write
    def read(*args, **kwargs):
      self.assertEqual(kwargs['qk_cols'], 24)
      return original_read(*args, **kwargs, interpret=True)
    def write(*args, **kwargs):
      return original_write(*args, **kwargs, interpret=True)
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      for exp, extra in cases:
        with self.subTest(exp=exp):
          common = [f'exp_name={exp}', 'rope_overwrite=True', 'base_emb_dim=128',
              'base_num_query_heads=4', 'base_num_kv_heads=4', 'head_dim=32',
              'base_mlp_dim=128', 'base_num_decoder_layers=2', 'vocab_size=64',
              'loom_d_k=8', 'loom_d_r=64', 'loom_rope_dim=8', 'loom_ffn_m_dim=64',
              'loom_last_ffn_x_dim=128', 'loom_dc_num_groups=2', 'loom_dc_rank=1',
              'max_target_length=128', 'per_device_batch_size=1', 'dtype=float32',
              'weight_dtype=float32', 'remat_policy=none', 'loom_splash=False',
              'logits_fp32_output_bf16_backward=False'] + extra
          if 'GQA8Q32' in exp:
            common = [v for v in common if not v.startswith(('base_num_query_heads=', 'base_num_kv_heads='))]
            common += ['base_num_query_heads=8', 'base_num_kv_heads=2']
          cfg = _init_cfg(tmp, common + ['loom_pallas=False'])
          cfg_fused = _init_cfg(tmp, common + ['loom_pallas=True'])
          model, mesh = _make_model_and_mesh(cfg)
          fused, _ = _make_model_and_mesh(cfg_fused)
          tok = jax.random.randint(jax.random.PRNGKey(7), (1, 128), 1, 64)
          seg = jnp.repeat(jnp.array([[1, 2]]), 64, axis=1)
          pos = jnp.tile(jnp.arange(64), 2)[None]
          target = jnp.roll(tok, -1, axis=1)
          mask = jnp.ones_like(tok, dtype=jnp.float32)
          with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
            variables = model.init({'params': jax.random.PRNGKey(0)}, tok, pos, target, mask, seg, enable_dropout=False)
            def loss(m, p):
              xent, _, _ = m.apply({'params': p}, tok, pos, target, mask, seg, enable_dropout=False)
              return jnp.mean(xent)
            expected, g_expected = jax.jit(jax.value_and_grad(lambda p: loss(model, p)))(variables['params'])
            with mock.patch.object(lf, 'is_tpu_target', return_value=True), \
                 mock.patch.object(lp, 'read', side_effect=read), mock.patch.object(lp, 'write', side_effect=write):
              actual, grads = jax.jit(jax.value_and_grad(lambda p: loss(fused, p)))(variables['params'])
            self.assertTrue(bool(jnp.isfinite(actual)))
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
            g_expected = max_utils.unbox_logicallypartioned(g_expected)
            grads = max_utils.unbox_logicallypartioned(grads)
            for (path, ref), value in zip(jax.tree.leaves_with_path(g_expected), jax.tree.leaves(grads)):
              self.assertTrue(bool(jnp.all(jnp.isfinite(value))), jax.tree_util.keystr(path))
              np.testing.assert_allclose(value, ref, rtol=5e-4, atol=2e-7, err_msg=jax.tree_util.keystr(path))


if __name__ == '__main__':
  unittest.main()
