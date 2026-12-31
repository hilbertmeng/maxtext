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

  def test_serial_ffn_m_capacity(self):
    for suffix in ('Linear', 'LinearGELU', 'Ratio3to1', 'Ratio4to1', 'GELU'):
      with self.subTest(suffix=suffix):
        self._check_serial('LoomFormerMediumRoPEOverwriteSerialFFNM' + suffix)

  def test_serial_linear_embedding_norm(self):
    for suffix in ('LinearEmbedNorm', 'LinearEmbedAndFFNMNorm', 'LinearEmbedAndFFNMNormPostAttnWrite'):
      with self.subTest(suffix=suffix):
        self._check_serial('LoomFormerMediumRoPEOverwriteSerialFFNM' + suffix)

  def test_full_nope_linear_write_norm(self):
    for suffix in ('', 'PostAttnWrite'):
      with self.subTest(suffix=suffix):
        self._check_serial('LoomFormerMediumSerialFFNMLinearEmbedAndFFNMNorm' + suffix)

  def test_serial_normalized_projection(self):
    for suffix in ('LinearWriteNorm', 'LinearGELUWriteNorm'):
      with self.subTest(suffix=suffix):
        self._check_serial('LoomFormerMediumRoPEOverwriteSerialFFNM' + suffix)

  def test_qk_read_adapter(self):
    exp = 'LoomFormerMediumRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWriteQKAdapterR16'
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      cfg = _init_cfg(tmp, [f'exp_name={exp}', 'per_device_batch_size=1', 'max_target_length=128'])
      self.assertEqual(cfg.loom_qk_read_adapter_rank, 16)
      self.assertTrue(cfg.loom_post_attn_write and cfg.loom_pallas and cfg.loom_splash and cfg.rope_overwrite)
      model, mesh = _make_model_and_mesh(cfg)
      tok = jnp.ones((1, 128), jnp.int32)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        tree = jax.eval_shape(lambda key: model.init({'params': key}, tok, jnp.arange(128)[None],
            tok, tok.astype(jnp.float32), tok, enable_dropout=False), jax.random.PRNGKey(0))
      params = max_utils.unbox_logicallypartioned(tree['params'])
      self.assertEqual(sum(np.prod(x.shape) for x in jax.tree.leaves(params)), 432132628 + 76032)
    self._check_gradients([(exp, [])], adapter=True)

  def test_xl_shared_write_features(self):
    exp = 'LoomFormerXLRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWriteSharedXW'
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      cfg = _init_cfg(tmp, [f'exp_name={exp}', 'per_device_batch_size=1', 'max_target_length=128'])
      self.assertTrue(cfg.loom_share_write_xw and cfg.loom_post_attn_write and cfg.loom_serial_ffn_m)
      self.assertEqual(cfg.loom_last_ffn_x_dim, 6277)
      model, mesh = _make_model_and_mesh(cfg)
      tok = jnp.ones((1, 128), jnp.int32)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        tree = jax.eval_shape(lambda key: model.init({'params': key}, tok, jnp.arange(128)[None],
            tok, tok.astype(jnp.float32), tok, enable_dropout=False), jax.random.PRNGKey(0))
      params = max_utils.unbox_logicallypartioned(tree['params'])
      self.assertEqual(sum(np.prod(x.shape) for x in jax.tree.leaves(params)), 1432396996)
      layer = params['decoder']['layers']
      self.assertNotIn('ffn_W_w1', layer)
      self.assertIn('W_w1', layer['loom_mha'])
      for write in (layer['ffn_m_write'], layer['loom_mha']['m_write']):
        self.assertIn('W_w2', write)
        self.assertIn('W_wg', write)
    self._check_gradients([(exp, [])])

  def test_serial_delta_content(self):
    self._check_serial('LoomFormerMediumRoPEOverwriteSerialFFNMDeltaContent')

  def test_serial_context_local_o(self):
    self._check_serial('LoomFormerMediumRoPEOverwriteSerialFFNMContextLocalO')

  def test_serial_raw_delta(self):
    self._check_serial('LoomFormerMediumRoPEOverwriteSerialFFNMDeltaContentNoInputNorm')

  def _check_serial(self, exp):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      cfg = _init_cfg(tmp, [f'exp_name={exp}', 'per_device_batch_size=1', 'max_target_length=128'])
      self.assertEqual(cfg.loom_context_local_o, exp.endswith('ContextLocalO'))
      self.assertEqual(cfg.loom_ffn_m_delta_content, 'DeltaContent' in exp)
      self.assertEqual(cfg.loom_ffn_m_raw_delta, exp.endswith('NoInputNorm'))
      self.assertEqual(cfg.loom_ffn_m_write_content_norm, exp.endswith('WriteNorm') or 'EmbedAndFFNMNorm' in exp)
      self.assertEqual(cfg.loom_embed_write_divisor, None if 'LinearEmbed' in exp else 0.0016052833)
      self.assertEqual(cfg.loom_post_attn_write, exp.endswith('PostAttnWrite'))
      self.assertEqual(cfg.rope_overwrite, 'RoPEOverwrite' in exp)
      self.assertTrue(cfg.loom_serial_ffn_m and cfg.loom_pallas and cfg.loom_splash)
      model, mesh = _make_model_and_mesh(cfg)
      tok = jnp.ones((1, 128), jnp.int32)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        tree = jax.eval_shape(lambda key: model.init({'params': key}, tok, jnp.arange(128)[None],
            tok, tok.astype(jnp.float32), tok, enable_dropout=False), jax.random.PRNGKey(0))
      params = max_utils.unbox_logicallypartioned(tree['params'])
      self.assertEqual(sum(np.prod(x.shape) for x in jax.tree.leaves(params)), 432112228 + 17 * 1200)
    self._check_gradients([(exp, [])], overwrite=cfg.rope_overwrite)

  def _check_gradients(self, cases, overwrite=True, adapter=False):
    # CPU interpretation exercises the real packed read, shift, pre-norm and both writers.
    original_read, original_write = lp.read, lp.write
    def read(*args, **kwargs):
      self.assertEqual(kwargs['qk_cols'], 24 if overwrite and not adapter else 32)
      return original_read(*args, **kwargs, interpret=True)
    def write(*args, **kwargs):
      return original_write(*args, **kwargs, interpret=True)
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      for exp, extra in cases:
        with self.subTest(exp=exp):
          common = [f'exp_name={exp}', f'rope_overwrite={overwrite}', 'base_emb_dim=128',
              'base_num_query_heads=4', 'base_num_kv_heads=4', 'head_dim=32',
              'base_mlp_dim=128', 'base_num_decoder_layers=2', 'vocab_size=64',
              'loom_d_k=8', 'loom_d_r=64', 'loom_rope_dim=8', 'loom_ffn_m_dim=64',
              'loom_last_ffn_x_dim=128', 'loom_dc_num_groups=2', 'loom_dc_rank=1',
              'max_target_length=128', 'per_device_batch_size=1', 'dtype=float32',
              'weight_dtype=float32', 'remat_policy=none', 'loom_splash=False',
              'logits_fp32_output_bf16_backward=False'] + extra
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
            if adapter:
              plain, _ = _make_model_and_mesh(_init_cfg(tmp, common + ['loom_pallas=False', 'loom_qk_read_adapter_rank=0']))
              base = plain.init({'params': jax.random.PRNGKey(0)}, tok, pos, target, mask, seg, enable_dropout=False)
              np.testing.assert_array_equal(loss(model, variables['params']), loss(plain, base['params']))
              # Exercise both factors and all input coordinates, including the discarded tail.
              def perturb(path, v):
                if '_adapter' in jax.tree_util.keystr(path) and "['up']" in jax.tree_util.keystr(path):
                  return jax.random.normal(jax.random.PRNGKey(13), v.shape, dtype=v.dtype) * .08
                return v
              variables = jax.tree.map_with_path(perturb, variables)
            expected, g_expected = jax.jit(jax.value_and_grad(lambda p: loss(model, p)))(variables['params'])
            with mock.patch.object(lf, 'is_tpu_target', return_value=True), \
                 mock.patch.object(lp, 'read', side_effect=read), mock.patch.object(lp, 'write', side_effect=write):
              actual, grads = jax.jit(jax.value_and_grad(lambda p: loss(fused, p)))(variables['params'])
            self.assertTrue(bool(jnp.isfinite(actual)))
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
            g_expected = max_utils.unbox_logicallypartioned(g_expected)
            grads = max_utils.unbox_logicallypartioned(grads)
            for (path, ref), value in zip(jax.tree.leaves_with_path(g_expected), jax.tree.leaves(grads)):
              if adapter and '_adapter' in jax.tree_util.keystr(path) and "['down']" in jax.tree_util.keystr(path):
                matrix = jnp.moveaxis(ref, cfg.param_scan_axis, 0) if ref.ndim == 3 else ref
                self.assertEqual(matrix.shape[-2:], (32, 16))
                for grad in matrix.reshape(-1, 32, 16):
                  self.assertGreater(float(jnp.linalg.norm(grad[24:])), 0, jax.tree_util.keystr(path))
              self.assertTrue(bool(jnp.all(jnp.isfinite(value))), jax.tree_util.keystr(path))
              np.testing.assert_allclose(value, ref, rtol=5e-4, atol=2e-7, err_msg=jax.tree_util.keystr(path))


if __name__ == '__main__':
  unittest.main()
