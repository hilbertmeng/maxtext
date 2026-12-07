"""Context-only query gates: budget, initialization, mixture and fused all-gradient parity."""
import dataclasses
from pathlib import Path
from types import SimpleNamespace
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


class MHAHeadGateTest(unittest.TestCase):
  def test_defaults_and_validation(self):
    lc = lf.LoomConfig()
    self.assertFalse(lc.loom_mha_head_gate)
    lc.validate(16, 75, 1200)
    dataclasses.replace(lc, loom_mha_head_gate=True).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, 'loom_mha_head_gate must be bool'):
      dataclasses.replace(lc, loom_mha_head_gate='true').validate(16, 75, 1200)

  def test_context_only_mixture_and_gate_gradient(self):
    # A closed context gate must preserve localO, including the empty-history case.
    x = jnp.ones((1, 2, 8))
    context = jnp.arange(12, dtype=jnp.float32).reshape(1, 2, 2, 3)
    local_o = jnp.full_like(context, 7)
    mha = SimpleNamespace(loom_cfg=lf.LoomConfig(loom_mha_head_gate=True))
    logits = jnp.array([[[-100., 100.], [0., 1.]]])
    gate = jax.nn.sigmoid(logits)[..., None]
    actual = lf.mix_attention_outputs(mha, x, context, local_o, gate_logits=logits)
    np.testing.assert_allclose(actual, local_o + gate * context)
    np.testing.assert_array_equal(actual[0, 0, 0], local_o[0, 0, 0])
    grad = jax.grad(lambda z: lf.mix_attention_outputs(mha, x, context, local_o, gate_logits=z).sum())(logits)
    np.testing.assert_allclose(grad, (context * gate * (1 - gate)).sum(-1), atol=1e-6)
    np.testing.assert_array_equal(
        lf.mix_attention_outputs(mha, x, jnp.zeros_like(context), local_o, gate_logits=logits), local_o)
    mha.loom_cfg = lf.LoomConfig()
    np.testing.assert_array_equal(lf.mix_attention_outputs(mha, x, context, local_o), local_o + context)

  def test_medium_budget_and_execution_settings(self):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / 'loom_merge_test').mkdir()
      for exp in ('LoomFormerMedium', 'LoomFormerMediumMHAHeadGate'):
        cfg = _init_cfg(tmp, [f'exp_name={exp}', 'per_device_batch_size=1',
                             'max_target_length=128', 'loom_pallas=False', 'loom_splash=False'])
        model, mesh = _make_model_and_mesh(cfg)
        tok = jnp.ones((1, 128), jnp.int32)
        pos = jnp.arange(128)[None]
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          tree = jax.eval_shape(lambda key: model.init({'params': key},
              tok, pos, tok, jnp.ones_like(tok, dtype=jnp.float32), tok, enable_dropout=False), jax.random.PRNGKey(0))
        params = max_utils.unbox_logicallypartioned(tree['params'])
        leaves = jax.tree.leaves_with_path(params)
        self.assertEqual(sum(np.prod(v.shape) for _, v in leaves), 432112228)
        gate_params = [v for p, v in leaves if 'W_head_gate' in jax.tree_util.keystr(p)]
        self.assertEqual(sum(np.prod(v.shape) for v in gate_params), 345600 if cfg.loom_mha_head_gate else 0)
      cfg = _init_cfg(tmp, ['exp_name=LoomFormerMediumMHAHeadGate'])
      self.assertTrue(cfg.loom_mha_head_gate and cfg.loom_pallas and cfg.loom_splash)
      self.assertFalse(cfg.rope_overwrite or cfg.qk_norm)
      self.assertEqual(cfg.compare_runs, ['LoomFormerMedium'])
      self.assertEqual((cfg.mlp_dim, cfg.loom_ffn_m_dim, cfg.loom_last_ffn_x_dim), (2505, 1128, 3893))
      self.assertEqual(cfg.remat_policy, 'full')
      self.assertEqual((cfg.sa_block_q, cfg.sa_block_kv, cfg.sa_block_kv_compute), (1024, 1024, 512))
      self.assertTrue(cfg.sa_use_fused_bwd_kernel)

  def test_native_and_pallas_full_model_all_gradients(self):
    # Interpret actual packed Pallas reads/writes on CPU; include both regular
    # M-writing layers and the explicit final layer, plus the Pythia shared wrapper.
    original_read, original_write = lp.read, lp.write
    def read(*args, **kwargs):
      return original_read(*args, **kwargs, interpret=True)
    def write(*args, **kwargs):
      return original_write(*args, **kwargs, interpret=True)
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / 'loom_merge_test').mkdir()
      for exp in ('LoomFormerMediumMHAHeadGate', 'LoomPythia2p8B'):
        with self.subTest(exp=exp):
          common = [f'exp_name={exp}', 'loom_mha_head_gate=True', 'base_emb_dim=128',
              'base_num_query_heads=4', 'base_num_kv_heads=4', 'head_dim=32',
              'base_mlp_dim=128', 'base_num_decoder_layers=2', 'vocab_size=64',
              'loom_d_k=8', 'loom_d_r=64', 'loom_rope_dim=8', 'loom_ffn_m_dim=64',
              'loom_last_ffn_x_dim=128', 'max_target_length=128', 'per_device_batch_size=1',
              'dtype=float32', 'weight_dtype=float32', 'remat_policy=none', 'loom_splash=False',
              'logits_fp32_output_bf16_backward=False']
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
            params = max_utils.unbox_logicallypartioned(variables['params'])
            kernels = [v for p, v in jax.tree.leaves_with_path(params) if 'W_head_gate' in jax.tree_util.keystr(p)]
            all_w = np.concatenate([np.asarray(v).ravel() for v in kernels])
            self.assertGreater(np.std(all_w), .005)
            self.assertLess(np.std(all_w), .007)
            self.assertGreater(np.count_nonzero(all_w), .99 * all_w.size)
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
            gate_grads = []
            for (path, ref), value in zip(jax.tree.leaves_with_path(g_expected), jax.tree.leaves(grads)):
              self.assertTrue(bool(jnp.all(jnp.isfinite(value))), jax.tree_util.keystr(path))
              np.testing.assert_allclose(value, ref, rtol=5e-4, atol=2e-7, err_msg=jax.tree_util.keystr(path))
              if 'W_head_gate' in jax.tree_util.keystr(path):
                gate_grads.append(value)
            self.assertTrue(gate_grads)
            self.assertGreater(sum(float(jnp.linalg.norm(v)) for v in gate_grads), 0.)


if __name__ == '__main__':
  unittest.main()
