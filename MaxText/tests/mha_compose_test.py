"""Budget and inclusive-causal checks for matched MHA composition controls."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from flax.linen import partitioning as nn_partitioning
import max_utils
from layers import dc_pallas as dc
from loomformer_merge_test import _init_cfg, _make_model_and_mesh

CASES = {
    'MHAMediumPropSplashFP32CETruePile': (3200, 0, False, False),
    'MHAMediumPropSymWOR128TruePile': (3137, -31392, False, True),
    'MHAMediumPropSymPreDCG2R128TruePile': (3142, -4608, True, False),
    'MHAMediumPropSymWOPreDCG2R128TruePile': (3122, -14400, True, True),
}


class MHAComposeTest(unittest.TestCase):
  def test_budget(self):
    for exp, (width, delta, pre, post) in CASES.items():
      with self.subTest(exp=exp), tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / 'loom_merge_test').mkdir()
        cfg = _init_cfg(tmp, ['exp_name=' + exp, 'per_device_batch_size=1', 'max_target_length=128'])
        self.assertFalse(cfg.bam_enabled or cfg.qk_norm or cfg.mha_head_gate)
        self.assertTrue(cfg.cast_logits_to_fp32 and cfg.sa_use_fused_bwd_kernel)
        self.assertEqual((cfg.bam_partial_rope_nope_dim, cfg.remat_policy, cfg.mlp_dim), (1, 'full', width))
        self.assertEqual((cfg.loom_attention == 'pre_dc_flash', cfg.loom_ctx_head_mix == 'wo_only'), (pre, post))
        if pre or post:
          self.assertEqual((cfg.loom_d_r, cfg.loom_dc_num_groups, cfg.loom_pre_dc_diag_gate), (128, 2, True))
        model, mesh = _make_model_and_mesh(cfg)
        tok = jnp.ones((1, 128), jnp.int32)
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          tree = jax.eval_shape(lambda key: model.init({'params': key}, tok, jnp.arange(128)[None],
              tok, tok.astype(jnp.float32), tok, enable_dropout=False), jax.random.PRNGKey(0))
        leaves = jax.tree.leaves_with_path(max_utils.unbox_logicallypartioned(tree['params']))
        self.assertEqual(sum(np.prod(v.shape) for _, v in leaves), 432121200 + delta)
        self.assertEqual(sum(np.prod(v.shape) for p, v in leaves if 'W_r1' in jax.tree_util.keystr(p)),
                         18 * 1200 * 128 if pre or post else 0)

  def test_model_gradients(self):
    original = dc.pre_dc_flash_attention
    def interpreted(*args, **kw):
      self.assertFalse(kw['strictly_causal'])
      return original(*args, **kw, interpret=True)
    for exp, (_, _, pre, post) in list(CASES.items())[1:]:
      with self.subTest(exp=exp), tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / 'loom_merge_test').mkdir()
        cfg = _init_cfg(tmp, ['exp_name=' + exp, 'attention=dot_product', 'base_emb_dim=124',
            'base_num_query_heads=4', 'base_num_kv_heads=4', 'head_dim=31', 'loom_d_r=32',
            'base_mlp_dim=128', 'base_num_decoder_layers=2', 'vocab_size=64', 'max_target_length=128',
            'per_device_batch_size=1', 'dtype=float32', 'weight_dtype=float32', 'remat_policy=none',
            'matmul_precision=highest'])
        model, mesh = _make_model_and_mesh(cfg)
        tok = jax.random.randint(jax.random.PRNGKey(7), (1, 128), 1, 64)
        pos, seg = jnp.arange(128)[None], jnp.repeat(jnp.array([[1, 2]]), 64, axis=1)
        args = (tok, pos, jnp.roll(tok, -1, axis=1), jnp.ones_like(tok, jnp.float32), seg)
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          params = model.init({'params': jax.random.PRNGKey(0)}, *args, enable_dropout=False)['params']
          def loss(p):
            return jnp.mean(model.apply({'params': p}, *args, enable_dropout=False)[0])
          value, grads = jax.jit(jax.value_and_grad(loss))(params)
          self.assertTrue(bool(jnp.isfinite(value)))
          if pre:
            with mock.patch.object(dc, 'pre_dc_flash_attention', side_effect=interpreted) as call:
              actual, grad = jax.jit(jax.value_and_grad(loss))(params)
            self.assertTrue(call.called)
            np.testing.assert_allclose(value, actual, atol=1e-6)
            for a, b in zip(jax.tree.leaves(grads), jax.tree.leaves(grad)):
              np.testing.assert_allclose(a, b, atol=3e-6, rtol=5e-4)
          for name in ['W_r1'] + ['ctx_head_mix'] * post + ['pre_dc'] * pre:
            norms = [float(jnp.linalg.norm(v)) for p, v in jax.tree.leaves_with_path(grads)
                     if name in jax.tree_util.keystr(p)]
            self.assertGreater(sum(norms), 0.)


if __name__ == '__main__':
  unittest.main()
