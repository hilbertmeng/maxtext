"""Row-Guided MRead (`loom_row_read_probes > 0`) kernel, Step-0 init, budget, and full-model gradient parity tests."""
import dataclasses
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from flax.linen import partitioning as nn_partitioning

sys.path.insert(0, "MaxText")
sys.path.insert(0, "MaxText/tests")
import max_utils
import train
from layers import loom_pallas as lp
from layers import loomformer as lf
from loomformer_merge_test import _init_cfg, _make_model_and_mesh


def _ref_shifted_row_read(m, probes, shift, m_norm_eps, scale):
  if shift is not None:
    prev = jnp.concatenate((jnp.zeros_like(m[:, :1]), m[:, :-1]), axis=1)
    mr = m.astype(jnp.float32) + shift.astype(jnp.float32)[..., None] * (prev.astype(jnp.float32) - m.astype(jnp.float32))
  else:
    mr = m.astype(jnp.float32)
  if m_norm_eps is not None:
    mr = mr * jax.lax.rsqrt(jnp.mean(jnp.square(mr), axis=(-2, -1), keepdims=True) + m_norm_eps)
  m_tilde = mr.astype(m.dtype)
  s = jnp.einsum("btkd,btrd->brkt", m_tilde, probes, preferred_element_type=jnp.float32) * scale
  return s.astype(m.dtype)


class LoomRowReadTest(unittest.TestCase):
  def test_config_validation(self):
    lc = lf.LoomConfig()
    self.assertEqual(lc.loom_row_read_probes, 0)
    self.assertFalse(lc.loom_ffn_m_write_content_norm)
    lc.validate(16, 75, 1200)
    dataclasses.replace(lc, loom_row_read_probes=4, loom_ffn_m_write_content_norm=True).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "non-negative int"):
      dataclasses.replace(lc, loom_row_read_probes=-1).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "Llama LoomFormer backbone"):
      dataclasses.replace(lc, loom_backbone="pythia", loom_row_read_probes=4).validate(16, 75, 1200)

  def test_shifted_row_read_pallas_forward_and_backward_parity(self):
    bsz, seq_len, k_slots, r_probes, head_dim = 2, 256, 32, 4, 75
    m = jax.random.normal(jax.random.PRNGKey(1), (bsz, seq_len, k_slots, head_dim), jnp.float32) * 0.5
    probes = lf.rms_norm_unit(
        jax.random.normal(jax.random.PRNGKey(2), (bsz, seq_len, r_probes, head_dim), jnp.float32), 1e-4
    )
    shift_raw = jax.nn.sigmoid(jax.random.normal(jax.random.PRNGKey(3), (bsz, seq_len, k_slots), jnp.float32))
    valid = (jnp.arange(seq_len)[None, :] > 0) & (jnp.arange(seq_len)[None, :] != 128)
    shift = jnp.where(valid[..., None], shift_raw, 0.0)
    cot = jax.random.normal(jax.random.PRNGKey(4), (bsz, 8, k_slots, seq_len), jnp.float32)
    scale = 1.0 / float(head_dim)

    for carry in (False, True):
      with self.subTest(carry=carry):
        def loss_ref(m_, p_, sh_raw_):
          sh_ = jnp.where(valid[..., None], jax.nn.sigmoid(sh_raw_), 0.0)
          s = _ref_shifted_row_read(m_, p_, sh_, 1e-5, scale)
          s_pad = jnp.pad(s, ((0, 0), (0, 4), (0, 0), (0, 0)))
          return jnp.sum(s_pad * cot), s

        def loss_pal(m_, p_, sh_raw_):
          sh_ = jnp.where(valid[..., None], jax.nn.sigmoid(sh_raw_), 0.0)
          s_pad = lp.shifted_row_read(
              m_, p_, shift=sh_, m_norm=1e-5, scale=scale,
              forward_tile=128, reverse_tile=128, chunk=8, shift_carry=carry, interpret=True,
          )
          return jnp.sum(s_pad * cot), s_pad[:, :r_probes, :, :]

        sh_logits = jax.random.normal(jax.random.PRNGKey(3), (bsz, seq_len, k_slots), jnp.float32)
        (_, out_ref), grads_ref = jax.value_and_grad(loss_ref, argnums=(0, 1, 2), has_aux=True)(m, probes, sh_logits)
        (_, out_pal), grads_pal = jax.value_and_grad(loss_pal, argnums=(0, 1, 2), has_aux=True)(m, probes, sh_logits)
        np.testing.assert_allclose(out_pal, out_ref, rtol=1e-5, atol=1e-6)
        for name, g_pal, g_ref in zip(("dm", "dprobes", "dshift_logits"), grads_pal, grads_ref):
          self.assertTrue(bool(jnp.all(jnp.isfinite(g_pal))), name)
          np.testing.assert_allclose(g_pal, g_ref, rtol=1e-4, atol=1e-5, err_msg=f"carry={carry} {name}")

  def test_formal_medium_budgets_and_wd_mults(self):
    expected = {
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNorm": (432132628, 0, True, 3238, 3904),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormRowReadR4": (432131836, 4, True, 3217, 3874),
    }
    zero_wd_suffixes = {
        "scale", "bias", "w1_bias", "w2_bias",
        "b_rg", "b_rg_bar", "b_wg", "b_sg",
        "c_qk", "c_vo", "q_norm_scale", "k_norm_scale",
    }
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      for exp, (target_params, probes, ffn_norm, mlp_body, mlp_last) in expected.items():
        with self.subTest(exp=exp):
          cfg = _init_cfg(tmp, [f"exp_name={exp}", "per_device_batch_size=1", "max_target_length=128"])
          self.assertEqual(cfg.loom_row_read_probes, probes)
          self.assertEqual(cfg.loom_ffn_m_write_content_norm, ffn_norm)
          self.assertIsNone(cfg.loom_embed_write_divisor)
          self.assertEqual(cfg.mlp_dim, mlp_body)
          self.assertEqual(cfg.loom_last_ffn_x_dim, mlp_last)

          model, mesh = _make_model_and_mesh(cfg)
          tok = jnp.ones((1, 128), jnp.int32)
          with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
            shapes = jax.eval_shape(
                lambda key: model.init({"params": key}, tok, jnp.arange(128)[None], tok,
                                       jnp.ones_like(tok, dtype=jnp.float32), tok, enable_dropout=False),
                jax.random.PRNGKey(0),
            )
          params = max_utils.unbox_logicallypartioned(shapes["params"])
          total = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(params))
          self.assertEqual(total, target_params)

          wd_tree = train.get_wd_tree(cfg, params)
          for path, wd_val in jax.tree_util.tree_leaves_with_path(wd_tree):
            if path[-1].key in zero_wd_suffixes:
              self.assertEqual(wd_val, 0.0, f"{exp} {path}")
            else:
              self.assertAlmostEqual(wd_val, cfg.adam_weight_decay, places=6, msg=f"{exp} {path}")

  def test_step0_parent_equivalence_and_native_vs_pallas_gradients(self):
    original_read, original_write, original_row_read = lp.read, lp.write, lp.shifted_row_read

    def read(*args, **kwargs):
      return original_read(*args, **kwargs, interpret=True)

    def write(*args, **kwargs):
      return original_write(*args, **kwargs, interpret=True)

    def row_read(*args, **kwargs):
      return original_row_read(*args, **kwargs, interpret=True)

    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      common = [
          "base_emb_dim=128", "base_num_query_heads=4", "base_num_kv_heads=4", "head_dim=32",
          "base_mlp_dim=160", "base_num_decoder_layers=2", "vocab_size=64",
          "loom_d_k=8", "loom_d_r=64", "loom_rope_dim=8", "loom_last_ffn_x_dim=192",
          "max_target_length=128", "per_device_batch_size=1",
          "dtype=float32", "weight_dtype=float32", "remat_policy=none", "loom_splash=False",
          "matmul_precision=highest", "logits_fp32_output_bf16_backward=False",
      ]
      cfg_parent = _init_cfg(
          tmp, ["exp_name=LoomFormerMediumRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNorm", "loom_pallas=False"] + common
      )
      cfg_ref = _init_cfg(
          tmp, ["exp_name=LoomFormerMediumRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormRowReadR4", "loom_pallas=False"] + common
      )
      cfg_opt = _init_cfg(
          tmp, ["exp_name=LoomFormerMediumRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormRowReadR4", "loom_pallas=True"] + common
      )
      parent_model, mesh = _make_model_and_mesh(cfg_parent)
      ref_model, _ = _make_model_and_mesh(cfg_ref)
      opt_model, _ = _make_model_and_mesh(cfg_opt)

      tok = jax.random.randint(jax.random.PRNGKey(7), (1, 128), 1, 64)
      seg = jnp.repeat(jnp.array([[1, 2]]), 64, axis=1)
      pos = jnp.tile(jnp.arange(64), 2)[None]
      target = jnp.roll(tok, -1, axis=1)
      mask = jnp.ones_like(tok, dtype=jnp.float32)

      with mesh, nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
        v_parent = parent_model.init({"params": jax.random.PRNGKey(0)}, tok, pos, target, mask, seg, enable_dropout=False)
        v_child = ref_model.init({"params": jax.random.PRNGKey(0)}, tok, pos, target, mask, seg, enable_dropout=False)

        def loss_fn(m, p):
          xent, _, _ = m.apply({"params": p}, tok, pos, target, mask, seg, enable_dropout=False)
          return jnp.mean(xent)

        # Copy shared weights from parent into child (keeping W_rmix == 0) to verify exact Step-0 equivalence
        p_parent = max_utils.unbox_logicallypartioned(v_parent["params"])
        p_child_raw = max_utils.unbox_logicallypartioned(v_child["params"])
        flat_c, treedef_c = jax.tree_util.tree_flatten_with_path(p_child_raw)
        parent_map = {jax.tree_util.keystr(k): v for k, v in jax.tree_util.tree_leaves_with_path(p_parent)}
        synced = [parent_map.get(jax.tree_util.keystr(path), val) for path, val in flat_c]
        p_step0 = jax.tree_util.tree_unflatten(treedef_c, synced)

        parent_loss = jax.jit(lambda p: loss_fn(parent_model, p))(p_parent)
        step0_loss, step0_grads = jax.jit(jax.value_and_grad(lambda p: loss_fn(ref_model, p)))(p_step0)
        np.testing.assert_allclose(step0_loss, parent_loss, rtol=1e-6, atol=1e-6)
        rmix_norms = [
            float(jnp.linalg.norm(v))
            for k, v in jax.tree_util.tree_leaves_with_path(step0_grads)
            if "W_rmix" in jax.tree_util.keystr(k)
        ]
        self.assertTrue(len(rmix_norms) > 0 and all(nrm > 0.0 for nrm in rmix_norms), f"Step-0 W_rmix grads={rmix_norms}")

        # Now perturb W_rmix != 0 so both W_row and W_rmix carry active forward & backward flow, and check Pallas parity
        perturbed = []
        for idx, (path, val) in enumerate(flat_c):
          if "W_rmix" in jax.tree_util.keystr(path):
            val = jax.random.normal(jax.random.PRNGKey(900 + idx), val.shape, val.dtype) * 0.2
          perturbed.append(val)
        p_active = jax.tree_util.tree_unflatten(treedef_c, perturbed)

        ref_loss, ref_grads = jax.jit(jax.value_and_grad(lambda p: loss_fn(ref_model, p)))(p_active)
        with mock.patch.object(lf, "is_tpu_target", return_value=True), \
             mock.patch.object(lp, "read", side_effect=read), \
             mock.patch.object(lp, "write", side_effect=write), \
             mock.patch.object(lp, "shifted_row_read", side_effect=row_read):
          opt_loss, opt_grads = jax.jit(jax.value_and_grad(lambda p: loss_fn(opt_model, p)))(p_active)

        self.assertTrue(bool(jnp.isfinite(opt_loss)))
        np.testing.assert_allclose(opt_loss, ref_loss, rtol=1e-5, atol=1e-6)
        ref_grads = max_utils.unbox_logicallypartioned(ref_grads)
        opt_grads = max_utils.unbox_logicallypartioned(opt_grads)
        wrow_grad_norms = []
        for (path, g_ref), g_opt in zip(jax.tree.leaves_with_path(ref_grads), jax.tree.leaves(opt_grads)):
          ks = jax.tree_util.keystr(path)
          self.assertTrue(bool(jnp.all(jnp.isfinite(g_opt))), ks)
          if "W_row" in ks and "kernel" in ks:
            wrow_grad_norms.append(float(jnp.linalg.norm(g_opt)))
          np.testing.assert_allclose(g_opt, g_ref, rtol=5e-4, atol=5e-7, err_msg=ks)
        self.assertTrue(len(wrow_grad_norms) > 0 and all(nrm > 0.0 for nrm in wrow_grad_norms), str(wrow_grad_norms))


if __name__ == "__main__":
  unittest.main()
