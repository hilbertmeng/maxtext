"""ContextHeadMix (wo_only / both) and accelerated single-pass Flash Pre-Compose (PreDCG4 / PreDCG2) tests."""
import dataclasses
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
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
from layers import dc_pallas as dcp
from layers import loomformer as lf
from layers import loom_pallas as lp
from loomformer_merge_test import _init_cfg, _make_model_and_mesh


class LoomCtxPreDCTest(unittest.TestCase):
  def test_config_validation(self):
    lc = lf.LoomConfig()
    self.assertEqual(lc.loom_ctx_head_mix, "none")
    self.assertEqual(lc.loom_attention, "splash")
    self.assertTrue(lc.loom_pre_dc_diag_gate)
    lc.validate(16, 75, 1200)

    for mix_mode in ("wo_only", "both"):
      dataclasses.replace(lc, loom_ctx_head_mix=mix_mode).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "Unknown loom_ctx_head_mix"):
      dataclasses.replace(lc, loom_ctx_head_mix="invalid").validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "Llama LoomFormer backbone"):
      dataclasses.replace(lc, loom_backbone="pythia", loom_ctx_head_mix="wo_only").validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "cannot combine with loom_mha_head_gate"):
      dataclasses.replace(lc, loom_ctx_head_mix="wo_only", loom_mha_head_gate=True).validate(16, 75, 1200)

    for attn in ("pre_dc_flash", "pre_dc_ref"):
      dataclasses.replace(lc, loom_attention=attn, loom_dc_num_groups=4).validate(16, 75, 1200)
      dataclasses.replace(lc, loom_attention=attn, loom_dc_num_groups=2).validate(16, 75, 1200)

  def test_ctx_head_mix_routing_and_algebraic_equivalence(self):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      cfg = _init_cfg(tmp, [
          "exp_name=LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWO",
          "base_emb_dim=64", "base_num_query_heads=4", "base_num_kv_heads=4", "head_dim=16",
          "base_mlp_dim=128", "base_num_decoder_layers=2", "vocab_size=64",
          "loom_d_k=8", "loom_d_r=32", "loom_rope_dim=8",
          "max_target_length=128", "per_device_batch_size=1",
          "dtype=float32", "weight_dtype=float32", "matmul_precision=highest",
      ])
      _, mesh = _make_model_and_mesh(cfg)
      ctx = jax.random.normal(jax.random.PRNGKey(1), (2, 5, 4, 16), jnp.float32)
      local_o = jax.random.normal(jax.random.PRNGKey(2), (2, 5, 4, 16), jnp.float32)
      x = jax.random.normal(jax.random.PRNGKey(3), (2, 5, 64), jnp.float32)
      xr = jax.nn.gelu(jax.random.normal(jax.random.PRNGKey(4), (2, 5, 32), jnp.float32))

      lc = lf.LoomConfig.from_config(cfg)
      mixer = lf.HeadCompose(config=cfg, loom_cfg=lc, num_groups=1, diag_gate=True, up_lead_axis=None)
      pre_mixer = lf.HeadCompose(config=cfg, loom_cfg=lc, num_groups=2, diag_gate=True, up_lead_axis=None)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        v_pre = pre_mixer.init(jax.random.PRNGKey(15), x, xr, method=pre_mixer.weights)
        p_pre = max_utils.unbox_logicallypartioned(v_pre["params"])
        np.testing.assert_allclose(jax.nn.sigmoid(p_pre["b_rg"]), lc.loom_read_gate_init, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(jax.nn.sigmoid(p_pre["b_rg_bar"]), 0.9, rtol=1e-6, atol=1e-6)
        w_pre0 = pre_mixer.apply({"params": p_pre}, x, xr, method=pre_mixer.weights)
        u_pre_raw0 = jnp.einsum("btm,mghk->btghk", xr, p_pre["W_u2"]["kernel"]) + p_pre["W_u2"]["bias"]
        expected_pre0 = 0.9 * jnp.eye(2, dtype=jnp.float32) + (
            (2 ** -0.5) * lc.loom_read_gate_init * lf.rms_norm_unit(u_pre_raw0, lc.loom_read_key_eps)
        )
        np.testing.assert_allclose(w_pre0, expected_pre0, rtol=1e-5, atol=1e-6)

        v_init = mixer.init(jax.random.PRNGKey(5), ctx, x, xr)
        params = max_utils.unbox_logicallypartioned(v_init["params"])
        np.testing.assert_allclose(params["W_rg"]["kernel"], 0.0)
        np.testing.assert_allclose(params["W_rg_bar"]["kernel"], 0.0)
        np.testing.assert_allclose(jax.nn.sigmoid(params["b_rg"]), lc.loom_read_gate_init, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(jax.nn.sigmoid(params["b_rg_bar"]), 0.9, rtol=1e-6, atol=1e-6)
        u_raw0 = jnp.einsum("btm,mji->btji", xr, params["W_u2"]["kernel"]) + params["W_u2"]["bias"]
        step0 = mixer.apply({"params": params}, ctx, x, xr)
        expected0 = 0.9 * ctx + jnp.einsum(
            "btji,btid->btjd", (4 ** -0.5) * lc.loom_read_gate_init * lf.rms_norm_unit(u_raw0, lc.loom_read_key_eps), ctx
        )
        np.testing.assert_allclose(step0, expected0, rtol=1e-5, atol=1e-6)

        params["W_rg"]["kernel"] = jax.random.normal(jax.random.PRNGKey(6), (64, 4), jnp.float32) * 0.1
        params["W_rg_bar"]["kernel"] = jax.random.normal(jax.random.PRNGKey(7), (64, 4), jnp.float32) * 0.1
        mixed = mixer.apply({"params": params}, ctx, x, xr)

        u_raw = jnp.einsum("btm,mji->btji", xr, params["W_u2"]["kernel"]) + params["W_u2"]["bias"]
        g = jax.nn.sigmoid(x @ params["W_rg"]["kernel"] + params["b_rg"])[..., None]
        g_bar = jax.nn.sigmoid(x @ params["W_rg_bar"]["kernel"] + params["b_rg_bar"])[..., None]
        u_mat = (4 ** -0.5) * g * lf.rms_norm_unit(u_raw, lc.loom_read_key_eps) + g_bar * jnp.eye(4)
        expected = jnp.einsum("btji,btid->btjd", u_mat, ctx)
        np.testing.assert_allclose(mixed, expected, rtol=1e-5, atol=1e-6)

        mha_wo = SimpleNamespace(
            loom_cfg=dataclasses.replace(lc, loom_ctx_head_mix="wo_only"),
            ctx_head_mix=lambda c, x_, xr_, gate_logits=None: mixed,
        )
        o_wo, o_write = lf.resolve_attention_outputs(mha_wo, x, xr, ctx, local_o)
        np.testing.assert_allclose(o_wo, local_o + expected, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(o_write, local_o + ctx, rtol=1e-6, atol=1e-6)

        mha_both = SimpleNamespace(
            loom_cfg=dataclasses.replace(lc, loom_ctx_head_mix="both"),
            ctx_head_mix=lambda c, x_, xr_, gate_logits=None: mixed,
        )
        o_wo_b, o_write_b = lf.resolve_attention_outputs(mha_both, x, xr, ctx, local_o)
        np.testing.assert_allclose(o_wo_b, local_o + expected, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(o_write_b, local_o + expected, rtol=1e-5, atol=1e-6)

  def test_single_pass_pre_dc_pallas_forward_and_backward_parity(self):
    bsz, seq_len, num_heads, d_qk, d_v = 2, 512, 16, 75, 75
    q = jax.random.normal(jax.random.PRNGKey(1), (bsz, seq_len, num_heads, d_qk), jnp.float32) * 0.3
    k = jax.random.normal(jax.random.PRNGKey(2), (bsz, seq_len, num_heads, d_qk), jnp.float32) * 0.3
    v = jax.random.normal(jax.random.PRNGKey(3), (bsz, seq_len, num_heads, d_v), jnp.float32) * 0.3
    do = jax.random.normal(jax.random.PRNGKey(4), (bsz, seq_len, num_heads, d_v), jnp.float32)
    seg = jnp.concatenate([
        jnp.ones((bsz, 100), jnp.int32),
        jnp.full((bsz, 156), 2, jnp.int32),
        jnp.full((bsz, 256), 3, jnp.int32),
    ], axis=1)
    tile_cfg = SimpleNamespace(
        matmul_precision="highest",
        dc_grouped_block_q=128,
        dc_grouped_block_kv=256,
        dc_grouped_block_kv_compute=128,
        dc_grouped_bwd_block_q=128,
        dc_grouped_bwd_block_kv=256,
        dc_grouped_bwd_block_kv_compute=128,
        dc_vmem_mib=48,
        bam_splash_residual_name=None,
    )

    for num_groups in (4, 2):
      with self.subTest(num_groups=num_groups):
        m = num_heads // num_groups
        w_pre = (
            jnp.eye(m, dtype=jnp.float32)[None, None, None]
            + jax.random.normal(jax.random.PRNGKey(10 + num_groups), (bsz, seq_len, num_groups, m, m), jnp.float32) * 0.25
        )
        (_, out_ref), grads_ref = jax.value_and_grad(
            lambda q_, k_, v_, w_: (
                jnp.sum(dcp._reference_pre_dc_attention(
                    q_, k_, v_, w_, seg_ids=seg, dot_prec=jax.lax.Precision.HIGHEST, strictly_causal=True) * do),
                dcp._reference_pre_dc_attention(
                    q_, k_, v_, w_, seg_ids=seg, dot_prec=jax.lax.Precision.HIGHEST, strictly_causal=True),
            ), argnums=(0, 1, 2, 3), has_aux=True)(q, k, v, w_pre)
        (_, out_pal), grads_pal = jax.value_and_grad(
            lambda q_, k_, v_, w_: (
                jnp.sum(dcp.pre_dc_flash_attention(
                    q_, k_, v_, w_, decoder_segment_ids=seg, config=tile_cfg,
                    dot_prec=jax.lax.Precision.HIGHEST, strictly_causal=True, interpret=True) * do),
                dcp.pre_dc_flash_attention(
                    q_, k_, v_, w_, decoder_segment_ids=seg, config=tile_cfg,
                    dot_prec=jax.lax.Precision.HIGHEST, strictly_causal=True, interpret=True),
            ), argnums=(0, 1, 2, 3), has_aux=True)(q, k, v, w_pre)
        for t0 in (0, 100, 256):
          np.testing.assert_array_equal(out_pal[:, t0], 0.0)
        np.testing.assert_allclose(out_pal, out_ref, rtol=1e-5, atol=1e-5)
        for name, g_pal, g_ref in zip(("dq", "dk", "dv", "dw_pre"), grads_pal, grads_ref):
          self.assertTrue(bool(jnp.all(jnp.isfinite(g_pal))), name)
          np.testing.assert_allclose(g_pal, g_ref, rtol=1e-4, atol=1e-5, err_msg=f"G={num_groups} {name}")

  def test_formal_medium_budgets_and_wd_mults(self):
    expected = {
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinear": (432132628, "none", "splash", True, 4, 3238, 3904),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWO": (432133060, "wo_only", "splash", True, 4, 3209, 3876),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixBoth": (432133060, "both", "splash", True, 4, 3209, 3876),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOPreDCG4": (432134212, "wo_only", "pre_dc_flash", False, 4, 3199, 3868),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOPreDCG2": (432131476, "wo_only", "pre_dc_flash", False, 2, 3195, 3853),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOSymPreDCG4": (432130900, "wo_only", "pre_dc_flash", True, 4, 3194, 3856),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOSymPreDCG2": (432131764, "wo_only", "pre_dc_flash", True, 2, 3189, 3859),
    }
    zero_wd_suffixes = {
        "scale", "bias", "w1_bias", "w2_bias",
        "b_rg", "b_rg_bar", "b_wg", "b_sg",
        "c_qk", "c_vo", "q_norm_scale", "k_norm_scale",
    }
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      for exp, (target_params, mix_mode, attn_mode, diag_gate, dc_groups, mlp_body, mlp_last) in expected.items():
        with self.subTest(exp=exp):
          cfg = _init_cfg(tmp, [f"exp_name={exp}", "per_device_batch_size=1", "max_target_length=128"])
          self.assertEqual(cfg.loom_ctx_head_mix, mix_mode)
          self.assertEqual(cfg.loom_attention, attn_mode)
          self.assertEqual(cfg.loom_pre_dc_diag_gate, diag_gate)
          self.assertEqual(cfg.loom_dc_num_groups, dc_groups)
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

  def test_xl(self):
    for exp in ["LoomFormerXLRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWriteSymWOOnly", "LoomFormerXLRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWriteSymPreDCG4", "LoomFormerXLRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWriteSymPreDCG4SenderGate"]:
      with self.subTest(exp=exp):
        self._check_serial(exp)

  def _check_serial(self, exp):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      cfg = _init_cfg(tmp, [f'exp_name={exp}', 'per_device_batch_size=1', 'max_target_length=128'])
      self.assertEqual(cfg.loom_ffn_m_write_content_norm, exp.endswith('WriteNorm') or 'EmbedAndFFNMNorm' in exp)
      self.assertEqual(cfg.loom_embed_write_divisor, None)
      self.assertTrue(cfg.loom_post_attn_write)
      if exp.endswith("SymWOOnly"):
        self.assertEqual(cfg.loom_attention, "splash")
        self.assertEqual(cfg.loom_ctx_head_mix, "wo_only")
        self.assertFalse(cfg.loom_ctx_sender_gate)
      self.assertEqual(cfg.rope_overwrite, 'RoPEOverwrite' in exp)
      self.assertTrue((cfg.loom_serial_ffn_m == ('Serial' in exp)) and cfg.loom_pallas and cfg.loom_splash)
      model, mesh = _make_model_and_mesh(cfg)
      tok = jnp.ones((1, 128), jnp.int32)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        tree = jax.eval_shape(lambda key: model.init({'params': key}, tok, jnp.arange(128)[None],
            tok, tok.astype(jnp.float32), tok, enable_dropout=False), jax.random.PRNGKey(0))
      params = max_utils.unbox_logicallypartioned(tree['params'])
      self.assertEqual(sum(np.prod(x.shape) for x in jax.tree.leaves(params)), 1432450276 if exp.endswith('SymWOOnly') else 1432447156 + 53760 * int(exp.endswith('SenderGate')))

  def test_native_and_fused_full_model_gradients(self):
    original_read, original_write = lp.read, lp.write
    original_pre_dc = dcp.pre_dc_flash_attention

    def read(*args, **kwargs):
      self.assertEqual(kwargs["qk_cols"], 24)
      return original_read(*args, **kwargs, interpret=True)

    def write(*args, **kwargs):
      return original_write(*args, **kwargs, interpret=True)

    def pre_dc(*args, **kwargs):
      return original_pre_dc(*args, **kwargs, interpret=True)

    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      for exp, extra in (
          ("LoomFormerXLRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWriteSymWOOnly", ["base_emb_dim=640", "base_num_query_heads=20", "base_num_kv_heads=20"]),
          ("LoomFormerXLRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWriteSymPreDCG4", ["base_emb_dim=640", "base_num_query_heads=20", "base_num_kv_heads=20"]),
          ("LoomFormerXLRoPEOverwriteSerialFFNMLinearEmbedAndFFNMNormPostAttnWriteSymPreDCG4SenderGate", ["base_emb_dim=640", "base_num_query_heads=20", "base_num_kv_heads=20"]),
          ("LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWO", []),
          ("LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOPreDCG4", ["loom_dc_num_groups=2"]),
          ("LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOSymPreDCG4", ["loom_dc_num_groups=2"]),
          ("LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOSymPreDCG2", ["loom_dc_num_groups=2"]),
      ):
        with self.subTest(exp=exp):
          common = [
              f"exp_name={exp}", "base_emb_dim=128",
              "base_num_query_heads=4", "base_num_kv_heads=4", "head_dim=32",
              "base_mlp_dim=160", "base_num_decoder_layers=2", "vocab_size=64",
              "loom_d_k=8", "loom_d_r=64", "loom_rope_dim=8",
              "loom_last_ffn_x_dim=192", "max_target_length=128", "per_device_batch_size=1",
              "dtype=float32", "weight_dtype=float32", "remat_policy=none", "loom_splash=False",
              "matmul_precision=highest", "logits_fp32_output_bf16_backward=False",
          ]
          overrides = {item.split("=")[0] for item in extra}
          common = [item for item in common if item.split("=")[0] not in overrides] + extra
          ref_extra = ["loom_pallas=False"] + (["loom_attention=pre_dc_ref"] if "PreDC" in exp else [])
          cfg_ref = _init_cfg(tmp, common + ref_extra)
          cfg_opt = _init_cfg(tmp, common + ["loom_pallas=True"])
          ref_model, mesh = _make_model_and_mesh(cfg_ref)
          opt_model, _ = _make_model_and_mesh(cfg_opt)
          tok = jax.random.randint(jax.random.PRNGKey(7), (1, 128), 1, 64)
          seg = jnp.repeat(jnp.array([[1, 2]]), 64, axis=1)
          pos = jnp.tile(jnp.arange(64), 2)[None]
          target = jnp.roll(tok, -1, axis=1)
          mask = jnp.ones_like(tok, dtype=jnp.float32)

          with mesh, nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
            variables = ref_model.init({"params": jax.random.PRNGKey(0)}, tok, pos, target, mask, seg, enable_dropout=False)
            flat, treedef = jax.tree_util.tree_flatten_with_path(variables["params"])
            perturbed = []
            for idx, (path, val) in enumerate(flat):
              raw_v = max_utils.unbox_logicallypartioned(val)
              if "W_send" in jax.tree_util.keystr(path) or ("W_rg" in jax.tree_util.keystr(path) and "kernel" in jax.tree_util.keystr(path)):
                new_v = jax.random.normal(jax.random.PRNGKey(500 + idx), raw_v.shape, raw_v.dtype) * 0.05
                val = val.replace(value=new_v) if hasattr(val, "replace") else new_v
              perturbed.append(val)
            params = jax.tree_util.tree_unflatten(treedef, perturbed)

            def loss_fn(m, p):
              xent, _, _ = m.apply({"params": p}, tok, pos, target, mask, seg, enable_dropout=False)
              return jnp.mean(xent)

            ref_loss, ref_grads = jax.jit(jax.value_and_grad(lambda p: loss_fn(ref_model, p)))(params)
            with mock.patch.object(lf, "is_tpu_target", return_value=True), \
                 mock.patch.object(lp, "read", side_effect=read), \
                 mock.patch.object(lp, "write", side_effect=write), \
                 mock.patch.object(dcp, "pre_dc_flash_attention", side_effect=pre_dc):
              opt_loss, opt_grads = jax.jit(jax.value_and_grad(lambda p: loss_fn(opt_model, p)))(params)

            self.assertTrue(bool(jnp.isfinite(opt_loss)))
            np.testing.assert_allclose(opt_loss, ref_loss, rtol=1e-5, atol=1e-6)
            ref_grads = max_utils.unbox_logicallypartioned(ref_grads)
            opt_grads = max_utils.unbox_logicallypartioned(opt_grads)
            for (path, g_ref), g_opt in zip(jax.tree.leaves_with_path(ref_grads), jax.tree.leaves(opt_grads)):
              self.assertTrue(bool(jnp.all(jnp.isfinite(g_opt))), jax.tree_util.keystr(path))
              np.testing.assert_allclose(g_opt, g_ref, rtol=5e-4, atol=2e-7, err_msg=jax.tree_util.keystr(path))


if __name__ == "__main__":
  unittest.main()
