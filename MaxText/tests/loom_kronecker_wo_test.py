"""Static and dynamic Kronecker W_o: algebraic equivalence, Medium budgets, wd_mults, and fused gradients."""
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
from layers import dc_pallas as dcp
from layers import loomformer as lf
from layers import loom_pallas as lp
from loomformer_merge_test import _init_cfg, _make_model_and_mesh


class LoomKroneckerWOTest(unittest.TestCase):
  def test_config_defaults_and_validation(self):
    lc = lf.LoomConfig()
    self.assertEqual(lc.loom_wo_type, "dense")
    self.assertEqual(lc.loom_wo_modes, 4)
    lc.validate(16, 75, 1200)

    for wo_type in ("kronecker_static", "kronecker_dynamic"):
      dataclasses.replace(lc, loom_wo_type=wo_type, loom_wo_modes=4).validate(16, 75, 1200)

    with self.assertRaisesRegex(ValueError, "Unknown loom_wo_type"):
      dataclasses.replace(lc, loom_wo_type="invalid").validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "loom_wo_modes must be a positive int"):
      dataclasses.replace(lc, loom_wo_type="kronecker_dynamic", loom_wo_modes=0).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "loom_wo_modes must be a positive int"):
      dataclasses.replace(lc, loom_wo_type="kronecker_static", loom_wo_modes=True).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "Llama LoomFormer backbone"):
      dataclasses.replace(lc, loom_backbone="pythia", loom_wo_type="kronecker_dynamic").validate(16, 75, 1200)
    self.assertEqual(lc.loom_ctx_head_mix, "none")
    for mix_mode in ("wo_only", "both"):
      dataclasses.replace(lc, loom_ctx_head_mix=mix_mode).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "Unknown loom_ctx_head_mix"):
      dataclasses.replace(lc, loom_ctx_head_mix="bad").validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "cannot combine with loom_mha_head_gate"):
      dataclasses.replace(lc, loom_ctx_head_mix="wo_only", loom_mha_head_gate=True).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "Llama LoomFormer backbone"):
      dataclasses.replace(lc, loom_backbone="pythia", loom_ctx_head_mix="both").validate(16, 75, 1200)
    self.assertEqual(lc.loom_ctx_key_mode, "none")
    for key_mode in ("shared", "per_head"):
      dataclasses.replace(lc, loom_ctx_head_mix="wo_only", loom_ctx_key_mode=key_mode).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "Unknown loom_ctx_key_mode"):
      dataclasses.replace(lc, loom_ctx_head_mix="wo_only", loom_ctx_key_mode="bad").validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "requires loom_ctx_head_mix != 'none'"):
      dataclasses.replace(lc, loom_ctx_head_mix="none", loom_ctx_key_mode="shared").validate(16, 75, 1200)
    self.assertEqual(lc.loom_ctx_mix_rank, 0)
    dataclasses.replace(lc, loom_ctx_head_mix="wo_only", loom_ctx_mix_rank=2).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "loom_ctx_mix_rank must be a nonnegative int"):
      dataclasses.replace(lc, loom_ctx_head_mix="wo_only", loom_ctx_mix_rank=-1).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "loom_ctx_mix_rank must be a nonnegative int"):
      dataclasses.replace(lc, loom_ctx_head_mix="wo_only", loom_ctx_mix_rank=True).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "requires loom_ctx_head_mix != 'none'"):
      dataclasses.replace(lc, loom_ctx_head_mix="none", loom_ctx_mix_rank=2).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "does not combine with loom_ctx_key_mode"):
      dataclasses.replace(lc, loom_ctx_head_mix="wo_only", loom_ctx_key_mode="shared", loom_ctx_mix_rank=2).validate(16, 75, 1200)
    self.assertEqual(lc.loom_ctx_mix_d_r, 0)
    for du in (64, 128):
      dataclasses.replace(lc, loom_ctx_head_mix="wo_only", loom_ctx_mix_d_r=du).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "loom_ctx_mix_d_r must be a nonnegative int"):
      dataclasses.replace(lc, loom_ctx_head_mix="wo_only", loom_ctx_mix_d_r=-1).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "loom_ctx_mix_d_r must be a nonnegative int"):
      dataclasses.replace(lc, loom_ctx_head_mix="wo_only", loom_ctx_mix_d_r=True).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "requires loom_ctx_head_mix != 'none'"):
      dataclasses.replace(lc, loom_ctx_head_mix="none", loom_ctx_mix_d_r=64).validate(16, 75, 1200)
    for attn in ("pre_dc_flash", "pre_dc_ref"):
      dataclasses.replace(lc, loom_attention=attn, loom_dc_num_groups=4).validate(16, 75, 1200)
      dataclasses.replace(lc, loom_attention=attn, loom_dc_num_groups=2).validate(16, 75, 1200)
    self.assertFalse(lc.loom_post_attn_write)
    dataclasses.replace(lc, loom_post_attn_write=True).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "loom_post_attn_write must be bool"):
      dataclasses.replace(lc, loom_post_attn_write="true").validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "Llama LoomFormer backbone"):
      dataclasses.replace(lc, loom_backbone="pythia", loom_post_attn_write=True).validate(16, 75, 1200)
    self.assertEqual(lc.loom_write_erase, "none")
    for mode in ("xw", "x"):
      dataclasses.replace(lc, loom_write_erase=mode).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "Unknown loom_write_erase"):
      dataclasses.replace(lc, loom_write_erase="bad").validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "Llama LoomFormer backbone"):
      dataclasses.replace(lc, loom_backbone="pythia", loom_write_erase="xw").validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "loom_write_erase_init must be in"):
      dataclasses.replace(lc, loom_write_erase="xw", loom_write_erase_init=2.0).validate(16, 75, 1200)
    with self.assertRaisesRegex(ValueError, "loom_write_erase_max must be in"):
      dataclasses.replace(lc, loom_write_erase="xw", loom_write_erase_max=2.0).validate(16, 75, 1200)

  def test_delta_write_erase_pallas_forward_backward_and_contraction(self):
    bsz, seq_len, vdim, kdim = 2, 256, 32, 75
    eps, erase_max = 1e-6, 1.5
    for n_heads, dt, rtol, atol in (
        (16, jnp.float32, 5e-5, 5e-6),
        (4, jnp.float32, 5e-5, 5e-6),
        (16, jnp.bfloat16, 3e-2, 6e-2),
    ):
      with self.subTest(n_heads=n_heads, dtype=str(dt)):
        keys = jax.random.split(jax.random.PRNGKey(90 + n_heads), 10)
        m_in = (jax.random.normal(keys[0], (bsz, seq_len, vdim, kdim), jnp.float32) * 0.8).astype(dt)
        o_a = (jax.random.normal(keys[1], (bsz, seq_len, n_heads, kdim), jnp.float32) * 0.4).astype(dt)
        wg_a = (jax.random.normal(keys[2], (bsz, seq_len, n_heads), jnp.float32) * 1.2).astype(dt)
        km_a = (jax.random.normal(keys[3], (bsz, seq_len, n_heads, vdim), jnp.float32) * 0.5).astype(dt)
        eg_a = (jax.random.normal(keys[4], (bsz, seq_len, n_heads), jnp.float32) * 1.5 - 0.3).astype(dt)
        o_f = (jax.random.normal(keys[5], (bsz, seq_len, n_heads, kdim), jnp.float32) * 0.4).astype(dt)
        wg_f = (jax.random.normal(keys[6], (bsz, seq_len, n_heads), jnp.float32) * 1.2).astype(dt)
        km_f = (jax.random.normal(keys[7], (bsz, seq_len, n_heads, vdim), jnp.float32) * 0.5).astype(dt)
        eg_f = (jax.random.normal(keys[8], (bsz, seq_len, n_heads), jnp.float32) * 1.5 - 0.3).astype(dt)
        cot = (jax.random.normal(keys[9], (bsz, seq_len, vdim, kdim), jnp.float32) * 0.5).astype(dt)

        def ref_fn(m, oa, wga, kma, ega, of, wgf, kmf, egf):
          m1 = lf.apply_m_write_group(
              m.astype(jnp.float32), (oa, wga, kma, ega), eps, dt, content_divisor=None, erase_max=erase_max
          )
          m2 = lf.apply_m_write_group(
              m1, (of, wgf, kmf, egf), eps, dt, content_divisor=1.0, erase_max=erase_max
          )
          return jnp.sum(m2.astype(dt).astype(jnp.float32) * cot.astype(jnp.float32)), m2.astype(dt)

        def opt_fn(m, oa, wga, kma, ega, of, wgf, kmf, egf):
          out = lp.write(
              m, [(oa, wga, kma, ega), (of, wgf, kmf, egf)],
              epsilon=eps, content_divisors=(None, 1.0), erase_max=erase_max,
              forward_tile=128, reverse_tile=128, interpret=True,
          )
          return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

        args = (m_in, o_a, wg_a, km_a, eg_a, o_f, wg_f, km_f, eg_f)
        (_, ref_out), ref_grads = jax.jit(jax.value_and_grad(ref_fn, argnums=tuple(range(9)), has_aux=True))(*args)
        (_, opt_out), opt_grads = jax.jit(jax.value_and_grad(opt_fn, argnums=tuple(range(9)), has_aux=True))(*args)
        np.testing.assert_allclose(opt_out.astype(jnp.float32), ref_out.astype(jnp.float32), rtol=rtol, atol=atol)
        for idx, (gr, go) in enumerate(zip(ref_grads, opt_grads)):
          self.assertTrue(bool(jnp.all(jnp.isfinite(go))), f"arg {idx}")
          np.testing.assert_allclose(go.astype(jnp.float32), gr.astype(jnp.float32), rtol=rtol, atol=atol, err_msg=f"arg {idx}")

    # Closed erase gates must match standard additive `write` identically; 16-head collision must strictly contract.
    m_base = jax.random.normal(jax.random.PRNGKey(201), (1, 128, vdim, kdim), jnp.float32)
    oa = jax.random.normal(jax.random.PRNGKey(202), (1, 128, 16, kdim), jnp.float32)
    wga = jax.random.normal(jax.random.PRNGKey(203), (1, 128, 16), jnp.float32)
    kma = jax.random.normal(jax.random.PRNGKey(204), (1, 128, 16, vdim), jnp.float32)
    closed_eg = jnp.full((1, 128, 16), -50.0, jnp.float32)
    add_only = lp.write(m_base, [(oa, wga, kma), (oa, wga, kma)], epsilon=eps, content_divisors=(None, 1.0), interpret=True)
    erase_closed = lp.write(
        m_base, [(oa, wga, kma, closed_eg), (oa, wga, kma, closed_eg)],
        epsilon=eps, content_divisors=(None, 1.0), erase_max=erase_max, interpret=True,
    )
    np.testing.assert_allclose(erase_closed, add_only, rtol=1e-6, atol=1e-6)

    # Worst-case 16-head identical key collision with zero write content and huge +20 erase logits:
    k_coll = jnp.broadcast_to(kma[:, :, :1, :], (1, 128, 16, vdim))
    zero_wg = jnp.full((1, 128, 16), -50.0, jnp.float32)
    max_eg = jnp.full((1, 128, 16), 20.0, jnp.float32)
    zero_o = jnp.zeros_like(oa)
    after_1 = lf.apply_m_write_group(m_base, (zero_o, zero_wg, k_coll, max_eg), eps, jnp.float32, erase_max=erase_max)
    self.assertLessEqual(float(jnp.max(jnp.linalg.norm(after_1, axis=(-2, -1)) / jnp.linalg.norm(m_base, axis=(-2, -1)))), 1.0 + 1e-5)
    k_unit = lf.rms_norm_unit(k_coll[:, :, 0, :], eps) / np.sqrt(vdim)
    proj_before = jnp.einsum("btv,btvk->btk", k_unit, m_base)
    proj_after = jnp.einsum("btv,btvk->btk", k_unit, after_1)
    # 1 - eta * 32 -> 1 - 1.5 * 32 / sqrt(2.25 + 1024) approx -0.4983, strictly in (-1, 1)
    ratio = jnp.linalg.norm(proj_after, axis=-1) / jnp.linalg.norm(proj_before, axis=-1)
    self.assertTrue(bool(jnp.all(ratio < 0.51)))

  def test_single_pass_pre_dc_pallas_forward_and_backward_parity(self):
    from types import SimpleNamespace
    bsz, seq_len, num_heads, d_qk, d_v = 2, 512, 16, 75, 75
    q = jax.random.normal(jax.random.PRNGKey(1), (bsz, seq_len, num_heads, d_qk), jnp.float32) * 0.3
    k = jax.random.normal(jax.random.PRNGKey(2), (bsz, seq_len, num_heads, d_qk), jnp.float32) * 0.3
    v = jax.random.normal(jax.random.PRNGKey(3), (bsz, seq_len, num_heads, d_v), jnp.float32) * 0.3
    do = jax.random.normal(jax.random.PRNGKey(4), (bsz, seq_len, num_heads, d_v), jnp.float32)
    # Mid-tile + tile-boundary segment transitions (100 + 156 + 256 = 512, divisible by 256 so Pallas runs!)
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
        # For G=2 (m=8), exercise multi-block 128/256 schedule by overriding block sizes via a wrapper if needed
        def loss_ref(q_, k_, v_, w_):
          out = dcp._reference_pre_dc_attention(
              q_, k_, v_, w_, seg_ids=seg, dot_prec=jax.lax.Precision.HIGHEST, strictly_causal=True
          )
          return jnp.sum(out * do), out

        def loss_pal(q_, k_, v_, w_):
          out = dcp.pre_dc_flash_attention(
              q_, k_, v_, w_, decoder_segment_ids=seg, config=tile_cfg,
              dot_prec=jax.lax.Precision.HIGHEST, strictly_causal=True, interpret=True,
          )
          return jnp.sum(out * do), out

        if num_groups == 2:
          q2 = jax.random.normal(jax.random.PRNGKey(21), (1, 1024, num_heads, d_qk), jnp.float32) * 0.3
          k2 = jax.random.normal(jax.random.PRNGKey(22), (1, 1024, num_heads, d_qk), jnp.float32) * 0.3
          v2 = jax.random.normal(jax.random.PRNGKey(23), (1, 1024, num_heads, d_v), jnp.float32) * 0.3
          do2 = jax.random.normal(jax.random.PRNGKey(24), (1, 1024, num_heads, d_v), jnp.float32)
          w2 = jnp.eye(m, dtype=jnp.float32)[None, None, None] + jax.random.normal(jax.random.PRNGKey(25), (1, 1024, 2, m, m), jnp.float32) * 0.25
          seg2 = jnp.concatenate([jnp.ones((1, 400), jnp.int32), jnp.full((1, 624), 2, jnp.int32)], axis=1)
          (_, out_ref), grads_ref = jax.value_and_grad(
              lambda q_, k_, v_, w_: (
                  jnp.sum(dcp._reference_pre_dc_attention(q_, k_, v_, w_, seg_ids=seg2, dot_prec=jax.lax.Precision.HIGHEST, strictly_causal=True) * do2),
                  dcp._reference_pre_dc_attention(q_, k_, v_, w_, seg_ids=seg2, dot_prec=jax.lax.Precision.HIGHEST, strictly_causal=True),
              ), argnums=(0, 1, 2, 3), has_aux=True)(q2, k2, v2, w2)
          (_, out_pal), grads_pal = jax.value_and_grad(
              lambda q_, k_, v_, w_: (
                  jnp.sum(dcp.pre_dc_flash_attention(q_, k_, v_, w_, decoder_segment_ids=seg2, config=tile_cfg, dot_prec=jax.lax.Precision.HIGHEST, strictly_causal=True, interpret=True) * do2),
                  dcp.pre_dc_flash_attention(q_, k_, v_, w_, decoder_segment_ids=seg2, config=tile_cfg, dot_prec=jax.lax.Precision.HIGHEST, strictly_causal=True, interpret=True),
              ), argnums=(0, 1, 2, 3), has_aux=True)(q2, k2, v2, w2)
          np.testing.assert_array_equal(out_pal[:, 0], 0.0)
          np.testing.assert_array_equal(out_pal[:, 400], 0.0)
        else:
          (_, out_ref), grads_ref = jax.value_and_grad(loss_ref, argnums=(0, 1, 2, 3), has_aux=True)(q, k, v, w_pre)
          (_, out_pal), grads_pal = jax.value_and_grad(loss_pal, argnums=(0, 1, 2, 3), has_aux=True)(q, k, v, w_pre)
          # Segment-initial tokens (t=0, 100, 256) must be exact zeros under strict causality
          for t0 in (0, 100, 256):
            np.testing.assert_array_equal(out_pal[:, t0], 0.0)

        np.testing.assert_allclose(out_pal, out_ref, rtol=1e-5, atol=1e-5)
        for name, g_pal, g_ref in zip(("dq", "dk", "dv", "dw_pre"), grads_pal, grads_ref):
          self.assertTrue(bool(jnp.all(jnp.isfinite(g_pal))), name)
          np.testing.assert_allclose(g_pal, g_ref, rtol=1e-4, atol=1e-5, err_msg=f"G={num_groups} {name}")

  def test_ctx_head_mix_routing_modes_and_algebraic_equivalence(self):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      cfg = _init_cfg(tmp, [
          "exp_name=LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWO",
          "base_emb_dim=64", "base_num_query_heads=4", "base_num_kv_heads=4", "head_dim=16",
          "base_mlp_dim=128", "base_num_decoder_layers=2", "vocab_size=64",
          "loom_d_k=8", "loom_d_r=32", "loom_rope_dim=4", "loom_last_ffn_x_dim=128",
          "max_target_length=128", "per_device_batch_size=1", "dtype=float32", "weight_dtype=float32",
          "matmul_precision=highest", "loom_pallas=False", "loom_splash=False",
      ])
      _, mesh = _make_model_and_mesh(cfg)
      ctx = jax.random.normal(jax.random.PRNGKey(1), (2, 5, 4, 16), jnp.float32)
      local_o = jax.random.normal(jax.random.PRNGKey(2), (2, 5, 4, 16), jnp.float32)
      x = jax.random.normal(jax.random.PRNGKey(3), (2, 5, 64), jnp.float32)
      xr = jax.random.normal(jax.random.PRNGKey(4), (2, 5, 32), jnp.float32)

      lc = dataclasses.replace(lf.LoomConfig.from_config(cfg), loom_ctx_head_mix="wo_only")
      mod = lf.ContextHeadMix(config=cfg, loom_cfg=lc, up_lead_axis=None)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        variables = mod.init(jax.random.PRNGKey(11), ctx, x, xr)
      params = max_utils.unbox_logicallypartioned(variables["params"])
      params["W_rg"]["kernel"] = jax.random.normal(jax.random.PRNGKey(12), params["W_rg"]["kernel"].shape) * 0.25
      params["W_rg_bar"]["kernel"] = jax.random.normal(jax.random.PRNGKey(13), params["W_rg_bar"]["kernel"].shape) * 0.25
      actual = mod.apply({"params": params}, ctx, x, xr)

      u_raw = jnp.einsum("btm,mji->btji", xr, params["W_u2"]["kernel"]) + params["W_u2"]["bias"]
      g = jax.nn.sigmoid(jnp.einsum("btd,dj->btj", x, params["W_rg"]["kernel"]) + params["b_rg"])[..., None]
      g_bar = ((1.1 / lc.loom_static_read_gate_init) * jax.nn.sigmoid(
          jnp.einsum("btd,dj->btj", x, params["W_rg_bar"]["kernel"]) + params["b_rg_bar"]))[..., None]
      u_full = jnp.eye(4, dtype=jnp.float32)[None, None] * g_bar + lc.loom_read_key_scale * g * lf.rms_norm_unit(u_raw, lc.loom_read_key_eps)
      expected = jnp.einsum("btji,btid->btjd", u_full, ctx)
      np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

      class _DummyMHA:
        def __init__(self, mode):
          self.loom_cfg = dataclasses.replace(lc, loom_ctx_head_mix=mode)
          self.ctx_head_mix = lambda c, x_, xr_, gate_logits=None, xu_raw=None: mod.apply({"params": params}, c, x_, xr_, gate_logits=gate_logits, xu_raw=xu_raw)

      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        o_wo_1, o_wr_1 = lf.resolve_attention_outputs(_DummyMHA("wo_only"), x, xr, ctx, local_o)
        o_wo_2, o_wr_2 = lf.resolve_attention_outputs(_DummyMHA("both"), x, xr, ctx, local_o)
      np.testing.assert_allclose(o_wo_1, local_o + expected, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(o_wr_1, local_o + ctx, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(o_wo_2, local_o + expected, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(o_wr_2, local_o + expected, rtol=1e-5, atol=1e-6)
      self.assertFalse(np.allclose(o_wr_1, o_wr_2))

      # Step-0 exact reduction + non-zero step-0 gradients + t=0 zero-context safety for KeyShared & KeyPerHead
      ctx_with_zero_t0 = ctx.at[:, 0].set(0.0)
      base_mod = lf.ContextHeadMix(config=cfg, loom_cfg=lc, up_lead_axis=None)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        v_base = base_mod.init(jax.random.PRNGKey(77), ctx_with_zero_t0, x, xr)
      p_base = max_utils.unbox_logicallypartioned(v_base["params"])
      y_base = base_mod.apply({"params": p_base}, ctx_with_zero_t0, x, xr)

      for key_mode in ("shared", "per_head"):
        lc_k = dataclasses.replace(lc, loom_ctx_key_mode=key_mode)
        mod_k = lf.ContextHeadMix(config=cfg, loom_cfg=lc_k, up_lead_axis=None)
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          v_k = mod_k.init(jax.random.PRNGKey(77), ctx_with_zero_t0, x, xr)
        p_k = max_utils.unbox_logicallypartioned(v_k["params"])
        # Copy identical W_u2 so step-0 forward reduction is bit-exact
        p_k["W_u2"] = p_base["W_u2"]
        y_k = mod_k.apply({"params": p_k}, ctx_with_zero_t0, x, xr)
        np.testing.assert_allclose(y_k, y_base, rtol=1e-6, atol=1e-6)

        weights_loss = jax.random.normal(jax.random.PRNGKey(88), y_k.shape, jnp.float32)
        grads_k = jax.grad(lambda p: jnp.sum(mod_k.apply({"params": p}, ctx_with_zero_t0, x, xr) * weights_loss))(p_k)
        for leaf_name in ("W_ok", "W_cg", "W_cg_bar"):
          self.assertTrue(bool(jnp.all(jnp.isfinite(grads_k[leaf_name]))))
          self.assertGreater(float(jnp.linalg.norm(grads_k[leaf_name])), 0.0, f"{key_mode} {leaf_name}")

      # Rank-2 DC-dw-style n -> r -> n equivalence to materialized rank-2 n x n matrix
      lc_r2 = dataclasses.replace(lc, loom_ctx_mix_rank=2)
      mod_r2 = lf.ContextHeadMix(config=cfg, loom_cfg=lc_r2, up_lead_axis=None)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        v_r2 = mod_r2.init(jax.random.PRNGKey(99), ctx, x, xr)
      p_r2 = max_utils.unbox_logicallypartioned(v_r2["params"])
      p_r2["W_rg_bar"]["kernel"] = jax.random.normal(jax.random.PRNGKey(101), p_r2["W_rg_bar"]["kernel"].shape) * 0.2
      actual_r2 = mod_r2.apply({"params": p_r2}, ctx, x, xr)
      raw_dw = jnp.einsum("btm,mcri->btcri", xr, p_r2["W_dw"]["kernel"]) + p_r2["W_dw"]["bias"]
      w1 = lf.rms_norm_unit(raw_dw[:, :, 0], lc_r2.loom_read_key_eps)
      w2 = raw_dw[:, :, 1]
      g_bar_r2 = ((1.1 / lc_r2.loom_static_read_gate_init) * jax.nn.sigmoid(
          jnp.einsum("btd,dj->btj", x, p_r2["W_rg_bar"]["kernel"]) + p_r2["b_rg_bar"]))[..., None]
      u_r2 = jnp.eye(4, dtype=jnp.float32)[None, None] * g_bar_r2 + jnp.einsum("btrj,btri->btji", w2, w1)
      expected_r2 = jnp.einsum("btji,btid->btjd", u_r2, ctx)
      np.testing.assert_allclose(actual_r2, expected_r2, rtol=1e-5, atol=1e-6)

      # Dedicated bottleneck d_u > 0 decouples completely from xr (d(out)/d(xr) == 0)
      lc_du = dataclasses.replace(lc, loom_ctx_mix_d_r=16)
      mod_du = lf.ContextHeadMix(config=cfg, loom_cfg=lc_du, up_lead_axis=None)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        v_du = mod_du.init(jax.random.PRNGKey(107), ctx, x, xr)
      p_du = max_utils.unbox_logicallypartioned(v_du["params"])
      self.assertEqual(p_du["W_u1"]["kernel"].shape, (64, 16))
      self.assertEqual(p_du["W_u2"]["kernel"].shape, (16, 4, 4))
      grad_xr = jax.grad(lambda z: jnp.sum(mod_du.apply({"params": p_du}, ctx, x, z)))(xr)
      np.testing.assert_array_equal(grad_xr, 0.0)

      # PostAttnWrite isolated-layer invariant: identical parameter tree & x_out, changed M_out
      pos = jnp.arange(5)[None]
      seg_l = jnp.ones((2, 5), jnp.int32)
      m_in = jax.random.normal(jax.random.PRNGKey(111), (2, 5, 8, 16), jnp.float32) * 0.1
      lyr_pre = lf.LoomDecoderLayer(config=cfg, mesh=mesh, loom_cfg=lc, write_M=True, is_last_layer=False)
      lyr_post = lf.LoomDecoderLayer(
          config=cfg, mesh=mesh, loom_cfg=dataclasses.replace(lc, loom_post_attn_write=True),
          write_M=True, is_last_layer=False,
      )
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        v_lyr_pre = lyr_pre.init(jax.random.PRNGKey(112), (x, m_in), seg_l, pos, deterministic=True)
        v_lyr_post = lyr_post.init(jax.random.PRNGKey(112), (x, m_in), seg_l, pos, deterministic=True)
      p_pre = max_utils.unbox_logicallypartioned(v_lyr_pre["params"])
      p_post = max_utils.unbox_logicallypartioned(v_lyr_post["params"])
      self.assertEqual(jax.tree.map(lambda a: a.shape, p_pre), jax.tree.map(lambda a: a.shape, p_post))
      p_pre["ln_2"]["scale"] = jnp.full_like(p_pre["ln_2"]["scale"], 1.7)
      (x_pre_out, m_pre_out), _ = lyr_pre.apply({"params": p_pre}, (x, m_in), seg_l, pos, deterministic=True)
      (x_post_out, m_post_out), _ = lyr_post.apply({"params": p_pre}, (x, m_in), seg_l, pos, deterministic=True)
      np.testing.assert_allclose(x_post_out, x_pre_out, rtol=1e-6, atol=1e-6)
      self.assertFalse(np.allclose(m_post_out, m_pre_out))

  def test_explicit_kronecker_product_equivalence_and_step0_variance(self):
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      cfg = _init_cfg(tmp, [
          "exp_name=LoomFormerMediumRoPEOverwriteSerialFFNMLinearKroneckerWO4",
          "base_emb_dim=64", "base_num_query_heads=4", "base_num_kv_heads=4", "head_dim=16",
          "base_mlp_dim=128", "base_num_decoder_layers=2", "vocab_size=64",
          "loom_d_k=8", "loom_d_r=32", "loom_rope_dim=4", "loom_last_ffn_x_dim=128",
          "max_target_length=128", "per_device_batch_size=1", "dtype=float32", "weight_dtype=float32",
          "matmul_precision=highest", "loom_pallas=False", "loom_splash=False",
      ])
      _, mesh = _make_model_and_mesh(cfg)
      o = jax.random.normal(jax.random.PRNGKey(1), (2, 5, 4, 16), jnp.float32)
      x = jax.random.normal(jax.random.PRNGKey(2), (2, 5, 64), jnp.float32)
      xr = jax.random.normal(jax.random.PRNGKey(3), (2, 5, 32), jnp.float32)

      for wo_type in ("kronecker_static", "kronecker_dynamic"):
        lc = dataclasses.replace(lf.LoomConfig.from_config(cfg), loom_wo_type=wo_type, loom_wo_modes=4)
        mod = lf.KroneckerOutProj(config=cfg, loom_cfg=lc, up_lead_axis=None)
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          variables = mod.init(jax.random.PRNGKey(11), o, x, xr)
        params = max_utils.unbox_logicallypartioned(variables["params"])
        if wo_type == "kronecker_dynamic":
          params["W_rg"]["kernel"] = jax.random.normal(jax.random.PRNGKey(12), params["W_rg"]["kernel"].shape) * 0.2
          params["W_rg_bar"]["kernel"] = jax.random.normal(jax.random.PRNGKey(13), params["W_rg_bar"]["kernel"].shape) * 0.2
        actual = mod.apply({"params": params}, o, x, xr)

        # Materialize dense [B, T, n*d, n*d] Kronecker sum W^O(b,t) = sum_k U_k(b,t)^T \otimes V_k
        u_bar = params["U_bar"]  # [j, k, i]
        v = params["V"]          # [k, a, c]
        if wo_type == "kronecker_static":
          w_dense = jnp.einsum("jki,kac->iajc", u_bar, v).reshape(64, 64)
          expected = o.reshape(2, 5, 64) @ w_dense
        else:
          u_raw = jnp.einsum("btm,mjki->btjki", xr, params["W_u2"]["kernel"]) + params["W_u2"]["bias"]
          g = jax.nn.sigmoid(jnp.einsum("btd,djk->btjk", x, params["W_rg"]["kernel"]) + params["b_rg"])[..., None]
          g_bar = ((1.1 / lc.loom_static_read_gate_init) * jax.nn.sigmoid(
              jnp.einsum("btd,djk->btjk", x, params["W_rg_bar"]["kernel"]) + params["b_rg_bar"]))[..., None]
          u = lc.loom_read_key_scale * g * lf.rms_norm_unit(u_raw, lc.loom_read_key_eps) + u_bar * g_bar
          w_dense = jnp.einsum("btjki,kac->btiajc", u, v).reshape(2, 5, 64, 64)
          expected = jnp.einsum("btp,btpq->btq", o.reshape(2, 5, 64), w_dense)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

      # Step-0 variance parity against dense W_o ~ N(0, sigma_0^2) across many draws
      o_big = jax.random.normal(jax.random.PRNGKey(20), (4, 32, 4, 16), jnp.float32)
      x_big = jax.random.normal(jax.random.PRNGKey(21), (4, 32, 64), jnp.float32)
      xr_big = jax.nn.gelu(jax.random.normal(jax.random.PRNGKey(22), (4, 32, 32), jnp.float32) * 0.05)
      dense_vars, stat_vars, dyn_vars = [], [], []
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        for seed in range(32):
          k = jax.random.PRNGKey(100 + seed)
          w_ref = jax.random.normal(k, (64, 64), jnp.float32) * cfg.loom_init_std
          dense_vars.append(float(jnp.mean(jnp.square(o_big.reshape(4, 32, 64) @ w_ref))))
          for wo_type, bucket in (("kronecker_static", stat_vars), ("kronecker_dynamic", dyn_vars)):
            lc = dataclasses.replace(lf.LoomConfig.from_config(cfg), loom_wo_type=wo_type, loom_wo_modes=4)
            m = lf.KroneckerOutProj(config=cfg, loom_cfg=lc, up_lead_axis=None)
            v_init = m.init(k, o_big, x_big, xr_big)
            bucket.append(float(jnp.mean(jnp.square(m.apply(v_init, o_big, x_big, xr_big)))))
      self.assertAlmostEqual(np.mean(stat_vars) / np.mean(dense_vars), 1.0, delta=0.15)
      self.assertAlmostEqual(np.mean(dyn_vars) / np.mean(dense_vars), 1.0, delta=0.15)

  def test_formal_medium_parameter_budgets_and_wd_mults(self):
    expected = {
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinear": (432132628, "dense", "none", "none", 0, 0, 3238, 3904),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearKroneckerWO4Static": (432131260, "kronecker_static", "none", "none", 0, 0, 3631, 4305),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearKroneckerWO4": (432132988, "kronecker_dynamic", "none", "none", 0, 0, 3516, 4176),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWO": (432133060, "dense", "wo_only", "none", 0, 0, 3209, 3876),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixBoth": (432133060, "dense", "both", "none", 0, 0, 3209, 3876),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOKeyShared": (432133060, "dense", "wo_only", "shared", 0, 0, 3208, 3875),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOKeyPerHead": (432133060, "dense", "wo_only", "per_head", 0, 0, 3203, 3870),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWORank2": (432133780, "dense", "wo_only", "none", 2, 0, 3228, 3896),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWODedR64": (432133924, "dense", "wo_only", "none", 0, 64, 3201, 3874),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWODedR128": (432133636, "dense", "wo_only", "none", 0, 128, 3175, 3850),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOPreDCG4": (432134212, "dense", "wo_only", "none", 0, 0, 3199, 3868),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOPreDCG2": (432131476, "dense", "wo_only", "none", 0, 0, 3195, 3853),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOPostAttnWrite": (432133060, "dense", "wo_only", "none", 0, 0, 3209, 3876),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWODeltaWriteXW": (432132468, "dense", "wo_only", "none", 0, 0, 3207, 3871),
        "LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWODeltaWriteX": (432131204, "dense", "wo_only", "none", 0, 0, 3199, 3864),
    }
    zero_wd_suffixes = {
        "scale", "bias", "w1_bias", "w2_bias",
        "b_rg", "b_rg_bar", "b_wg", "b_eg", "b_sg",
        "c_qk", "c_vo", "q_norm_scale", "k_norm_scale",
    }
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "loom_merge_test").mkdir()
      for exp, (target_params, wo_type, mix_mode, key_mode, mix_rank, mix_dr, mlp_body, mlp_last) in expected.items():
        with self.subTest(exp=exp):
          cfg = _init_cfg(tmp, [f"exp_name={exp}", "per_device_batch_size=1", "max_target_length=128"])
          self.assertEqual(cfg.loom_wo_type, wo_type)
          self.assertEqual(cfg.loom_ctx_head_mix, mix_mode)
          self.assertEqual(cfg.loom_ctx_key_mode, key_mode)
          self.assertEqual(cfg.loom_ctx_mix_rank, mix_rank)
          self.assertEqual(cfg.loom_ctx_mix_d_r, mix_dr)
          self.assertEqual(cfg.loom_wo_modes, 4)
          self.assertEqual(cfg.mlp_dim, mlp_body)
          self.assertEqual(cfg.loom_last_ffn_x_dim, mlp_last)
          self.assertTrue(cfg.loom_serial_ffn_m and cfg.rope_overwrite and cfg.loom_pallas and cfg.loom_splash)
          self.assertEqual(cfg.loom_ffn_m_type, "linear")
          self.assertEqual(cfg.loom_post_attn_write, exp.endswith("PostAttnWrite"))
          expected_erase = "xw" if exp.endswith("DeltaWriteXW") else ("x" if exp.endswith("DeltaWriteX") else "none")
          self.assertEqual(cfg.loom_write_erase, expected_erase)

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
            leaf = path[-1].key
            if leaf in zero_wd_suffixes:
              self.assertEqual(wd_val, 0.0, f"{exp} {path}")
            else:
              self.assertAlmostEqual(wd_val, cfg.adam_weight_decay, places=6, msg=f"{exp} {path}")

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
          ("LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWODeltaWriteXW", []),
          ("LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWODeltaWriteX", []),
          ("LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWODeltaWriteX", ["loom_post_attn_write=True"]),
          ("LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOPostAttnWrite", []),
          ("LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWOPreDCG4", ["loom_dc_num_groups=2"]),
          ("LoomFormerMediumRoPEOverwriteSerialFFNMLinearCtxHeadMixWODedR64", []),
      ):
        with self.subTest(exp=exp, extra=extra):
          common = [
              f"exp_name={exp}", "base_emb_dim=128",
              "base_num_query_heads=4", "base_num_kv_heads=4", "head_dim=32",
              "base_mlp_dim=160", "base_num_decoder_layers=2", "vocab_size=64",
              "loom_d_k=8", "loom_d_r=64", "loom_rope_dim=8",
              "loom_last_ffn_x_dim=192", "max_target_length=128", "per_device_batch_size=1",
              "dtype=float32", "weight_dtype=float32", "remat_policy=none", "loom_splash=False",
              "matmul_precision=highest", "logits_fp32_output_bf16_backward=False",
          ] + extra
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
            # Perturb zero-initialized W_rg / W_rg_bar so fused x-projections are non-trivially tested
            flat, treedef = jax.tree_util.tree_flatten_with_path(variables["params"])
            perturbed = []
            for idx, (path, val) in enumerate(flat):
              raw_v = max_utils.unbox_logicallypartioned(val)
              key_str = jax.tree_util.keystr(path)
              if ("W_rg" in key_str and "kernel" in key_str) or any(k in key_str for k in ("W_ok", "W_cg")):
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
