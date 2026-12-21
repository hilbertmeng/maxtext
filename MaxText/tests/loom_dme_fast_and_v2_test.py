"""Tests for 3-in-1 single-kernel RAM+ROM DME speedup, broadcast scan, Wave-1 ablations, and DME v2."""
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

from flax.linen import partitioning as part
from flax.traverse_util import flatten_dict, unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "MaxText")
sys.path.insert(0, "MaxText/tests")
from layers import loom_pallas as lp
from layers import loomformer as lf
import max_utils
import maxtext_utils
import train
from loomformer_merge_test import _init_cfg, _make_model_and_mesh
import loom_dme_test as reference


class DMEFastAndV2Test(unittest.TestCase):
  cfg = reference.DMETest.cfg
  batch = staticmethod(reference.DMETest.batch)

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    (pathlib.Path(self.tmp.name) / "loom_merge_test").mkdir()

  def tearDown(self):
    self.tmp.cleanup()

  def test_single_kernel_ram_rom_and_broadcast_full_grad_parity(self):
    """Verify single-kernel RAM+ROM Pallas + broadcast scan calls read ONCE/layer and matches pure JAX grads."""
    orig_read, orig_write = lp.read, lp.write
    for dtype, overwrite, fuse_tables in [
        ("float32", False, False),
        ("float32", True, False),
        ("float32", False, True),
        ("bfloat16", False, False),
    ]:
      with self.subTest(dtype=dtype, rope_overwrite=overwrite, fuse_tables=fuse_tables):
        n_layers = 4
        base_args = [
            f"base_num_decoder_layers={n_layers}",
            "loom_dme_slots=8",
            "loom_dme_groups=2",
            f"loom_dme_fuse_tables={fuse_tables}",
            f"dtype={dtype}",
            f"rope_overwrite={overwrite}",
            "remat_policy=full",
        ]
        ref_cfg = self.cfg(*base_args)
        fast_cfg = self.cfg(
            *base_args,
            "loom_pallas=True",
            "loom_dme_fuse_projections=True",
            "loom_dme_fused_ram_rom=True",
            "loom_dme_broadcast_rom=True",
        )
        ref_mdl, mesh = _make_model_and_mesh(ref_cfg)
        fast_mdl, _ = _make_model_and_mesh(fast_cfg)
        tok, pos, seg = self.batch()

        read_calls = []

        def tracked_read(*args, **kwargs):
          read_calls.append(kwargs.get("rom") is not None)
          kwargs["interpret"] = True
          return orig_read(*args, **kwargs)

        def tracked_write(*args, **kwargs):
          kwargs["interpret"] = True
          return orig_write(*args, **kwargs)

        with mesh, part.axis_rules(ref_cfg.logical_axis_rules):
          v_ref = ref_mdl.init(jax.random.PRNGKey(0), tok, pos, tok, jnp.ones_like(tok), seg, enable_dropout=False)
          v_fast = fast_mdl.init(jax.random.PRNGKey(0), tok, pos, tok, jnp.ones_like(tok), seg, enable_dropout=False)
          p_ref = max_utils.unbox_logicallypartioned(v_ref["params"])
          p_fast = max_utils.unbox_logicallypartioned(v_fast["params"])
          self.assertEqual(jax.tree.structure(p_ref), jax.tree.structure(p_fast))
          for a, b in zip(jax.tree.leaves(p_ref), jax.tree.leaves(p_fast)):
            np.testing.assert_array_equal(a, b)

          # Perturb static & dynamic ports and c_qk / c_vo so every derivative branch is exercised.
          flat = flatten_dict(p_ref)
          for idx, (path, val) in enumerate(list(flat.items())):
            key = jax.random.fold_in(jax.random.PRNGKey(99), idx)
            joined = "/".join(path)
            if path[-1] == "q_bar":
              flat[path] = jax.random.normal(key, val.shape, val.dtype) * 0.04
            elif path[-1] == "kernel" and path[-2] in ("W_rg", "W_rg_bar"):
              flat[path] = jax.random.normal(key, val.shape, val.dtype) * 0.005
            elif path[-1] in ("c_qk", "c_vo"):
              flat[path] = val + jax.random.normal(key, val.shape, val.dtype) * 0.15
            elif "/dme_read_" in joined and path[-1] in ("b_rg", "b_rg_bar"):
              flat[path] = val + jax.random.normal(key, val.shape, val.dtype) * 0.2
          params = unflatten_dict(flat)

          def loss_fn(mdl, p):
            return jnp.mean(mdl.apply({"params": p}, tok, pos, tok, jnp.ones_like(tok), seg, enable_dropout=False)[0])

          l_ref, g_ref = jax.jit(jax.value_and_grad(lambda p: loss_fn(ref_mdl, p)))(params)
          with (
              mock.patch.object(lf, "is_tpu_target", return_value=True),
              mock.patch.object(lp, "read", side_effect=tracked_read),
              mock.patch.object(lp, "write", side_effect=tracked_write),
          ):
            l_fast, g_fast = jax.jit(jax.value_and_grad(lambda p: loss_fn(fast_mdl, p)))(params)

          # Traced once per scanned segment + last_layer (with remat re-tracing the 2 scanned bodies -> 5 sites vs 10 dual-kernel):
          self.assertTrue(read_calls and all(read_calls), f"Expected single fused RAM+ROM read calls, got {read_calls}")
          self.assertEqual(len(read_calls), 5, f"Expected 5 traced single-kernel sites, got {len(read_calls)}")

          ref_leaves, fast_leaves = jax.tree.leaves(g_ref), jax.tree.leaves(g_fast)
          self.assertTrue(all(np.isfinite(v).all() for v in fast_leaves))
          norm = sum(float(jnp.sum(v.astype(jnp.float32) ** 2)) for v in ref_leaves) ** 0.5
          err = sum(float(jnp.sum((a.astype(jnp.float32) - b.astype(jnp.float32)) ** 2)) for a, b in zip(ref_leaves, fast_leaves)) ** 0.5
          if dtype == "float32":
            np.testing.assert_allclose(l_fast, l_ref, rtol=1e-5, atol=2e-6)
            for (path, a), b in zip(jax.tree.leaves_with_path(g_ref), fast_leaves):
              np.testing.assert_allclose(b, a, rtol=8e-4, atol=4e-6, err_msg=jax.tree_util.keystr(path))
          else:
            np.testing.assert_allclose(l_fast, l_ref, rtol=1.5e-3, atol=2e-4)
            self.assertLess(err / norm, 0.02)

  def test_dme_v2_canonical_normalization_segment_isolation_and_pallas_grads(self):
    """Verify DME v2 canonical N-gram hashing, strict doc-boundary isolation, and single-kernel Pallas parity."""
    self._check_v2_causality_and_gradients(write_gate=True)

  def test_dme_v2_without_write_gate_causality_and_pallas_grads(self):
    """Exercise the combined n-gram/no-entry-gate path through scan and both Pallas kernels."""
    self._check_v2_causality_and_gradients(write_gate=False)

  def _check_v2_causality_and_gradients(self, write_gate):
    orig_read, orig_write = lp.read, lp.write
    # Toy 64-token canonical table collapsing token 10 == token 20 and token 11 == token 21
    canon = np.arange(64, dtype=np.uint16)
    canon[20] = 10
    canon[21] = 11
    canon_path = pathlib.Path(self.tmp.name) / "toy_canon.npy"
    np.save(canon_path, canon)

    args = [
        "base_num_decoder_layers=4",
        "loom_dme_slots=8",
        "loom_dme_ngram_slots=4",
        "loom_dme_ngram_vocab_mult=2",
        f"loom_dme_canonical_vocab_path={canon_path}",
        "loom_dme_groups=2",
        f"loom_dme_write_gate={write_gate}",
        "dtype=float32",
    ]
    ref_cfg = self.cfg(*args)
    fast_cfg = self.cfg(
        *args,
        "loom_pallas=True",
        "loom_dme_fuse_projections=True",
        "loom_dme_fused_ram_rom=True",
        "loom_dme_broadcast_rom=True",
    )
    lc = lf.LoomConfig.from_config(ref_cfg)
    ref_mdl, mesh = _make_model_and_mesh(ref_cfg)
    fast_mdl, _ = _make_model_and_mesh(fast_cfg)

    with mesh, part.axis_rules(ref_cfg.logical_axis_rules):
      # 1. Verify canonical invariance on the N-gram slots ([4:8]): (10, 11) vs (20, 21)
      bank = lf.DeepMatrixEmbedding(ref_cfg, lc, segment_idx=0, contextual=False, name="DMEEmbed_0")
      ids_a = jnp.array([[5, 10, 11, 7]], jnp.int32)
      ids_b = jnp.array([[5, 20, 21, 7]], jnp.int32)
      x_dummy = jnp.zeros((1, 4, 128), jnp.float32)
      bv = bank.init(jax.random.PRNGKey(3), ids_a, x_dummy)
      # Zero unigram half so m_norm isolates N-gram slots, then check exact equality on all 4 positions!
      bp = unflatten_dict(flatten_dict(bv["params"]))
      bp["embedding"] = bp["embedding"].replace(value=jnp.zeros_like(bp["embedding"].value))
      out_a = bank.apply({"params": bp}, ids_a, x_dummy)
      out_b = bank.apply({"params": bp}, ids_b, x_dummy)
      np.testing.assert_allclose(out_a, out_b, rtol=0, atol=0)

      # 2. Verify ZERO cross-document leakage across segment_ids=[1..1, 2..2] and causal prefix invariance
      tok, pos, seg = self.batch()
      v_ref = ref_mdl.init(jax.random.PRNGKey(0), tok, pos, tok, jnp.ones_like(tok), seg, enable_dropout=False)
      base_logits = ref_mdl.apply(v_ref, tok, pos, None, None, enable_dropout=False, decoder_segment_ids=seg)
      # Mutating doc 2 (64..127) must not change doc 1 (0..63)
      alt_doc2 = ref_mdl.apply(v_ref, tok.at[:, 64:].set(9), pos, None, None, enable_dropout=False, decoder_segment_ids=seg)
      np.testing.assert_array_equal(base_logits[:, :64], alt_doc2[:, :64])
      # Mutating doc 1 (0..63) must not leak into doc 2 (64..127)!
      alt_doc1 = ref_mdl.apply(v_ref, tok.at[:, :64].set(9), pos, None, None, enable_dropout=False, decoder_segment_ids=seg)
      np.testing.assert_array_equal(base_logits[:, 64:], alt_doc1[:, 64:])

      # 3. Full-model pure-JAX vs Single-Kernel Pallas interpret=True parity & non-zero N-gram table grads
      p_ref = max_utils.unbox_logicallypartioned(v_ref["params"])
      if not write_gate:
        flat_params = flatten_dict(p_ref)
        self.assertFalse(any(p[-1] == "b_w" or "W_c" in p for p in flat_params))
      def loss_fn(mdl, p):
        return jnp.mean(mdl.apply({"params": p}, tok, pos, tok, jnp.ones_like(tok), seg, enable_dropout=False)[0])
      l_ref, g_ref = jax.jit(jax.value_and_grad(lambda p: loss_fn(ref_mdl, p)))(p_ref)
      with (
          mock.patch.object(lf, "is_tpu_target", return_value=True),
          mock.patch.object(lp, "read", side_effect=lambda *a, **kw: orig_read(*a, **kw, interpret=True)),
          mock.patch.object(lp, "write", side_effect=lambda *a, **kw: orig_write(*a, **kw, interpret=True)),
      ):
        l_fast, g_fast = jax.jit(jax.value_and_grad(lambda p: loss_fn(fast_mdl, p)))(p_ref)
      np.testing.assert_allclose(l_fast, l_ref, rtol=1e-5, atol=2e-6)
      flat_g = flatten_dict(g_fast)
      for tbl_name in ("embedding", "bigram_embedding", "trigram_embedding"):
        norms = [float(jnp.linalg.norm(v)) for p, v in flat_g.items() if p[-1] == tbl_name and "DMEEmbed_" in "/".join(p)]
        self.assertEqual(len(norms), 2, tbl_name)
        self.assertTrue(all(n > 0 for n in norms), (tbl_name, norms))
      for (path, a), b in zip(jax.tree.leaves_with_path(g_ref), jax.tree.leaves(g_fast)):
        np.testing.assert_allclose(b, a, rtol=8e-4, atol=4e-6, err_msg=jax.tree_util.keystr(path))

  def test_wave1_ablation_budgets_and_wd_contracts(self):
    """Verify exact active/sparse parameter counts and weight-decay masks across all Wave-1 DME classes."""
    from experiments.bam_llama2_medium.loom_dme_budget import budget

    cases = [
        ("LoomFormerMediumDME16G6Fast", budget(groups=6, ordinary_width=2387, last_width=3781, write_gate=True), 5),
        ("LoomFormerMediumDME16G3Fast", budget(groups=3, ordinary_width=2391, last_width=3788, write_gate=True), 2),
        ("LoomFormerMediumDME16G1Fast", budget(groups=1, ordinary_width=2394, last_width=3787, write_gate=True), 0),
        ("LoomFormerMediumDME16G3NoWriteGateFast", budget(groups=3, ordinary_width=2394, last_width=3787, write_gate=False), 0),
        ("LoomFormerMediumDME16G6NoWriteGateFast", budget(groups=6, ordinary_width=2394, last_width=3787, write_gate=False), 0),
        ("LoomFormerMediumDMEv2U8N8G3Fast", budget(groups=3, ordinary_width=2391, last_width=3788, write_gate=True, ngram_slots=8, ngram_mult=2), 2),
        ("LoomFormerMediumDMEv2U8N8G6Fast", budget(groups=6, ordinary_width=2387, last_width=3781, write_gate=True, ngram_slots=8, ngram_mult=2), 5),
        ("LoomFormerMediumDMEv2U8N8G3NoWriteGateFast", budget(groups=3, ordinary_width=2394, last_width=3787, write_gate=False, ngram_slots=8, ngram_mult=2), 0),
        ("LoomFormerMediumDMEv2U8N8G6NoWriteGateFast", budget(groups=6, ordinary_width=2394, last_width=3787, write_gate=False, ngram_slots=8, ngram_mult=2), 0),
    ]
    tok = jnp.ones((1, 128), jnp.int32)
    for exp_name, b_expected, expected_bw in cases:
      with self.subTest(exp_name=exp_name):
        cfg = _init_cfg(
            self.tmp.name,
            [f"exp_name={exp_name}", "per_device_batch_size=1", "max_target_length=128",
             "loom_pallas=False", "loom_splash=False"],
        )
        model, mesh = _make_model_and_mesh(cfg)
        with mesh, part.axis_rules(cfg.logical_axis_rules):
          shape = jax.eval_shape(
              lambda k: model.init({"params": k}, tok, jnp.arange(128)[None], tok, tok, tok, enable_dropout=False),
              jax.random.PRNGKey(0),
          )
        params = max_utils.unbox_logicallypartioned(shape["params"])
        flat = flatten_dict(params)
        is_tbl = lambda p: "/DMEEmbed_" in p and p.split("/")[-1] in ("embedding", "bigram_embedding", "trigram_embedding")
        sparse = sum(int(np.prod(v.shape)) for p, v in flat.items() if is_tbl("/".join(p)))
        total = sum(int(np.prod(v.shape)) for v in flat.values())
        self.assertEqual(sparse, b_expected["sparse_added"])
        self.assertEqual(total, b_expected["new_total"])
        self.assertEqual(total - sparse, 432_112_228 + b_expected["active_parameter_residual"])
        wd = flatten_dict(train.get_wd_tree(cfg, params))
        bw_entries = [v for p, v in wd.items() if p[-1] == "b_w"]
        self.assertEqual(len(bw_entries), expected_bw)
        self.assertTrue(all(v == 0.0 for v in bw_entries))
        tbl_wd = [v for p, v in wd.items() if is_tbl("/".join(p))]
        self.assertTrue(tbl_wd and all(v == cfg.adam_weight_decay for v in tbl_wd))

  def test_tier1_vs_tier0_v2_nowritegate_parity(self):
    """Verify Tier-1 (single-bdot Pallas + mck->bckt W_r2 + paired Unigram + hoisted NoWriteGate + custom_vjp m_norm) matches pure JAX & Tier-0."""
    orig_read, orig_write = lp.read, lp.write
    args = [
        "base_num_decoder_layers=6",
        "loom_dme_groups=6",
        "loom_dme_slots=8",
        "loom_dme_ngram_slots=4",
        "loom_dme_ngram_vocab_mult=2",
        "loom_dme_write_gate=False",
        "dtype=float32",
    ]
    ref_cfg = self.cfg(*args)
    t0_cfg = self.cfg(*args, "loom_pallas=True", "loom_dme_fuse_projections=True",
                      "loom_dme_fused_ram_rom=True", "loom_dme_broadcast_rom=True", "loom_dme_legacy_tier0=True")
    t1_cfg = self.cfg(*args, "loom_pallas=True", "loom_dme_fuse_projections=True",
                      "loom_dme_fused_ram_rom=True", "loom_dme_broadcast_rom=True", "loom_dme_legacy_tier0=False")
    ref_mdl, mesh = _make_model_and_mesh(ref_cfg)
    t0_mdl, _ = _make_model_and_mesh(t0_cfg)
    t1_mdl, _ = _make_model_and_mesh(t1_cfg)
    tok, pos, seg = self.batch()
    with mesh, part.axis_rules(ref_cfg.logical_axis_rules):
      v0 = ref_mdl.init(jax.random.PRNGKey(0), tok, pos, tok, jnp.ones_like(tok), seg, enable_dropout=False)
      p0 = max_utils.unbox_logicallypartioned(v0["params"])
      def loss_fn(mdl, p):
        return jnp.mean(mdl.apply({"params": p}, tok, pos, tok, jnp.ones_like(tok), seg, enable_dropout=False)[0])
      l_ref, g_ref = jax.jit(jax.value_and_grad(lambda p: loss_fn(ref_mdl, p)))(p0)
      with (
          mock.patch.object(lf, "is_tpu_target", return_value=True),
          mock.patch.object(lp, "read", side_effect=lambda *a, **kw: orig_read(*a, **kw, interpret=True)),
          mock.patch.object(lp, "write", side_effect=lambda *a, **kw: orig_write(*a, **kw, interpret=True)),
      ):
        l_t0, g_t0 = jax.jit(jax.value_and_grad(lambda p: loss_fn(t0_mdl, p)))(p0)
        l_t1, g_t1 = jax.jit(jax.value_and_grad(lambda p: loss_fn(t1_mdl, p)))(p0)
      np.testing.assert_allclose(l_t1, l_ref, rtol=1e-5, atol=2e-6)
      np.testing.assert_allclose(l_t1, l_t0, rtol=1e-6, atol=1e-6)
      for (path, a), b, c in zip(jax.tree.leaves_with_path(g_ref), jax.tree.leaves(g_t0), jax.tree.leaves(g_t1)):
        np.testing.assert_allclose(c, a, rtol=8e-4, atol=4e-6, err_msg=jax.tree_util.keystr(path))
        np.testing.assert_allclose(c, b, rtol=1e-5, atol=1e-6, err_msg=jax.tree_util.keystr(path))


if __name__ == "__main__":
  unittest.main()
