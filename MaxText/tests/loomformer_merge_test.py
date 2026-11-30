"""Verification suite for LoomFormer & LoomPythia merged back into MaxText.

Checks:
1. Exact paper parameter counts for `LoomFormerMedium`, `LoomFormerLarge`,
   `LoomFormerXL`, `LoomFormerXLSiTU`, and `LoomPythia2p8B` in `exp.py`.
2. `vo_clone_init` (`read_v/W_r2/kernel == read_o/W_r2/kernel` at init) and
   `wd_mults` weight-decay exclusion mask via `train.get_wd_tree`.
3. End-to-end `train.train_step` (`scan_layers=True`, `param_scan_axis=1`,
   `record_training_health_metrics=True`) for both `LoomFormer` (including SiTU)
   and `LoomPythia`.
4. (On TPU) Numerical parity of `loom_pallas=True, loom_splash=True` vs pure JAX
   (`loom_pallas=False, loom_splash=False`) in forward loss and parameter gradients.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest

from flax.linen import partitioning as nn_partitioning
import jax
from jax.sharding import Mesh
import jax.numpy as jnp
import numpy as np

MAXTEXT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE_YML = os.path.join(MAXTEXT_DIR, "configs", "base.yml")
if MAXTEXT_DIR not in sys.path:
  sys.path.insert(0, MAXTEXT_DIR)

from layers import models
from layers import quantizations
import max_utils
import maxtext_utils
import pyconfig
import train


PAPER_PARAM_COUNTS = {
    "LoomFormerMedium": 432_112_228,
    "LoomFormerMediumDC2G4R1": 434_205_412,
    "LoomFormerMediumFusedDC2G4R1": 432_408_292,
    "LoomFormerLarge": 777_849_500,
    "LoomFormerXL": 1_432_396_996,
    "LoomFormerXLSiTU": 1_432_396_996,
    "LoomPythia2p8B": 2_775_190_944,
}


def _init_cfg(tmp_dir: str, overrides: list[str], **extra_kwargs):
  argv = [
      "loomformer_merge_test.py",
      BASE_YML,
      f"base_output_directory={tmp_dir}/",
      "run_name=loom_merge_test",
      "enable_checkpointing=False",
      "tensorboard_dir=",
      "log_config=False",
      "dataset_type=synthetic",
      "max_prefill_predict_length=64",
  ] + [s.replace("exp_name=", "exp_class=") for s in overrides]
  kwargs = {"target_train_batch_size": None}
  kwargs.update(extra_kwargs)
  with contextlib.redirect_stdout(io.StringIO()):
    return pyconfig.initialize(argv, **kwargs)


def _make_model_and_mesh(cfg):
  devices_array = max_utils.create_device_mesh(cfg)
  mesh = Mesh(devices_array, cfg.mesh_axes)
  quant = quantizations.configure_quantization(cfg)
  model = models.Transformer(cfg, mesh=mesh, quant=quant)
  return model, mesh


class LoomFormerMergeTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self._tmp = tempfile.TemporaryDirectory()
    os.makedirs(os.path.join(self._tmp.name, "loom_merge_test"), exist_ok=True)

  def tearDown(self):
    self._tmp.cleanup()
    super().tearDown()

  def test_paper_parameter_counts_and_wd_mask(self):
    for exp_name, expected_total in PAPER_PARAM_COUNTS.items():
      with self.subTest(exp_name=exp_name):
        cfg = _init_cfg(self._tmp.name, [
            f"exp_name={exp_name}",
            "per_device_batch_size=1",
            "max_target_length=128",
            "loom_pallas=False",
            "loom_splash=False",
        ])
        model, mesh = _make_model_and_mesh(cfg)
        b, t = 1, 128
        tok = jnp.ones((b, t), dtype=jnp.int32)
        pos = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :], (b, t))
        seg = jnp.ones((b, t), dtype=jnp.int32)
        mask = jnp.ones((b, t), dtype=jnp.float32)

        def init_fn(rng):
          return model.init(
              {"params": rng, "dropout": rng, "aqt": rng},
              tok, pos, tok, mask, seg, enable_dropout=False,
          )

        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          shapes = jax.eval_shape(init_fn, jax.random.PRNGKey(0))
        params = max_utils.unbox_logicallypartioned(shapes["params"])
        total = sum(int(np.prod(leaf.shape)) for leaf in jax.tree_util.tree_leaves(params))
        self.assertEqual(total, expected_total, f"{exp_name}: got {total:,}, expected {expected_total:,}")

        # Verify weight-decay exclusion rules (`wd_mults`) on every leaf
        wd_tree = train.get_wd_tree(cfg, params)
        self.assertIsNotNone(wd_tree)
        flat_wd = jax.tree_util.tree_leaves_with_path(wd_tree)
        zero_wd_suffixes = (
            "scale", "bias", "w1_bias", "w2_bias",
            "b_rg", "b_rg_bar", "b_wg", "b_sg",
            "c_qk", "c_vo", "q_norm_scale", "k_norm_scale",
        )
        for path, wd_val in flat_wd:
          leaf_name = path[-1].key
          should_be_zero = leaf_name in zero_wd_suffixes
          if should_be_zero:
            self.assertEqual(wd_val, 0.0, f"{exp_name} path {path} expected wd=0.0, got {wd_val}")
          else:
            self.assertAlmostEqual(wd_val, cfg.adam_weight_decay, places=6,
                                   msg=f"{exp_name} path {path} expected wd={cfg.adam_weight_decay}, got {wd_val}")

  def test_vo_clone_init_and_train_step_llama_and_pythia(self):
    cases = [
        ("loom_llama_situ", [
            "exp_name=LoomFormerMedium",
            "base_emb_dim=128",
            "base_num_query_heads=4",
            "base_num_kv_heads=4",
            "head_dim=32",
            "base_mlp_dim=256",
            "base_num_decoder_layers=3",
            "vocab_size=256",
            "loom_d_k=16",
            "loom_d_r=64",
            "loom_rope_dim=8",
            "loom_ffn_m_dim=128",
            "loom_last_ffn_x_dim=320",
            "loom_situ_beta1=4.0",
            "loom_situ_beta2=7.0",
            "max_target_length=128",
            "per_device_batch_size=2",
            "loom_pallas=False",
            "loom_splash=False",
        ]),
        ("loom_pythia", [
            "exp_name=LoomPythia2p8B",
            "base_emb_dim=128",
            "base_num_query_heads=4",
            "base_num_kv_heads=4",
            "head_dim=32",
            "base_mlp_dim=256",
            "base_num_decoder_layers=3",
            "vocab_size=256",
            "loom_d_k=16",
            "loom_d_r=64",
            "loom_rope_dim=8",
            "loom_ffn_m_dim=128",
            "loom_last_ffn_x_dim=320",
            "max_target_length=128",
            "per_device_batch_size=2",
            "loom_pallas=False",
            "loom_splash=False",
        ]),
        ("loom_dc2_direct", [
            "exp_name=LoomFormerMediumDC2G4R1",
            "base_emb_dim=128",
            "base_num_query_heads=4",
            "base_num_kv_heads=4",
            "head_dim=32",
            "base_mlp_dim=256",
            "base_num_decoder_layers=3",
            "vocab_size=256",
            "loom_d_k=8",
            "loom_d_r=64",
            "loom_rope_dim=8",
            "loom_ffn_m_dim=128",
            "loom_last_ffn_x_dim=320",
            "loom_dc_num_groups=2",
            "loom_dc_rank=1",
            "max_target_length=128",
            "per_device_batch_size=2",
            "loom_pallas=False",
            "loom_attention=dc_ref",
        ]),
        ("loom_dc2_fused", [
            "exp_name=LoomFormerMediumFusedDC2G4R1",
            "base_emb_dim=128",
            "base_num_query_heads=4",
            "base_num_kv_heads=4",
            "head_dim=32",
            "base_mlp_dim=256",
            "base_num_decoder_layers=3",
            "vocab_size=256",
            "loom_d_k=8",
            "loom_d_r=64",
            "loom_rope_dim=8",
            "loom_ffn_m_dim=128",
            "loom_last_ffn_x_dim=320",
            "loom_dc_num_groups=2",
            "loom_dc_rank=1",
            "max_target_length=128",
            "per_device_batch_size=2",
            "loom_pallas=False",
            "loom_attention=dc_ref",
        ]),
        ("loom_dc2_fused_qknorm", [
            "exp_name=LoomFormerMediumFusedDC2G4R1",
            "loom_dc_qk_norm=True",
            "base_emb_dim=128",
            "base_num_query_heads=4",
            "base_num_kv_heads=4",
            "head_dim=32",
            "base_mlp_dim=256",
            "base_num_decoder_layers=3",
            "vocab_size=256",
            "loom_d_k=8",
            "loom_d_r=64",
            "loom_rope_dim=8",
            "loom_ffn_m_dim=128",
            "loom_last_ffn_x_dim=320",
            "loom_dc_num_groups=2",
            "loom_dc_rank=1",
            "max_target_length=128",
            "per_device_batch_size=2",
            "loom_pallas=False",
            "loom_attention=dc_ref",
        ]),
    ]
    for label, overrides in cases:
      with self.subTest(case=label):
        cfg = _init_cfg(self._tmp.name, overrides)
        init_rng, _, _, mesh, model, _, tx = train.setup_mesh_and_model(cfg)
        state, _, _, _ = max_utils.setup_training_state(
            model, None, tx, cfg, init_rng, mesh, None
        )

        # Check `vo_clone_init` in both scanned layers and terminal `last_layer`
        raw_params = max_utils.unbox_logicallypartioned(state.params)["params"]["decoder"]
        for blk in ("layers", "last_layer"):
          v_k = np.asarray(raw_params[blk]["loom_mha"]["read_v"]["W_r2"]["kernel"])
          o_k = np.asarray(raw_params[blk]["loom_mha"]["read_o"]["W_r2"]["kernel"])
          np.testing.assert_array_equal(v_k, o_k, err_msg=f"{label}/{blk} vo_clone_init mismatch")

        b = int(cfg.global_batch_size_to_train_on)
        t = int(cfg.max_target_length)
        rng = jax.random.PRNGKey(7)
        tok = jax.random.randint(rng, (b, t), 0, cfg.vocab_size, dtype=jnp.int32)
        seg = jnp.concatenate(
            [jnp.ones((b, t // 2), dtype=jnp.int32), 2 * jnp.ones((b, t // 2), dtype=jnp.int32)],
            axis=1,
        )
        pos = jnp.concatenate(
            [
                jnp.broadcast_to(jnp.arange(t // 2, dtype=jnp.int32)[None, :], (b, t // 2)),
                jnp.broadcast_to(jnp.arange(t // 2, dtype=jnp.int32)[None, :], (b, t // 2)),
            ],
            axis=1,
        )
        batch = {
            "inputs": tok,
            "inputs_position": pos,
            "inputs_segmentation": seg,
            "targets": jnp.roll(tok, -1, axis=1),
            "targets_position": pos,
            "targets_segmentation": seg,
        }
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          next_state, metrics = train.train_step(model, cfg, None, state, batch, jax.random.PRNGKey(99))

        loss = float(metrics["scalar"]["learning/loss"])
        grad_norm = float(metrics["scalar"]["learning/raw_grad_norm"])
        param_norm = float(metrics["scalar"]["learning/param_norm"])
        self.assertTrue(np.isfinite(loss) and loss > 0.0, f"{label}: invalid loss {loss}")
        self.assertTrue(np.isfinite(grad_norm) and grad_norm > 0.0, f"{label}: invalid grad_norm {grad_norm}")
        self.assertTrue(np.isfinite(param_norm) and param_norm > 0.0, f"{label}: invalid param_norm {param_norm}")
        for leaf in jax.tree_util.tree_leaves(max_utils.unbox_logicallypartioned(next_state.params)):
          self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))

  @unittest.skipUnless(jax.default_backend() == "tpu", "TPU Pallas + Splash/DC2 parity runs only on TPU")
  def test_tpu_pallas_vs_pure_jax_parity(self):
    for exp_name in ("LoomFormerMedium", "LoomFormerMediumDC2G4R1", "LoomFormerMediumFusedDC2G4R1", "LoomPythia2p8B"):
      with self.subTest(exp_name=exp_name):
        is_dc = "DC2" in exp_name
        common = [
            f"exp_name={exp_name}",
            "base_emb_dim=256",
            "base_num_query_heads=4",
            "base_num_kv_heads=4",
            "head_dim=64",
            "base_mlp_dim=512",
            "base_num_decoder_layers=3",
            "vocab_size=512",
            "loom_d_k=8" if is_dc else "loom_d_k=32",
            "loom_d_r=128",
            "loom_rope_dim=16",
            "loom_ffn_m_dim=256",
            "loom_last_ffn_x_dim=640",
            "loom_dc_num_groups=2",
            "loom_dc_rank=1",
            "dc_grouped_block_q=128",
            "dc_grouped_block_kv=256",
            "dc_grouped_block_kv_compute=128",
            "dc_grouped_bwd_block_q=128",
            "dc_grouped_bwd_block_kv=256",
            "dc_grouped_bwd_block_kv_compute=128",
            "max_target_length=256",
            "per_device_batch_size=2",
            "dtype=bfloat16",
            "weight_dtype=float32",
            "remat_policy=full",
        ]
        ref_extra = ["loom_pallas=False", "loom_attention=dc_ref"] if is_dc else ["loom_pallas=False", "loom_splash=False"]
        tpu_extra = ["loom_pallas=True", "loom_attention=dc_flash"] if is_dc else ["loom_pallas=True", "loom_splash=True"]
        cfg_ref = _init_cfg(self._tmp.name, common + ref_extra)
        cfg_tpu = _init_cfg(self._tmp.name, common + tpu_extra)

        model_ref, mesh = _make_model_and_mesh(cfg_ref)
        model_tpu, _ = _make_model_and_mesh(cfg_tpu)

        b, t = 2, 256
        rng = jax.random.PRNGKey(123)
        tok = jax.random.randint(rng, (b, t), 1, 512, dtype=jnp.int32)
        targets = jnp.roll(tok, -1, axis=1)
        seg = jnp.concatenate(
            [jnp.ones((b, 128), dtype=jnp.int32), 2 * jnp.ones((b, 128), dtype=jnp.int32)],
            axis=1,
        )
        pos = jnp.concatenate(
            [
                jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (b, 128)),
                jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (b, 128)),
            ],
            axis=1,
        )
        mask = jnp.ones((b, t), dtype=jnp.float32)

        with mesh, nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
          variables = model_ref.init(
              {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1), "aqt": jax.random.PRNGKey(2)},
              tok, pos, targets, mask, seg, enable_dropout=False,
          )
          params = variables["params"]

          def loss_fn(mdl, p):
            xent, _, _ = mdl.apply(
                {"params": p}, tok, pos, targets, mask, seg, enable_dropout=False,
            )
            return jnp.mean(xent.astype(jnp.float32))

          loss_ref, grads_ref = jax.jit(jax.value_and_grad(lambda p: loss_fn(model_ref, p)))(params)
          loss_tpu, grads_tpu = jax.jit(jax.value_and_grad(lambda p: loss_fn(model_tpu, p)))(params)

        loss_diff = abs(float(loss_ref) - float(loss_tpu))
        self.assertLess(loss_diff, 2e-2, f"{exp_name}: loss_ref={float(loss_ref):.6f} vs loss_tpu={float(loss_tpu):.6f}")

        g_ref = max_utils.unbox_logicallypartioned(grads_ref)
        g_tpu = max_utils.unbox_logicallypartioned(grads_tpu)
        for path, gr in jax.tree_util.tree_leaves_with_path(g_ref):
          gt = gr
          cur = g_tpu
          for k in path:
            cur = cur[k.key]
          gt = cur
          a, b_arr = np.asarray(gr, dtype=np.float32), np.asarray(gt, dtype=np.float32)
          denom = float(np.linalg.norm(a) * np.linalg.norm(b_arr))
          if denom > 1e-10:
            cos = float(np.sum(a * b_arr) / denom)
            self.assertGreater(cos, 0.99, f"{exp_name} grad cosine too low on {path}: {cos:.6f}")


if __name__ == "__main__":
  unittest.main()
