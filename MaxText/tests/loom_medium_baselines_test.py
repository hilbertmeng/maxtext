"""Shape and training checks for the matched Medium control runs."""

import tempfile
import unittest
from pathlib import Path

from flax.linen import partitioning
from jax import numpy as jnp
import jax
import numpy as np

from loom_loop_test import SMALL_LOOP, make_batch, model_args
from loomformer_merge_test import _init_cfg, _make_model_and_mesh
from layers import models
import max_utils
import train


UNSHARED = "LoomFormerMediumP5M8x3C5WriteVNormPlainLoopUnshared"
LLAMA_2X = "LlamaMediumPropTruePile2X"
LLAMA_LOOP = "LlamaMediumPropP5M8x3C5GatedLoop"
LLAMA_DEEP = "LlamaMediumProp34LTruePile"


class LoomMediumBaselinesTest(unittest.TestCase):

  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.tmp = tmp.name
    (Path(self.tmp) / "loom_merge_test").mkdir()

  def decoder_shapes(self, name):
    cfg = _init_cfg(self.tmp, [f"exp_name={name}", "per_device_batch_size=1", "max_target_length=128"])
    model, mesh = _make_model_and_mesh(cfg)
    args = model_args(make_batch())
    with mesh, partitioning.axis_rules(cfg.logical_axis_rules):
      params = jax.eval_shape(lambda rng: model.init({"params": rng}, *args, enable_dropout=False),
                              jax.random.PRNGKey(0))["params"]
    params = max_utils.unbox_logicallypartioned(params)
    return cfg, params["decoder"], sum(leaf.size for leaf in jax.tree.leaves(params))

  def test_formal_baseline_shapes_and_budgets(self):
    cfg, unshared, total = self.decoder_shapes(UNSHARED)
    self.assertEqual((cfg.num_decoder_layers, cfg.loom_loop_repeats, cfg.steps), (34, 1, 15600))
    self.assertEqual(unshared["layers"]["ffn_W_w1"]["kernel"].shape, (1200, 33, 256))
    self.assertEqual(unshared["layers"]["loom_mha"]["read_v"]["W_r2"]["kernel"].shape, (256, 33, 16, 32))
    self.assertEqual(total, 682_670_564)
    cfg, _, dense_total = self.decoder_shapes(LLAMA_2X)
    self.assertEqual((cfg.num_decoder_layers, cfg.steps, cfg.learning_rate_schedule_steps), (18, 27000, 27000))
    self.assertEqual(dense_total, 432_121_200)
    cfg, decoder, loop_total = self.decoder_shapes(LLAMA_LOOP)
    self.assertEqual((cfg.llama_loop_repeats, cfg.llama_loop_prelude, cfg.llama_loop_middle), (3, 5, 8))
    self.assertEqual(cfg.steps, 15600)
    self.assertEqual(loop_total - dense_total, 40_832)
    self.assertEqual({k for k in decoder if k.endswith("_layers")}, {"prelude_layers", "middle_layers", "coda_layers"})
    for name, count in (("prelude_layers", 5), ("middle_layers", 8), ("coda_layers", 5)):
      self.assertTrue(all(leaf.shape[1] == count for leaf in jax.tree.leaves(decoder[name])))

    cfg, decoder, deep_total = self.decoder_shapes(LLAMA_DEEP)
    self.assertEqual((cfg.num_decoder_layers, cfg.llama_loop_repeats), (34, 1))
    self.assertEqual((cfg.steps, cfg.learning_rate_schedule_steps), (15600, 15600))
    self.assertEqual(deep_total, 708_639_600)
    self.assertEqual({k for k in decoder if k == "layers" or k.endswith("_layers")}, {"layers"})
    self.assertTrue(all(leaf.shape[1] == 34 for leaf in jax.tree.leaves(decoder["layers"])))
    self.assertFalse(any(k.startswith("loop_boundary_") for k in decoder))

  def test_llama_gate_initial_mix_and_full_remat_updates(self):
    cfg = _init_cfg(self.tmp, [
        f"exp_name={LLAMA_LOOP}", *SMALL_LOOP[1:],
        "llama_loop_prelude=1", "llama_loop_middle=2", "base_emb_dim=132", "head_dim=33",
        "attention=dot_product", "remat_policy=full", "warmup_steps_fraction=0",
        "record_training_health_metrics=True",
    ])
    key, _, _, mesh, model, _, tx = train.setup_mesh_and_model(cfg)
    state, _, _, _ = max_utils.setup_training_state(model, None, tx, cfg, key, mesh, None)
    batch = make_batch()
    x = jax.random.normal(jax.random.PRNGKey(1), (1, 4, cfg.emb_dim))
    anchor = jax.random.normal(jax.random.PRNGKey(2), x.shape)
    step = jax.jit(lambda st, rng: train.train_step(model, cfg, None, st, batch, rng))
    with mesh, partitioning.axis_rules(cfg.logical_axis_rules):
      gate = models.LlamaLoopBoundary(cfg)
      mixed, _ = gate.init_with_output(key, x, anchor)
      np.testing.assert_allclose(mixed, 0.15 * anchor + 0.85 * x, rtol=1e-6, atol=1e-6)
      for i in range(2):
        state, metrics = step(state, jax.random.PRNGKey(10 + i))
        self.assertTrue(np.isfinite(metrics["scalar"]["learning/loss"]))
        for boundary in ("loop_boundary_0", "loop_boundary_1"):
          for leaf in ("gate_x/kernel", "b_x_bias", "e_loop_bias"):
            grad_norm = float(metrics["scalar"][f"raw_grads/decoder/{boundary}/{leaf}"])
            self.assertTrue(np.isfinite(grad_norm) and grad_norm > 0)


if __name__ == "__main__":
  unittest.main()
