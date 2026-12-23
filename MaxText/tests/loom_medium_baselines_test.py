"""Shape and training checks for the matched Medium control runs."""

import tempfile
import unittest
from pathlib import Path

from flax import linen as nn
from flax.linen import partitioning
from jax import numpy as jnp
import jax
import numpy as np

from loom_loop_test import SMALL_LOOP, make_batch, model_args
from loomformer_merge_test import _init_cfg, _make_model_and_mesh
from layers import models
import max_utils
import maxtext_utils
import train


UNSHARED = "LoomFormerMediumP5M8x3C5WriteVNormPlainLoopUnshared"
LLAMA_2X = "LlamaMediumPropTruePile2X"
LLAMA_LOOP = "LlamaMediumPropP5M8x3C5GatedLoop"
LLAMA_DEEP = "LlamaMediumProp34LTruePile"
LLAMA_PARCAE = "LlamaMediumPropP5M8x3C5Parcae"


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

  def test_llama_parcae_budget_and_weight_decay(self):
    cfg, decoder, total = self.decoder_shapes(LLAMA_PARCAE)
    self.assertTrue(cfg.llama_loop_parcae)
    self.assertEqual((cfg.llama_loop_repeats, cfg.llama_loop_prelude, cfg.llama_loop_middle), (3, 5, 8))
    self.assertEqual((cfg.steps, cfg.learning_rate_schedule_steps, cfg.mlp_dim), (15600, 15600, 3156))
    self.assertEqual(total, 432_153_600)
    self.assertFalse(any(k.startswith("loop_boundary_") for k in decoder))
    parcae = decoder["parcae_loop"]
    self.assertEqual(set(parcae), {"A_log", "dt_bias", "B", "C", "prelude_norm"})
    self.assertEqual(parcae["B"].shape, (1200, 1200))
    self.assertEqual(parcae["C"].shape, (1200, 1200))
    self.assertTrue(all(x.shape[1] == 8 for x in jax.tree.leaves(decoder["middle_layers"])))
    wd = train.get_wd_tree(cfg, {"decoder": decoder})["decoder"]
    self.assertEqual(jax.tree.leaves(wd["parcae_loop"]), [0.0] * 5)
    self.assertIn(cfg.adam_weight_decay, jax.tree.leaves(wd["middle_layers"]))

  def test_llama_parcae_initial_math_and_remat_training(self):
    cfg = _init_cfg(self.tmp, [
        f"exp_name={LLAMA_PARCAE}", *SMALL_LOOP[1:],
        "llama_loop_prelude=1", "llama_loop_middle=2", "base_emb_dim=132", "head_dim=33",
        "attention=dot_product", "remat_policy=full", "warmup_steps_fraction=0",
        "record_training_health_metrics=True",
    ])
    key, _, _, mesh, model, _, tx = train.setup_mesh_and_model(cfg)
    state, _, _, _ = max_utils.setup_training_state(model, None, tx, cfg, key, mesh, None)
    batch = make_batch()
    anchor = jax.random.normal(jax.random.PRNGKey(2), (1, 4, cfg.emb_dim))
    step = jax.jit(lambda st, rng: train.train_step(model, cfg, None, st, batch, rng))
    losses = []
    with mesh, partitioning.axis_rules(cfg.logical_axis_rules):
      loop = models.LlamaParcaeLoop(cfg)
      (decay, injection), params = loop.init_with_output(key, anchor, method=loop.prepare)
      norm = anchor * jax.lax.rsqrt(jnp.mean(jnp.square(anchor), axis=-1, keepdims=True)
                                   + cfg.normalization_layer_epsilon)
      np.testing.assert_allclose(decay, np.sqrt(0.2), rtol=1e-6)
      np.testing.assert_allclose(injection, -np.log(np.sqrt(0.2)) * norm, atol=2e-6)
      carry = loop.apply(params, jnp.zeros_like(anchor), decay, injection, method=loop.inject)
      np.testing.assert_array_equal(carry, injection)
      next_carry = loop.apply(params, carry, decay, injection, method=loop.inject)
      np.testing.assert_allclose(next_carry, carry * decay + injection, atol=1e-6)
      np.testing.assert_array_equal(loop.apply(params, carry, method=loop.readout), carry)
      for i in range(2):
        state, metrics = step(state, jax.random.PRNGKey(10 + i))
        scalars = metrics["scalar"]
        losses.append(float(scalars["learning/loss"]))
        for leaf in ("A_log", "dt_bias", "B", "C", "prelude_norm/scale"):
          grad_norm = float(scalars[f"raw_grads/decoder/parcae_loop/{leaf}"])
          self.assertTrue(np.isfinite(grad_norm) and grad_norm > 0, leaf)
    self.assertTrue(np.isfinite(losses).all())
    self.assertLess(losses[1], losses[0])

  def test_llama_parcae_eight_device_fsdp(self):
    if jax.local_device_count() != 8:
      self.skipTest("Requires eight host devices for the FSDP gate")
    cfg = _init_cfg(self.tmp, [f"exp_name={LLAMA_PARCAE}", "max_target_length=128",
                              "per_device_batch_size=1", "ici_fsdp_parallelism=8"])
    model, mesh = _make_model_and_mesh(cfg)
    args = model_args({key: jnp.repeat(value, 8, axis=0) for key, value in make_batch().items()})
    key = jax.random.PRNGKey(0)

    def init(rng):
      return model.init({"params": rng}, *args, enable_dropout=False)["params"]

    with mesh, partitioning.axis_rules(cfg.logical_axis_rules):
      shapes = jax.eval_shape(init, key)
      shardings = nn.logical_to_mesh_sharding(nn.get_partition_spec(shapes), mesh, cfg.logical_axis_rules)
      params = max_utils.unbox_logicallypartioned(jax.jit(init, out_shardings=shardings)(key))
    self.assertEqual(mesh.shape["fsdp"], 8)
    for projection in ("B", "C"):
      self.assertEqual(params["decoder"]["parcae_loop"][projection].addressable_shards[0].data.shape, (150, 1200))
    maxtext_utils.assert_params_sufficiently_sharded(
        params, mesh, cfg.sharding_tolerance, replicated_by_design=train.rank_up_replication_filter(cfg),
    )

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
