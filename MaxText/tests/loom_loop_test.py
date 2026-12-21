"""Check the repeated Loom middle stack through the MaxText training entry points."""

import itertools
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from flax import linen as nn
from flax.linen import partitioning as nn_partitioning
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np

from loomformer_merge_test import _init_cfg, _make_model_and_mesh
from layers import linears, loomformer as lf, loom_pallas as lp
import max_utils
import train


LOOP_EXP = "LoomFormerMediumP5M8x3C5"
WRITE_V_NORM_EXP = "LoomFormerMediumP5M8x3C5WriteVNorm"
A2_EXP = "LoomFormerMediumP5M8x3C5WriteVNormA2"
MUDD_EXP = "LoomFormerMediumP5M8x3C5WriteVNormMudd"
ROTATE_EXP = "LoomFormerMediumP5M8x3C5WriteVNormFFNRotate"
SWAP_EXP = "LoomFormerMediumP5M8x3C5WriteVNormFFNSwapPass2"
SMALL_LOOP = [
    f"exp_name={LOOP_EXP}",
    "base_emb_dim=128", "base_num_query_heads=4", "base_num_kv_heads=4", "head_dim=32",
    "base_mlp_dim=128", "base_num_decoder_layers=5", "vocab_size=64",
    "loom_loop_prelude=1", "loom_loop_middle=2", "loom_d_k=8", "loom_d_r=64",
    "loom_rope_dim=8", "loom_ffn_m_dim=64", "loom_last_ffn_x_dim=192",
    "max_target_length=128", "per_device_batch_size=1", "dtype=float32",
    "weight_dtype=float32", "loom_splash=False", "logits_fp32_output_bf16_backward=False",
]


def make_batch():
  tok = jax.random.randint(jax.random.PRNGKey(7), (1, 128), 0, 64, dtype=jnp.int32)
  pos = jnp.tile(jnp.arange(64), 2)[None]
  seg = jnp.repeat(jnp.array([[1, 2]], dtype=jnp.int32), 64, axis=1)
  return {
      "inputs": tok, "inputs_position": pos, "inputs_segmentation": seg,
      "targets": jnp.roll(tok, -1, axis=1), "targets_position": pos, "targets_segmentation": seg,
  }


def model_args(batch):
  return (batch["inputs"], batch["inputs_position"], batch["targets"],
          batch["targets_segmentation"], batch["inputs_segmentation"])


class LoomLoopTest(unittest.TestCase):

  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.tmp = tmp.name
    (Path(self.tmp) / "loom_merge_test").mkdir()

  def test_formal_parameter_budget_and_weight_decay(self):
    for exp, total in (("LoomFormerMedium2X", 432_112_228), (LOOP_EXP, 432_113_060),
                       (WRITE_V_NORM_EXP, 432_113_060), (A2_EXP, 432_113_060), (MUDD_EXP, 432_114_716),
                       (ROTATE_EXP, 432_113_060), (SWAP_EXP, 432_113_060)):
      with self.subTest(exp=exp):
        cfg = _init_cfg(self.tmp, [
            f"exp_name={exp}", "per_device_batch_size=1", "max_target_length=128", "loom_pallas=False",
        ])
        self.assertEqual(cfg.loom_ffn_write_v_norm, exp in (WRITE_V_NORM_EXP, A2_EXP, MUDD_EXP, ROTATE_EXP, SWAP_EXP))
        if cfg.loom_ffn_write_v_norm:
          self.assertIsNone(cfg.loom_embed_write_divisor)
        model, mesh = _make_model_and_mesh(cfg)
        args = model_args(make_batch())
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          shapes = jax.eval_shape(lambda key: model.init({"params": key}, *args, enable_dropout=False),
                                  jax.random.PRNGKey(0))
        params = max_utils.unbox_logicallypartioned(shapes["params"])
        self.assertEqual(sum(leaf.size for leaf in jax.tree.leaves(params)), total)
        dec = params["decoder"]
        if exp == "LoomFormerMedium2X":
          self.assertEqual(dec["layers"]["loom_mha"]["m_write"]["W_w2"]["kernel"].shape, (256, 17, 16, 32))
          self.assertEqual(dec["layers"]["loom_mha"]["m_write"]["W_w2"]["bias"].shape, (16, 17, 32))
          continue
        if exp == MUDD_EXP:
          mid = dec["middle_layer_0"]
          self.assertEqual(mid["loom_mha"]["m_write"]["W_w2"]["kernel"].shape, (3, 256, 16, 32))
          router = mid["vector_mudd"]["router"]
          self.assertEqual(router["dynamic_dense_conn2"]["kernel"].shape, (68, 2, 34))
          wd = train.get_wd_tree(cfg, params)["decoder"]["middle_layer_0"]["vector_mudd"]
          self.assertEqual(wd["attn_postnorm"]["scale"], 0.0)
          self.assertEqual(wd["ffn_residual_postnorm"]["scale"], 0.0)
          continue
        mid = dec["middle_layers"]
        if exp in (ROTATE_EXP, SWAP_EXP):
          self.assertEqual(mid["ffn_x"]["wi_0"]["kernel"].shape, (1200, 8, 2312))
          self.assertEqual(mid["ffn_x"]["wi_1"]["kernel"].shape, (1200, 8, 2312))
          self.assertEqual(mid["ffn_x"]["wo"]["kernel"].shape, (2312, 8, 1200))
        self.assertEqual(mid["loom_mha"]["W_r1"]["kernel"].shape, (1200, 8, 256))
        self.assertEqual(mid["loom_mha"]["W_w1"]["kernel"].shape, (1200, 8, 256))
        self.assertEqual(mid["ffn_W_w1"]["kernel"].shape, (1200, 8, 256))
        self.assertEqual(mid["loom_mha"]["read_v"]["W_r2"]["kernel"].shape, (3, 8, 256, 16, 32))
        self.assertEqual(mid["ln_1"]["scale"].shape, (3, 8, 1200))
        self.assertEqual(dec["prelude_layers"]["loom_mha"]["W_r1"]["kernel"].shape[1], 5)
        self.assertEqual(dec["coda_layers"]["loom_mha"]["W_r1"]["kernel"].shape[1], 4)
        for writer in (mid["loom_mha"]["m_write"], mid["ffn_m_write"]):
          self.assertEqual(writer["W_w2"]["kernel"].shape, (3, 8, 256, 16, 32))
          self.assertEqual(writer["W_w2"]["bias"].shape, (3, 8, 16, 32))
          self.assertEqual(writer["W_wg"]["kernel"].shape, (1200, 8, 16))
          self.assertEqual(writer["b_wg"].shape, (3, 8, 16))
        boxed = shapes["params"]["decoder"]["middle_layers"]["ffn_m_write"]["W_w2"]["kernel"]
        self.assertEqual(boxed.names[:2], (None, "layers"))
        wd = train.get_wd_tree(cfg, params)
        exempt = {"bias", "b_wg", "b_sg", "b_rg", "b_rg_bar", "c_qk", "c_vo",
                  "scale", "b_x_bias", "b_m_bias", "e_loop_bias"}
        for path, value in flatten_dict(wd["decoder"]).items():
          with self.subTest(path=path):
            expected = 0.0 if path[-1] in exempt else cfg.adam_weight_decay
            self.assertEqual(value, expected)

  def test_pass_gradients_and_two_train_steps(self):
    cfg = _init_cfg(self.tmp, SMALL_LOOP + ["loom_pallas=False"])
    init_rng, _, _, mesh, model, _, tx = train.setup_mesh_and_model(cfg)
    state, _, _, _ = max_utils.setup_training_state(model, None, tx, cfg, init_rng, mesh, None)
    batch = make_batch()
    args = model_args(batch)
    mid = max_utils.unbox_logicallypartioned(state.params)["params"]["decoder"]["middle_layers"]
    o_kernel = np.asarray(mid["loom_mha"]["read_o"]["W_r2"]["kernel"])
    v_kernel = np.asarray(mid["loom_mha"]["read_v"]["W_r2"]["kernel"])
    np.testing.assert_array_equal(v_kernel, o_kernel)
    self.assertFalse(np.array_equal(o_kernel[0], o_kernel[1]))

    def loss(params):
      xent, _, _ = model.apply(params, *args, enable_dropout=False)
      return jnp.mean(xent)

    step = jax.jit(lambda st, key: train.train_step(model, cfg, None, st, batch, key))
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      grads = jax.jit(jax.grad(loss))(state.params)
      for seed in (99, 100):
        state, metrics = step(state, jax.random.PRNGKey(seed))
        for key in ("learning/loss", "learning/raw_grad_norm", "learning/param_norm"):
          self.assertTrue(np.isfinite(float(metrics["scalar"][key])))
    self.assertEqual(int(state.step), 2)
    mid = max_utils.unbox_logicallypartioned(grads)["params"]["decoder"]["middle_layers"]
    for kernel in (mid["loom_mha"]["read_o"]["W_r2"]["kernel"],
                   mid["loom_mha"]["m_write"]["W_w2"]["kernel"], mid["ffn_m_write"]["W_w2"]["kernel"]):
      passes = np.asarray(kernel)
      self.assertTrue(np.isfinite(passes).all())
      self.assertTrue(np.all(np.linalg.norm(passes.reshape(3, -1), axis=1) > 0))
      for first, second in itertools.combinations(passes, 2):
        self.assertFalse(np.array_equal(first, second))

  def test_boundary_initial_mix_and_flat_carry(self):
    cfg = SimpleNamespace(num_query_heads=2, head_dim=4, emb_dim=8, dtype=jnp.float32,
                          weight_dtype=jnp.float32, matmul_precision="default", normalization_layer_epsilon=1e-6)
    gate = lf.LoomLoopBoundary(cfg, lf.LoomConfig(loom_d_k=3))
    x = jnp.arange(16, dtype=jnp.float32).reshape(1, 2, 8)
    M = jnp.arange(24, dtype=jnp.float32).reshape(1, 2, 3, 4)
    key = jax.random.PRNGKey(0)
    params = gate.init(key, (x, M), (x + 2, M - 4))
    x_new, M_new = gate.apply(params, (x, M), (x + 2, M - 4))
    np.testing.assert_allclose(x_new, x + .3, atol=2e-6)
    np.testing.assert_allclose(M_new, M - .6, atol=2e-6)
    flat = M.reshape(1, 2, 12)
    _, flat_new = gate.apply(params, (x, flat), (x + 2, flat - 4))
    np.testing.assert_array_equal(flat_new, M_new.reshape(flat.shape))

  def test_fused_adapter_forward_and_gradients(self):
    self.check_fused_adapter(SMALL_LOOP, "none", 1.0)

  def test_write_value_normalization_fused_forward_and_gradients(self):
    self.check_fused_adapter([f"exp_name={WRITE_V_NORM_EXP}", *SMALL_LOOP[1:]], "full", None)

  def test_ffn_rotation_preserves_kernel_init_and_routes_gradients(self):
    cfg = _init_cfg(self.tmp, [f"exp_name={ROTATE_EXP}", *SMALL_LOOP[1:], "loom_pallas=False"])
    _, mesh = _make_model_and_mesh(cfg)
    width = 96
    x = jax.random.normal(jax.random.PRNGKey(0), (1, 3, cfg.emb_dim))
    key = jax.random.PRNGKey(1)
    std = cfg.loom_init_std
    original = linears.MlpBlock(
        cfg, intermediate_dim=width, activations=("silu", "linear"),
        kernel_init=lambda k, s, dt, *_: nn.initializers.normal(std)(k, s, dt),
        dtype=cfg.dtype, weight_dtype=cfg.weight_dtype, intermediate_dropout_rate=cfg.dropout_rate,
    )
    rotated = lf.LoomRotatingFFN(cfg, width, std)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      orig_params = original.init(key, x, deterministic=True)["params"]
      params = rotated.init(key, x, 0, deterministic=True)["params"]
      original_kernels = max_utils.unbox_logicallypartioned(orig_params)
      kernels = max_utils.unbox_logicallypartioned(params)
      for name in ("wi_0", "wi_1", "wo"):
        np.testing.assert_array_equal(kernels[name]["kernel"], original_kernels[name]["kernel"])
      np.testing.assert_array_equal(
          rotated.apply({"params": params}, x, 0, deterministic=True),
          original.apply({"params": orig_params}, x, deterministic=True),
      )

      def selected(p, pass_idx):
        g, v, o = (p[name]["kernel"] for name in ("wi_0", "wi_1", "wo"))
        return ((g, v, o), (g, o.T, v.T), (o.T, v, g.T))[pass_idx]

      for pass_idx in (1, 2):
        def reference(p):
          g, v, o = selected(p, pass_idx)
          rotated_tree = {name: {"kernel": value} for name, value in zip(("wi_0", "wi_1", "wo"), (g, v, o))}
          return original.apply({"params": rotated_tree}, x, deterministic=True).sum()

        def actual(p):
          return rotated.apply({"params": p}, x, pass_idx, deterministic=True).sum()

        np.testing.assert_array_equal(actual(kernels), reference(kernels))
        for a, e in zip(jax.tree.leaves(jax.grad(actual)(kernels)), jax.tree.leaves(jax.grad(reference)(kernels))):
          self.assertTrue(np.any(a))
          np.testing.assert_array_equal(a, e)

      second_only = lf.LoomRotatingFFN(cfg, width, std, rotate_third_pass=False)
      for pass_idx, expected in ((0, original), (1, rotated), (2, original)):
        expected_args = (x, 1) if pass_idx == 1 else (x,)

        def actual(p):
          return second_only.apply({"params": p}, x, pass_idx, deterministic=True).sum()

        def reference(p):
          return expected.apply({"params": p}, *expected_args, deterministic=True).sum()

        np.testing.assert_array_equal(actual(kernels), reference(kernels))
        for a, e in zip(jax.tree.leaves(jax.grad(actual)(kernels)), jax.tree.leaves(jax.grad(reference)(kernels))):
          np.testing.assert_array_equal(a, e)

  def test_ffn_swap_pass2_scanned_train_step(self):
    self._check_ffn_scanned_train_step(SWAP_EXP, 96)

  def test_ffn_a2_scanned_train_step(self):
    self._check_ffn_scanned_train_step(A2_EXP, 392)

  def _check_ffn_scanned_train_step(self, exp, width):
    overrides = [*SMALL_LOOP[1:], f"base_mlp_dim={width}", "loom_pallas=False", "remat_policy=full"]
    cfg = _init_cfg(self.tmp, [f"exp_name={exp}", *overrides])
    ref_cfg = _init_cfg(self.tmp, [f"exp_name={WRITE_V_NORM_EXP}", *overrides])
    init_rng, _, _, mesh, model, _, tx = train.setup_mesh_and_model(cfg)
    ref, _ = _make_model_and_mesh(ref_cfg)
    state, _, _, _ = max_utils.setup_training_state(model, None, tx, cfg, init_rng, mesh, None)
    batch = make_batch()
    step = jax.jit(lambda st, key: train.train_step(model, cfg, None, st, batch, key))
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      key = jax.random.PRNGKey(0)
      original_params = jax.jit(lambda k: ref.init(k, *model_args(batch), enable_dropout=False))(key)["params"]
      trial_params = jax.jit(lambda k: model.init(k, *model_args(batch), enable_dropout=False))(key)["params"]
      self.assertEqual(jax.tree.structure(original_params), jax.tree.structure(trial_params))
      for original_leaf, trial_leaf in zip(jax.tree.leaves(original_params), jax.tree.leaves(trial_params)):
        np.testing.assert_array_equal(original_leaf, trial_leaf)
      for seed in (99, 100):
        state, metrics = step(state, jax.random.PRNGKey(seed))
        for name in ("learning/loss", "learning/raw_grad_norm", "learning/param_norm"):
          self.assertTrue(np.isfinite(float(metrics["scalar"][name])))
    self.assertEqual(int(state.step), 2)

  def test_ffn_a2_preserves_lanes_shards_and_gradients(self):
    if jax.device_count() < 4:
      self.skipTest("Requires four devices to cover simultaneous batch and feature sharding")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "tensor"))
    rules = (("activation_batch", "fsdp"), ("activation_mlp", "tensor"))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None, "tensor"))
    source = np.arange(2 * 4 * 2 * 392, dtype=np.float32).reshape(2, 4, 2, 392)
    x = jax.device_put(source.reshape(2, 4, 784), sharding)

    def roll_expected(values, shift):
      blocks = values[..., :384].reshape(2, 4, 2, 3, 128)
      moved = np.roll(blocks, shift, axis=-2).reshape(2, 4, 2, 384)
      return np.concatenate((moved, values[..., 384:]), axis=-1).reshape(2, 4, 784)

    with mesh, nn_partitioning.axis_rules(rules):
      for shift in (0, 17, 37):
        with self.subTest(shift=shift):
          def forward(value):
            return lf.loom_ffn_local_block_roll(value, shift, mesh=mesh)

          def backward(cotangent):
            return jax.vjp(forward, jnp.zeros_like(cotangent))[1](cotangent)[0]

          for fn, expected in ((forward, shift), (backward, -shift)):
            compiled = jax.jit(fn, in_shardings=sharding, out_shardings=sharding).lower(x).compile()
            np.testing.assert_array_equal(compiled(x), roll_expected(source, expected))
            self.assertNotRegex(compiled.as_text(), r"\b(collective-permute|all-gather|all-to-all|all-reduce)\(")

  def test_two_postnormalized_history_routes(self):
    cfg = _init_cfg(self.tmp, [f"exp_name={MUDD_EXP}", *SMALL_LOOP[1:], "loom_pallas=False"])
    _, mesh = _make_model_and_mesh(cfg)
    router = lf.LoomVectorMudd(cfg, mesh, None, history_slots=4)
    x = jax.random.normal(jax.random.PRNGKey(0), (1, 2, cfg.emb_dim))
    history = (jnp.flip(x, axis=-1), x)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      params = router.init(jax.random.PRNGKey(1), x, history)["params"]
      attn, ffn_residual = router.apply({"params": params}, x, history)
      np.testing.assert_array_equal(attn, x)
      np.testing.assert_array_equal(ffn_residual, x)

      def for_route(p, route):
        return router.apply({"params": p}, x, history)[route].sum()

      for route in (0, 1):
        grads = max_utils.unbox_logicallypartioned(jax.grad(for_route)(params, route))
        bias_grad = np.asarray(grads["router"]["dense_proj2.bias"])
        self.assertTrue(np.all(bias_grad[route, :2] != 0))
        np.testing.assert_array_equal(bias_grad[1 - route], 0)
        np.testing.assert_array_equal(bias_grad[:, 2:], 0)

  def test_mudd_fused_forward_and_gradients(self):
    self.check_fused_adapter([f"exp_name={MUDD_EXP}", *SMALL_LOOP[1:]], "full", None)

  def check_fused_adapter(self, overrides, remat, ffn_divisor):
    cfg = _init_cfg(self.tmp, overrides + ["loom_pallas=False", f"remat_policy={remat}"])
    fused_cfg = _init_cfg(self.tmp, overrides + ["loom_pallas=True", f"remat_policy={remat}"])
    model, mesh = _make_model_and_mesh(cfg)
    fused, _ = _make_model_and_mesh(fused_cfg)
    args = model_args(make_batch())
    read, write = lp.read, lp.write

    def write_interpreted(*args, **kwargs):
      self.assertEqual(kwargs["content_divisors"], (None, ffn_divisor))
      return write(*args, **kwargs, interpret=True)

    def loss(mod, params):
      xent, _, _ = mod.apply({"params": params}, *args, enable_dropout=False)
      return jnp.mean(xent)

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      key = jax.random.PRNGKey(0)
      params = model.init({"params": key}, *args, enable_dropout=False)["params"]
      expected, ref_grads = jax.jit(jax.value_and_grad(lambda p: loss(model, p)))(params)
      with mock.patch.object(lf, "is_tpu_target", return_value=True), \
           mock.patch.object(lp, "read", side_effect=lambda *a, **kw: read(*a, **kw, interpret=True)), \
           mock.patch.object(lp, "write", side_effect=write_interpreted):
        fused_params = fused.init({"params": key}, *args, enable_dropout=False)["params"]
        actual, grads = jax.jit(jax.value_and_grad(lambda p: loss(fused, p)))(fused_params)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    ref_grads = flatten_dict(max_utils.unbox_logicallypartioned(ref_grads))
    grads = flatten_dict(max_utils.unbox_logicallypartioned(grads))
    self.assertEqual(ref_grads.keys(), grads.keys())
    # Across repeated layers the two contraction orders can cancel individual
    # components differently. Compare each gradient tensor at its own scale
    # and check each middle rank-up pass separately.
    for path, ref in ref_grads.items():
      slices = 3 if path[1] == "middle_layers" and path[-2] in ("W_r2", "W_w2") else 1
      ref = np.asarray(ref).reshape(slices, -1)
      actual = np.asarray(grads[path]).reshape(slices, -1)
      error = np.linalg.norm(actual - ref, axis=1)
      tolerance = 5e-4 * np.linalg.norm(ref, axis=1) + 2e-7 * np.sqrt(ref.shape[1])
      np.testing.assert_array_less(error, tolerance, err_msg="/".join(path))


if __name__ == "__main__":
  unittest.main()
