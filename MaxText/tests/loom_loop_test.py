"""Check the repeated Loom middle stack through the MaxText training entry points."""

from dataclasses import replace
import itertools
import math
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
from layers import linears, loomformer as lf, loom_pallas as lp, residual_connections
import max_utils
import maxtext_utils
import train


LOOP_EXP = "LoomFormerMediumP5M8x3C5"
WRITE_V_NORM_EXP = "LoomFormerMediumP5M8x3C5WriteVNorm"
PARCAE_EXP = "LoomFormerMediumP5M8x3C5WriteVNormParcae"
A2_EXP = "LoomFormerMediumP5M8x3C5WriteVNormA2"
MUDD_EXP = "LoomFormerMediumP5M8x3C5WriteVNormMudd"
PER_PASS_MUDD_EXP = "LoomFormerMediumP5M8x3C5WriteVNormPlainLoopMuddPerPass"
UNSHARED_MUDD_EXP = "LoomFormerMediumP5M8x3C5WriteVNormPlainLoopUnsharedMudd"
M_SLOT_ATTNRES_EXP = PER_PASS_MUDD_EXP + "MSlotAttnRes"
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
SMALL_UNSHARED_MUDD = [
    f"exp_name={UNSHARED_MUDD_EXP}",
    *(arg for arg in SMALL_LOOP[1:] if not arg.startswith("loom_loop_")),
]
PARCAE_LEAVES = {
    ("ln_pre_x", "scale"), ("ln_pre_m_scale",),
    ("A_log_x",), ("dt_bias_x",), ("B_x",), ("C_x",),
    ("A_log_m",), ("dt_bias_m",), ("B_m",), ("C_m",),
}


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
                       (ROTATE_EXP, 432_113_060), (SWAP_EXP, 432_113_060), (PARCAE_EXP, 432_112_708)):
      with self.subTest(exp=exp):
        cfg = _init_cfg(self.tmp, [
            f"exp_name={exp}", "per_device_batch_size=1", "max_target_length=128", "loom_pallas=False",
        ])
        self.assertEqual(cfg.loom_ffn_write_v_norm,
                         exp in (WRITE_V_NORM_EXP, A2_EXP, MUDD_EXP, ROTATE_EXP, SWAP_EXP, PARCAE_EXP))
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
        self.assertEqual("parcae_loop" in dec, exp == PARCAE_EXP)
        if exp == PARCAE_EXP:
          self.assertFalse(any(name.startswith("loop_boundary_") for name in dec))
          self.assertEqual(cfg.steps, 15600)
          self.assertEqual(cfg.learning_rate_schedule_steps, 15600)
          interface = flatten_dict(shapes["params"]["decoder"]["parcae_loop"])
          self.assertEqual(interface.keys(), PARCAE_LEAVES)
          self.assertEqual(sum(leaf.value.size for leaf in interface.values()), 2_885_744)
          for name in ("B_x", "C_x"):
            self.assertEqual(interface[(name,)].names, ("embed", "mlp"))
          for name in ("B_m", "C_m"):
            self.assertEqual(interface[(name,)].names, ("kv", None))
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
            expected = 0.0 if path[0] == "parcae_loop" or path[-1] in exempt else cfg.adam_weight_decay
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

  def test_parcae_configuration_validation(self):
    cfg = lf.LoomConfig(loom_loop_parcae=True, loom_loop_repeats=3, loom_loop_middle=2)
    cfg.validate(2, 4, 8, 5)
    for overrides in (
        {"loom_loop_parcae": 1}, {"loom_loop_parcae_decay_init": 0.0},
        {"loom_loop_parcae_decay_init": 1.0}, {"loom_loop_parcae_decay_init": math.inf},
        {"loom_loop_parcae_decay_init": math.nan}, {"loom_loop_parcae_decay_init": "invalid"},
        {"loom_loop_repeats": 1}, {"loom_loop_boundary_gate": True}, {"loom_vector_mudd": True},
    ):
      with self.subTest(overrides=overrides), self.assertRaises(ValueError):
        replace(cfg, **overrides).validate(2, 4, 8, 5)

  def test_parcae_initial_math_and_flat_carry(self):
    cfg = SimpleNamespace(emb_dim=8, head_dim=4, dtype=jnp.float32, weight_dtype=jnp.float32,
                          matmul_precision="default", normalization_layer_epsilon=1e-6)
    lc = lf.LoomConfig(loom_d_k=3, loom_loop_parcae=True, loom_loop_repeats=3)
    module = lf.LoomParcaeLoop(cfg, lc)
    x = jnp.arange(-8, 8, dtype=jnp.float32).reshape(1, 2, 8)
    M = jnp.arange(-12, 12, dtype=jnp.float32).reshape(1, 2, 3, 4)
    params = module.init(jax.random.PRNGKey(0), (x, M), method=module.prepare)
    decay = math.sqrt(0.2)
    dt = np.float32(-math.log(decay))
    normalized = tuple(lf.rms_norm_unit(a, cfg.normalization_layer_epsilon) for a in (x, M))
    pass_outputs = []

    for flat in (False, True):
      with self.subTest(flat=flat):
        loop = lf.LoomParcaeLoop(cfg, replace(lc, loom_flat_m_carry=flat))
        batch_M = M.reshape(1, 2, -1) if flat else M
        carry, prepared = loop.apply(params, (x, batch_M), method=loop.prepare)
        np.testing.assert_array_equal(carry[0], jnp.zeros_like(x))
        np.testing.assert_array_equal(carry[1], jnp.zeros_like(batch_M))
        for rate in (prepared[0], prepared[2]):
          np.testing.assert_allclose(rate, decay, rtol=1e-7, atol=0)
        carry = loop.apply(params, carry, prepared, method=loop.inject)
        np.testing.assert_array_equal(carry[0], prepared[1])
        np.testing.assert_array_equal(carry[1].reshape(M.shape), prepared[3])
        for injected, norm in zip((prepared[1], prepared[3]), normalized):
          # Rounding the FP32 bias before softplus can move the analytic dt by one ulp.
          np.testing.assert_allclose(injected, dt * norm, rtol=2e-7, atol=0)
        outputs = [(carry[0], carry[1].reshape(M.shape))]
        for _ in range(2):
          carry = loop.apply(params, carry, prepared, method=loop.inject)
          outputs.append((carry[0], carry[1].reshape(M.shape)))
        pass_outputs.append(outputs)
        for actual, expected in zip(loop.apply(params, carry, method=loop.readout), carry):
          np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(jax.tree.leaves(pass_outputs[0]), jax.tree.leaves(pass_outputs[1])):
      np.testing.assert_array_equal(actual, expected)

  def test_parcae_two_full_remat_train_steps(self):
    overrides = [f"exp_name={PARCAE_EXP}", *SMALL_LOOP[1:], "loom_pallas=False",
                 "remat_policy=full", "record_training_health_metrics=True", "warmup_steps_fraction=0"]
    cfg = _init_cfg(self.tmp, overrides)
    key, _, _, mesh, model, _, tx = train.setup_mesh_and_model(cfg)
    state, _, _, _ = max_utils.setup_training_state(model, None, tx, cfg, key, mesh, None)
    batch = make_batch()
    args = model_args(batch)
    flat_cfg = _init_cfg(self.tmp, overrides + ["loom_flat_m_carry=True"])
    flat_model, _ = _make_model_and_mesh(flat_cfg)

    def loss(params):
      xent, _, _ = model.apply(params, *args, enable_dropout=False)
      return jnp.mean(xent)

    def logits(mod, params):
      return mod.apply(params, *args[:2], None, None, decoder_segment_ids=args[4], enable_dropout=False)

    step = jax.jit(lambda st, rng: train.train_step(model, cfg, None, st, batch, rng))
    losses = []
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      shapes = jax.eval_shape(lambda rng: model.init({"params": rng}, *args, enable_dropout=False), key)
      expected = jax.jit(lambda p: logits(model, p))(state.params)
      actual = jax.jit(lambda p: logits(flat_model, p))(state.params)
      np.testing.assert_array_equal(actual, expected)
      for index in range(2):
        if index == 1:
          # Initially zero static queries get updated before their gate biases receive gradients.
          grads = jax.jit(jax.grad(loss))(state.params)
        state, metrics = step(state, jax.random.PRNGKey(99 + index))
        scalars = metrics["scalar"]
        losses.append(float(scalars["learning/loss"]))
        for path in PARCAE_LEAVES:
          name = "/".join(path)
          for family in ("total_params", "raw_grads"):
            self.assertTrue(np.isfinite(scalars[f"{family}/decoder/parcae_loop/{name}"]))
    self.assertTrue(np.isfinite(losses).all())
    self.assertLess(losses[1], losses[0])
    self.assertEqual(int(state.step), 2)

    decoder = grads["params"]["decoder"]
    self.assertEqual(flatten_dict(decoder["parcae_loop"]).keys(), PARCAE_LEAVES)
    for path, grad in flatten_dict(decoder["parcae_loop"]).items():
      with self.subTest(path=path):
        values = np.asarray(nn.meta.unbox(grad))
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(np.any(values != 0))

    middle_grads = flatten_dict(decoder["middle_layers"])
    middle_shapes = flatten_dict(shapes["params"]["decoder"]["middle_layers"])
    pass_paths = [path for path, box in middle_shapes.items() if box.names[:2] == (None, "layers")]
    self.assertTrue(pass_paths)
    for path in pass_paths:
      with self.subTest(path=path):
        per_pass = np.asarray(nn.meta.unbox(middle_grads[path])).reshape(cfg.loom_loop_repeats, -1)
        self.assertTrue(np.isfinite(per_pass).all())
        self.assertTrue(np.all(np.any(per_pass != 0, axis=1)))

  def test_parcae_eight_device_fsdp(self):
    if jax.local_device_count() != 8:
      self.skipTest("Set --xla_force_host_platform_device_count=8 for the formal FSDP gate")
    cfg = _init_cfg(self.tmp, [f"exp_name={PARCAE_EXP}", "max_target_length=128",
                              "per_device_batch_size=1", "ici_fsdp_parallelism=8", "loom_pallas=False"])
    model, mesh = _make_model_and_mesh(cfg)
    args = model_args({k: jnp.repeat(v, 8, axis=0) for k, v in make_batch().items()})
    key = jax.random.PRNGKey(0)

    def init(rng):
      return model.init({"params": rng}, *args, enable_dropout=False)["params"]

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      shapes = jax.eval_shape(init, key)
      shardings = nn.logical_to_mesh_sharding(nn.get_partition_spec(shapes), mesh, cfg.logical_axis_rules)
      params = max_utils.unbox_logicallypartioned(jax.jit(init, out_shardings=shardings)(key))
    self.assertEqual(mesh.shape["fsdp"], 8)
    for name in ("B_x", "C_x"):
      array = params["decoder"]["parcae_loop"][name]
      self.assertEqual(array.addressable_shards[0].data.shape, (150, 1200))
    maxtext_utils.assert_params_sufficiently_sharded(
        params, mesh, cfg.sharding_tolerance, replicated_by_design=train.rank_up_replication_filter(cfg),
    )

  def test_fused_adapter_forward_and_gradients(self):
    self.check_fused_adapter(SMALL_LOOP, "none", 1.0)

  def test_write_value_normalization_fused_forward_and_gradients(self):
    self.check_fused_adapter([f"exp_name={WRITE_V_NORM_EXP}", *SMALL_LOOP[1:]], "full", None)

  def test_parcae_fused_forward_and_gradients(self):
    self.check_fused_adapter([f"exp_name={PARCAE_EXP}", *SMALL_LOOP[1:]], "full", None)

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

  def test_mudd_per_pass_parameter_budget_and_slots(self):
    cfg = _init_cfg(self.tmp, [
        f"exp_name={PER_PASS_MUDD_EXP}", "per_device_batch_size=1",
        "max_target_length=128", "loom_pallas=False",
    ])
    model, mesh = _make_model_and_mesh(cfg)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      shapes = jax.eval_shape(
          lambda key: model.init({"params": key}, *model_args(make_batch()), enable_dropout=False),
          jax.random.PRNGKey(0),
      )
    params = max_utils.unbox_logicallypartioned(shapes["params"])
    self.assertEqual(sum(leaf.size for leaf in jax.tree.leaves(params)), 431_994_894)
    decoder = params["decoder"]
    self.assertFalse(any(name.startswith("loop_boundary_") for name in decoder))
    wd = train.get_wd_tree(cfg, params)["decoder"]
    routers = [
        (f"prelude_layer_{i}", "vector_mudd", 1 + i, False) for i in range(5)
    ] + [
        (f"middle_layer_{i}", f"vector_mudd_pass_{p}", 6 + 8 * p + i, True)
        for p in range(3) for i in range(8)
    ] + [
        (f"coda_layer_{i}", "vector_mudd", 30 + i, False) for i in range(4)
    ] + [("last_layer", "vector_mudd", 34, False)]
    for layer, name, slots, learned_prenorm in routers:
      with self.subTest(layer=layer, name=name):
        route = decoder[layer][name]
        router = route["router"]
        self.assertEqual(router["dynamic_dense_conn1"]["kernel"].shape, (1200, 2 * slots))
        self.assertEqual(router["dynamic_dense_conn2"]["kernel"].shape, (2 * slots, 2, slots))
        self.assertEqual(router["dense_proj2.bias"].shape, (2, slots))
        self.assertEqual("pre_dense_proj1_norm" in router, learned_prenorm)
        self.assertEqual(wd[layer][name]["router"]["dense_proj2.bias"], 0.0)
        if learned_prenorm:
          self.assertEqual(wd[layer][name]["router"]["pre_dense_proj1_norm"]["scale"], 0.0)
        for norm in ("attn_postnorm", "ffn_residual_postnorm"):
          self.assertEqual(route[norm]["scale"].shape, (1200,))
          self.assertEqual(wd[layer][name][norm]["scale"], 0.0)

  def test_mudd_per_pass_trains_all_routes_and_slots(self):
    cfg = _init_cfg(self.tmp, [
        f"exp_name={PER_PASS_MUDD_EXP}", *SMALL_LOOP[1:], "loom_pallas=False",
        "remat_policy=full", "record_training_health_metrics=True", "warmup_steps_fraction=0",
    ])
    key, _, _, mesh, model, _, tx = train.setup_mesh_and_model(cfg)
    state, _, _, _ = max_utils.setup_training_state(model, None, tx, cfg, key, mesh, None)
    batch = make_batch()

    def loss(params):
      xent, _, _ = model.apply(params, *model_args(batch), enable_dropout=False)
      return jnp.mean(xent)

    step = jax.jit(lambda st, rng: train.train_step(model, cfg, None, st, batch, rng))
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      state, first = step(state, jax.random.PRNGKey(10))
      state, second = step(state, jax.random.PRNGKey(11))
      grads = jax.jit(jax.grad(loss))(state.params)
    losses = [float(metrics["scalar"]["learning/loss"]) for metrics in (first, second)]
    self.assertTrue(np.isfinite(losses).all())
    self.assertLess(losses[1], losses[0])

    decoder = max_utils.unbox_logicallypartioned(grads)["params"]["decoder"]
    for layer in range(2):
      for pass_idx in range(3):
        route = decoder[f"middle_layer_{layer}"][f"vector_mudd_pass_{pass_idx}"]
        for path, grad in flatten_dict(route).items():
          with self.subTest(layer=layer, pass_idx=pass_idx, path=path):
            values = np.asarray(grad)
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(np.any(values != 0))
        self.assertTrue(np.any(np.asarray(route["router"]["dynamic_dense_conn2"]["kernel"]) != 0,
                               axis=(0, 1)).all())

  def test_mudd_per_pass_fused_forward_and_gradients(self):
    self.check_fused_adapter([f"exp_name={PER_PASS_MUDD_EXP}", *SMALL_LOOP[1:]], "full", None)

  def test_e3_budget(self):
    cfg = _init_cfg(self.tmp, ["exp_name=LoomFormerMediumSerialLinearWriteVNormE3",
                               "per_device_batch_size=1", "max_target_length=128"])
    self.assertTrue(cfg.loom_x_dynamic_rw and cfg.loom_serial_linear and cfg.loom_ffn_write_v_norm)
    self.assertFalse(cfg.loom_vector_mudd)
    self.assertIsNone(cfg.loom_embed_write_divisor)
    model, mesh = _make_model_and_mesh(cfg)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      tree = jax.eval_shape(lambda k: model.init({"params": k}, *model_args(make_batch()),
                                                 enable_dropout=False), jax.random.PRNGKey(0))
    params = max_utils.unbox_logicallypartioned(tree["params"])
    self.assertEqual(sum(p.size for p in jax.tree.leaves(params)), 432_219_028)
    for group, count in (("layers", 17), ("last_layer", 1)):
      for name in ("x_address_attn", "x_address_ffn"):
        self.assertEqual(params["decoder"][group][name]["kernel"].size, count * 75 * 32)

  def test_e3_nonzero_reference(self):
    cfg = SimpleNamespace(num_query_heads=3, head_dim=5, weight_dtype=jnp.float32, normalization_layer_epsilon=1e-6)
    x, v = jax.random.normal(jax.random.PRNGKey(0), (2, 2, 4, 15))
    w = jax.random.normal(jax.random.PRNGKey(1), (5, 6)) * .1
    u, dk = lf.LoomXAddress(cfg).apply({"params": {"kernel": w}}, x)
    slots, values = np.asarray(x).reshape(2, 4, 3, 5), np.asarray(v).reshape(2, 4, 3, 5)
    unit = slots / np.sqrt(np.mean(slots**2, axis=(-2, -1), keepdims=True) + 1e-6)
    q, k = np.split(unit @ np.asarray(w), 2, axis=-1)
    np.testing.assert_allclose(u.reshape(slots.shape), (np.eye(3) + q) @ slots, atol=2e-6)
    out = x + v + lf.x_write_correction(dk, v)
    np.testing.assert_allclose(out.reshape(slots.shape), slots + (np.eye(3) + k.swapaxes(-1, -2)) @ values, atol=2e-6)

  def test_e5_budget(self):
    cfg = _init_cfg(self.tmp, ["exp_name=LoomFormerMediumSerialLinearWriteVNormE5",
                               "per_device_batch_size=1", "max_target_length=128"])
    self.assertTrue(cfg.loom_serial_linear and cfg.loom_ffn_write_v_norm and cfg.scan_layers)
    self.assertTrue(cfg.record_training_health_metrics and cfg.sa_use_fused_bwd_kernel)
    self.assertFalse(cfg.record_internal_nn_metrics or cfg.loom_x_dynamic_rw or cfg.loom_x_local_o or cfg.loom_vector_mudd)
    self.assertEqual((cfg.mlp_dim, cfg.loom_last_ffn_x_dim, cfg.loom_x_global_rank, cfg.tensorboard_gcs_rotate_period,
                      cfg.checkpoint_period, cfg.learning_rate_schedule_steps), (3108, 3904, 32, 500, 200, 13500))
    model, mesh = _make_model_and_mesh(cfg)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      tree = jax.eval_shape(lambda k: model.init({"params": k}, *model_args(make_batch()),
                                                 enable_dropout=False), jax.random.PRNGKey(0))
    params = max_utils.unbox_logicallypartioned(tree["params"])
    self.assertEqual(sum(p.size for p in jax.tree.leaves(params)), 432_290_164)
    for group, count in (("layers", 17), ("last_layer", 1)):
      for name in ("x_global_attn", "x_global_ffn"):
        self.assertEqual(sum(p.size for p in jax.tree.leaves(params["decoder"][group][name])), count * 225_376)
        for projection in ("down", "read", "write", "gates"):
          leaf = tree["params"]["decoder"][group][name][projection]
          self.assertEqual(leaf.names[0], "embed")

  def test_e5_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE5", *SMALL_UNSHARED_MUDD[1:]], "full", None)

  def test_e5_nonzero_reference(self):
    cfg = SimpleNamespace(num_query_heads=3, head_dim=5, weight_dtype=jnp.float32, normalization_layer_epsilon=1e-6)
    module = lf.LoomXGlobalPorts(cfg, lf.LoomConfig(loom_x_global_rank=4))
    x, v = jax.random.normal(jax.random.PRNGKey(0), (2, 2, 4, 15))
    w = max_utils.unbox_logicallypartioned(module.init(jax.random.PRNGKey(1), x)["params"])
    w["gates"] = jax.random.normal(jax.random.PRNGKey(2), w["gates"].shape) * .3
    u, ports = module.apply({"params": w}, x)
    def norm(a, eps=1e-6):
      return a / np.sqrt(np.mean(a*a, axis=-1, keepdims=True) + eps)
    w = jax.tree.map(np.asarray, w)
    h = norm(np.asarray(x))
    hr, hw = np.split(np.asarray(nn.gelu(h @ w["down"])), 2, axis=-1)
    rg, sg, wg = np.split(1 / (1 + np.exp(-(h @ w["gates"] + w["bias"]))), 3, axis=-1)
    reads, writes = [], []
    for i, static in enumerate(("main_static", "local_static")):
      idx = slice(i*3, i*3+3)
      q = (hr @ w["read"][:, i*9:i*9+9]).reshape(2,4,3,3)
      k = (hw @ w["write"][:, i*9:i*9+9]).reshape(2,4,3,3)
      addr = 1.1/.99 * sg[..., idx, None] * w[static] + .1 * rg[..., idx, None] * norm(q, 1e-4)
      reads.append(addr @ np.asarray(x).reshape(2,4,3,5))
      value = np.asarray(v).reshape(2,4,3,5) if i == 0 else reads[1]
      writes.append((wg[..., idx, None] * norm(k, 1e-4)).swapaxes(-1,-2) @ norm(value))
    np.testing.assert_allclose(u, reads[0].reshape(x.shape), atol=2e-6)
    np.testing.assert_allclose(ports[1], reads[1], atol=2e-6)
    np.testing.assert_allclose(lf.x_global_correction(ports, v), .05 * sum(writes).reshape(x.shape), atol=1e-7)

  def test_e5_identity_and_learning(self):
    cfg = SimpleNamespace(num_query_heads=16, head_dim=75, weight_dtype=jnp.float32, normalization_layer_epsilon=1e-6)
    module = lf.LoomXGlobalPorts(cfg, lf.LoomConfig(loom_x_global_rank=32))
    x, v, target = jax.random.normal(jax.random.PRNGKey(3), (3, 2, 8, 1200))
    x, v = (x * .01).astype(jnp.bfloat16), (v * .01).astype(jnp.bfloat16)
    p = max_utils.unbox_logicallypartioned(module.init(jax.random.PRNGKey(4), x)["params"])
    np.testing.assert_array_equal(p["main_static"], np.eye(16))
    np.testing.assert_allclose(jax.nn.sigmoid(p["bias"]), np.repeat([.05,.9,.1],32), atol=1e-6)
    def loss(w, a, b):
      u, ports = module.apply({"params": w}, a)
      correction = lf.x_global_correction(ports, b)
      self.assertEqual((u.dtype, correction.dtype), (jnp.bfloat16, jnp.bfloat16))
      return jnp.sum((u + correction).astype(jnp.float32) * target)
    grads, gx, gv = jax.grad(loss, argnums=(0,1,2))(p, x, v)
    for g in [*grads.values(), gx, gv, *jnp.split(grads["gates"], 6, axis=-1)]:
      self.assertTrue(jnp.all(jnp.isfinite(g)) and jnp.any(g != 0))
    u, ports = module.apply({"params": dict(p, read=p["read"]*0, write=p["write"]*0)}, x)
    np.testing.assert_allclose(u.astype(jnp.float32), x.astype(jnp.float32), rtol=.01)
    np.testing.assert_array_equal(lf.x_global_correction(ports, v), 0)

  def test_e6b_budget(self):
    self._check_fixed_budget(False)

  def test_e7_budget(self):
    for suffix in ("", "Scale0p01", "Scale0p1"):
      self._check_fixed_budget(True, suffix)

  def test_e7_scale_initialization(self):
    x = jax.random.normal(jax.random.PRNGKey(3), (1, 4, 1200))
    for suffix, scale in (("", .001), ("Scale0p01", .01), ("Scale0p1", .1)):
      cfg = _init_cfg(self.tmp, ["exp_name=LoomFormerMediumSerialLinearWriteVNormE7" + suffix,
                                 "per_device_batch_size=1", "max_target_length=128"])
      module = lf.LoomXGlobalPorts(cfg, lf.LoomConfig.from_config(cfg))
      params = max_utils.unbox_logicallypartioned(module.init(jax.random.PRNGKey(4), x)["params"])
      if not suffix:
        baseline = params
      self.assertEqual(params.keys(), baseline.keys())
      for name, param in params.items():
        expected = jnp.full((16,), scale, dtype=param.dtype) if name in ("q_scale", "k_scale") else baseline[name]
        np.testing.assert_array_equal(param, expected)
      _, stats = module.apply({"params": params}, x, mutable=["intermediates"])
      np.testing.assert_allclose(stats["intermediates"]["gain_rms"][0], [.5 * scale] * 2, rtol=.01)

  def _check_fixed_budget(self, learned, suffix=""):
    cfg = _init_cfg(self.tmp, ["exp_name=LoomFormerMediumSerialLinearWriteVNorm" + ("E7" if learned else "E6b") + suffix,
                               "per_device_batch_size=1", "max_target_length=128"])
    self.assertTrue(cfg.loom_x_fixed_identity)
    self.assertEqual(cfg.loom_x_learned_scale, learned)
    self.assertTrue(cfg.loom_serial_linear and cfg.loom_ffn_write_v_norm and cfg.scan_layers)
    self.assertTrue(cfg.record_training_health_metrics and cfg.sa_use_fused_bwd_kernel)
    self.assertFalse(cfg.record_internal_nn_metrics or cfg.loom_x_dynamic_rw or cfg.loom_x_local_o or cfg.loom_vector_mudd)
    self.assertEqual((cfg.mlp_dim, cfg.loom_last_ffn_x_dim, cfg.loom_x_global_rank, cfg.tensorboard_gcs_rotate_period,
                      cfg.checkpoint_period, cfg.learning_rate_schedule_steps), (3120, 3904, 32, 500, 200, 13500))
    model, mesh = _make_model_and_mesh(cfg)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      tree = jax.eval_shape(lambda k: model.init({"params": k}, *model_args(make_batch()),
                                                 enable_dropout=False), jax.random.PRNGKey(0))
    params = max_utils.unbox_logicallypartioned(tree["params"])
    self.assertEqual(sum(p.size for p in jax.tree.leaves(params)), 432_323_572 + (1152 if learned else 0))
    for group, count in (("layers", 17), ("last_layer", 1)):
      for name in ("x_global_attn", "x_global_ffn"):
        self.assertEqual(sum(p.size for p in jax.tree.leaves(params["decoder"][group][name])), count * (205_936 if learned else 205_904))
        for projection in ("down", "read", "write", "gates"):
          leaf = tree["params"]["decoder"][group][name][projection]
          self.assertEqual(leaf.names[0], "embed")

  def test_e7_pre_static_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE7PreStatic", *SMALL_UNSHARED_MUDD[1:]],
                             "full", None)

  def test_e7_pre_static_fsdp(self):
    self.check_control_fsdp("E7PreStatic")

  def test_e7_pre_static_ports(self):
    cfg = SimpleNamespace(num_query_heads=4, head_dim=5, weight_dtype=jnp.float32, normalization_layer_epsilon=1e-6)
    lc = lf.LoomConfig(loom_x_global_rank=4, loom_x_fixed_identity=True, loom_x_learned_scale=True,
                       loom_x_attn_norm="pre")
    base = lf.LoomXGlobalPorts(cfg, lc)
    trial = lf.LoomXGlobalPorts(cfg, replace(lc, loom_x_attn_static_delta=True))
    x, v = jax.random.normal(jax.random.PRNGKey(5), (2, 1, 3, 20))
    def init(mod):
      return max_utils.unbox_logicallypartioned(mod.init(jax.random.PRNGKey(6), x)["params"])
    p0, p = init(base), init(trial)
    self.assertEqual(p.keys() - p0.keys(), {"q_static_delta", "k_static_delta"})
    for k in p0:
      np.testing.assert_array_equal(p0[k], p[k])
    def run(mod, params):
      c, ports = mod.apply({"params": params}, x)
      return c, lf.x_fixed_identity_update(ports, v)
    c0, w0 = run(base, p0)
    c, w = run(trial, p)
    np.testing.assert_array_equal(c, c0)
    np.testing.assert_array_equal(w, w0)
    grads = jax.grad(lambda params: sum(jnp.sum(y ** 2) for y in run(trial, params)))(p)
    for k in ("q_static_delta", "k_static_delta"):
      np.testing.assert_array_equal(p[k], 0.)
      self.assertTrue(jnp.isfinite(grads[k]).all() and jnp.any(grads[k] != 0))
    dq, dk = jax.random.normal(jax.random.PRNGKey(7), (2, 4, 4)) * .2
    c1, w1 = run(trial, dict(p, q_static_delta=dq, k_static_delta=dk))
    h = lf.rms_norm_unit(x, 1e-6).reshape(1, 3, 4, 5)
    np.testing.assert_allclose(c1 - c0, (dq @ h).reshape(x.shape), atol=1e-6)
    np.testing.assert_allclose(w1 - w0, (dk.T @ v.reshape(h.shape)).reshape(v.shape), atol=1e-6)

  def test_e7_pre_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE7Pre", *SMALL_UNSHARED_MUDD[1:]],
                             "full", None)

  def test_e8_post_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE8Post", *SMALL_UNSHARED_MUDD[1:],
                              "loom_x_control_heads=2"], "full", None)

  def test_crossed_attention_norm(self):
    ref = "LoomFormerMediumSerialLinearWriteVNorm"
    cfg = SimpleNamespace(num_query_heads=4, head_dim=5, weight_dtype=jnp.float32, normalization_layer_epsilon=1e-6)
    x = jax.random.normal(jax.random.PRNGKey(7), (1, 4, 20)) * 3
    for direct, suffix in [(0, "E7Pre"), (2, "E8Post")]:
      c = _init_cfg(self.tmp, ["exp_name=" + ref + suffix, "max_target_length=128", "per_device_batch_size=1"])
      self.assertEqual((c.steps, c.learning_rate_schedule_steps, c.loom_x_control_heads), (3000, 13500, 4 if direct else 0))
      lc = replace(lf.LoomConfig.from_config(c), loom_x_control_heads=direct)
      self.assertEqual(lc.pre_norm_attn_read, not direct)
      for ffn in (False, True):
        mod = lf.LoomXGlobalPorts(cfg, lc, control_heads=0 if ffn else direct, is_ffn=ffn)
        variables = mod.init(jax.random.PRNGKey(10), x)
        main, (keys, local) = mod.apply(variables, x)
        main2, (keys2, local2) = mod.apply(variables, x * 2)
        ratio = 2 if ffn or direct else 1
        for actual, expected in ((main2, main * ratio), (local2, local * ratio), (keys2, keys)):
          np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

  def test_e9_ffn_ablation_fused(self):
    for arm in ("E9V", "E9M", "E9Post", "E9NoLocal"):
      with self.subTest(arm=arm):
        self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNorm" + arm,
                                  *SMALL_UNSHARED_MUDD[1:], "loom_x_control_heads=2"], "full", None)

  def test_e9_ffn_ablation_fsdp(self):
    for arm in ("E9V", "E9M", "E9Post", "E9NoLocal"):
      with self.subTest(arm=arm):
        self.check_control_fsdp(arm)

  def test_e9_attention_fused(self):
    for arm in ("E9ANoLocal", "E9ASerial", "E9ABoth", "E9APre"):
      with self.subTest(arm=arm):
        self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNorm" + arm,
                                  *SMALL_UNSHARED_MUDD[1:], "loom_x_control_heads=2"], "full", None)

  def test_e9_attention_fsdp(self):
    for arm in ("E9ANoLocal", "E9ASerial", "E9ABoth", "E9APre"):
      with self.subTest(arm=arm):
        self.check_control_fsdp(arm)

  def test_e9d_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE9d", *SMALL_UNSHARED_MUDD[1:],
                              "loom_x_control_heads=2"], "full", None)

  def test_e9d_fsdp(self):
    self.check_control_fsdp("E9d")

  def test_e9_selected(self):
    name = "LoomFormerMediumSerialLinearWriteVNormE9"
    def config(suffix):
      return _init_cfg(self.tmp, ["exp_name=" + name + suffix, "max_target_length=128",
                                  "per_device_batch_size=1", "loom_pallas=False"])
    parent = config("M")
    selected = config("Selected")
    self.assertEqual((parent.steps, selected.steps, selected.learning_rate_schedule_steps), (3000, 13500, 13500))
    self.assertEqual((selected.mlp_dim, selected.loom_last_ffn_x_dim), (3348, 4127))
    lc = lf.LoomConfig.from_config(selected)
    self.assertEqual(lc, lf.LoomConfig.from_config(parent))
    self.assertTrue(lc.loom_compressed_ports and lc.loom_ffn_serial_keys and lc.loom_ffn_serial_value)
    self.assertFalse(lc.loom_ffn_post_read)
    self.assertEqual(lc.loom_ffn_x_router, "linear_c")
    self.check_fused_adapter(["exp_name=" + name + "Selected", *SMALL_UNSHARED_MUDD[1:],
                              "loom_x_control_heads=2"], "full", None)

  def test_e9_selected_fsdp(self):
    self.check_control_fsdp("E9Selected")

  def test_e9c_select_fused(self):
    for arm in ("E9c", "E9cRank", "E9cGate", "E9cFull"):
      with self.subTest(arm=arm):
        self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNorm" + arm,
                                  *SMALL_UNSHARED_MUDD[1:], "loom_x_control_heads=2"], "full", None)

  def test_e9c_select_fsdp(self):
    for arm in ("E9c", "E9cRank", "E9cGate", "E9cFull"):
      with self.subTest(arm=arm):
        self.check_control_fsdp(arm)

  def test_e9b_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE9b", *SMALL_UNSHARED_MUDD[1:],
                              "loom_x_control_heads=2"], "full", None)

  def test_e9b_fsdp(self):
    self.check_control_fsdp("E9b")

  def test_e9b_parent_parameters(self):
    # Equalize widths for this test only. Require exact initialized values from the respective parents.
    def init(suffix):
      overrides = ["exp_name=LoomFormerMediumSerialLinearWriteVNorm" + suffix, *SMALL_UNSHARED_MUDD[1:],
                   "loom_pallas=False"]
      if suffix != "E7":
        overrides.append("loom_x_control_heads=2")
      cfg = _init_cfg(self.tmp, overrides)
      model, mesh = _make_model_and_mesh(cfg)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        tree = model.init({"params": jax.random.PRNGKey(1)}, *model_args(make_batch()), enable_dropout=False)
      return max_utils.unbox_logicallypartioned(tree["params"])["decoder"]

    e7, e9, hybrid = (init(s) for s in ("E7", "E9", "E9b"))
    for group in ("layers", "last_layer"):
      expected = {k: v for k, v in e7[group].items() if k not in ("ln_1", "x_global_attn", "loom_mha")}
      expected.update({k: e9[group][k] for k in ("x_global_attn", "loom_mha")})
      actual = flatten_dict(hybrid[group])
      self.assertEqual(set(actual), set(flatten_dict(expected)))
      for path, ref in flatten_dict(expected).items():
        np.testing.assert_array_equal(actual[path], ref, err_msg="/".join(path))

  def test_e9_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE9", *SMALL_UNSHARED_MUDD[1:],
                              "loom_x_control_heads=2"], "full", None)

  def test_e9_fsdp(self):
    self.check_control_fsdp("E9")

  def test_e9_ports(self):
    cfg = SimpleNamespace(num_query_heads=3, head_dim=5, weight_dtype=jnp.float32, normalization_layer_epsilon=1e-6)
    lc = lf.LoomConfig(loom_d_k=6, loom_x_control_heads=2, loom_compressed_ports=True,
                       loom_x_fixed_identity=True, loom_x_learned_scale=True)
    x, v = jax.random.normal(jax.random.PRNGKey(7), (2, 2, 4, 15))

    def norm(a, eps=1e-4):
      return a / np.sqrt(np.mean(a*a, axis=-1, keepdims=True) + eps)

    def sigmoid(a):
      return 1 / (1 + np.exp(-a))

    slots = norm(np.asarray(x), 1e-6).reshape(2, 4, 3, 5)
    for ffn in (False, True):
      mod = lf.LoomCompressedPorts(cfg, lc, is_ffn=ffn)
      w = max_utils.unbox_logicallypartioned(mod.init(jax.random.PRNGKey(1), x)["params"])
      np.testing.assert_allclose(w["control_static"] @ w["control_static"].T, np.eye(2), atol=1e-6)
      np.testing.assert_array_equal(w["mix"].reshape(10, 10), np.eye(10))
      np.testing.assert_array_equal(w["read"][:, 6:], 0)
      np.testing.assert_array_equal(w["router"][:, 36 if ffn else 27:], 0)
      _, stats = mod.apply({"params": w}, x, mutable=["intermediates"])
      np.testing.assert_allclose(stats["intermediates"]["gain_rms"][0], .0005, rtol=.01)
      # Exercise the nonidentity mixer, nonconstant gates and independent signed scales.
      for i, name in enumerate(("mix", "read", "router", "control_scale", "k_scale", "q_scale")):
        if name in w:
          w[name] = jax.random.normal(jax.random.PRNGKey(i+30), w[name].shape) * .3
      y, (k, aux) = mod.apply({"params": w}, x)
      w = jax.tree.map(np.asarray, w)
      r = slots.reshape(x.shape) @ w["read"]
      qc = w["control_static"] + sigmoid(r[..., 6:])[..., None] * norm(r[..., :6].reshape(2,4,2,3)) * w["control_scale"]
      c = (qc @ slots).reshape(2,4,10) @ w["mix"].reshape(10, 10)
      p = c @ w["router"]
      mat = norm(p[..., :18 if ffn else 27].reshape(2,4,-1,3))
      logits = p[..., 36 if ffn else 27:] + w["router_bias"]
      g = sigmoid(logits)[..., None]
      if ffn:
        qx = np.eye(3) + g[..., :3, :] * mat[..., :3, :] * w["q_scale"]
        np.testing.assert_allclose(y, (qx @ slots).reshape(x.shape), atol=3e-6)
        np.testing.assert_allclose(k, np.eye(3) + g[..., 3:6, :] * mat[..., 3:, :] * w["k_scale"], atol=3e-6)
        np.testing.assert_allclose(aux[0], logits[..., 6:], atol=3e-6)
        np.testing.assert_allclose(aux[1], p[..., 18:36].reshape(2,4,3,6), atol=3e-6)
      else:
        np.testing.assert_allclose(y, c, atol=3e-6)
        gk, gl, gs, gw = np.split(g, 4, axis=-2)
        km, ql, kl = np.split(mat, 3, axis=-2)
        local = (1.1/.99 * gs * w["local_static"] + .1 * gl * ql) @ slots
        update = (np.eye(3) + gk * km * w["k_scale"]).swapaxes(-1,-2) @ np.asarray(v).reshape(slots.shape)
        update += .05 * (gw * kl).swapaxes(-1,-2) @ norm(local, 1e-6)
        np.testing.assert_allclose(lf.x_fixed_identity_update((k, aux), v), update.reshape(v.shape), atol=3e-6)

  def test_e8_eight_device_fsdp(self):
    self.check_control_fsdp("E8")

  def test_ablation_eight_device_fsdp(self):
    for suffix in ("E7Pre", "E8Post"):
      self.check_control_fsdp(suffix)

  def check_control_fsdp(self, suffix):
    if jax.local_device_count() != 8:
      self.skipTest("Set --xla_force_host_platform_device_count=8 for the formal FSDP gate")
    cfg = _init_cfg(self.tmp, ["exp_name=LoomFormerMediumSerialLinearWriteVNorm" + suffix, "max_target_length=128",
                              "per_device_batch_size=1", "ici_fsdp_parallelism=8", "loom_pallas=False"])
    model, mesh = _make_model_and_mesh(cfg)
    args = model_args({k: jnp.repeat(v, 8, axis=0) for k, v in make_batch().items()})
    key = jax.random.PRNGKey(0)

    def init(rng):
      return model.init({"params": rng}, *args, enable_dropout=False)["params"]

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      shapes = jax.eval_shape(init, key)
      shardings = nn.logical_to_mesh_sharding(nn.get_partition_spec(shapes), mesh, cfg.logical_axis_rules)
      params = max_utils.unbox_logicallypartioned(jax.jit(init, out_shardings=shardings)(key))
    self.assertEqual(mesh.shape["fsdp"], 8)
    if cfg.loom_x_control_heads:
      for name in ("W_q", "W_k"):
        array = params["decoder"]["layers"]["loom_mha"][name]["kernel"]
        self.assertEqual(array.addressable_shards[0].data.shape, (300, 17, 2, 18))
    attn = {"E9ANoLocal": (432325572, "control"), "E9ASerial": (432327268, "updated"),
            "E9ABoth": (432325396, "updated"), "E9APre": (432325396, "input")}
    if suffix in attn:
      count, source = attn[suffix]
      self.assertEqual(sum(p.size for p in jax.tree.leaves(params)), count)
      self.assertEqual((cfg.steps, cfg.learning_rate_schedule_steps), (3000, 13500))
      self.assertTrue(cfg.loom_ffn_serial_keys and cfg.loom_ffn_serial_value)
      self.assertEqual(cfg.loom_attn_write_source, source)
      self.assertEqual(cfg.loom_attn_drop_x_local, suffix != "E9ASerial")
      for group in ("layers", "last_layer"):
        layer = params["decoder"][group]
        ports = layer["x_global_attn"]
        self.assertEqual("local_static" in ports, suffix == "E9ASerial")
        self.assertEqual(ports["router"].shape[-1], 832 if suffix == "E9ASerial" else 272)
        self.assertIn("mix", ports)
        self.assertIn("read_o", layer["loom_mha"])
        self.assertEqual("m_write" in layer["loom_mha"], source == "control" and group == "layers")
        for name in ("attn_ln_m", "attn_W_w1", "attn_m_write"):
          self.assertEqual(name in layer, source != "control" and group == "layers")
        self.assertEqual(layer["x_global_ffn"]["router"].shape[-1], 544)
        self.assertEqual("ffn_m_write" in layer, group == "layers")
    selected = {"E9c": 432327444, "E9cRank": 432327156, "E9cGate": 432327156, "E9cFull": 432325644, "E9d": 432327156}
    if suffix in selected:
      self.assertEqual(sum(p.size for p in jax.tree.leaves(params)), selected[suffix])
      self.assertEqual((cfg.steps, cfg.learning_rate_schedule_steps), (3000, 13500))
      self.assertTrue(cfg.loom_ffn_serial_keys)
      self.assertEqual(cfg.loom_ffn_serial_value, suffix == "E9d")
      for group in ("layers", "last_layer"):
        layer = params["decoder"][group]
        self.assertIn("mix", layer["x_global_attn"])
        self.assertNotIn("ln_2", layer)
        for key in ("ln_m", "ffn_m", "ffn_W_w1", "ffn_m_write"):
          self.assertEqual(key in layer, group == "layers")
        port = layer["x_global_ffn"]
        self.assertNotIn("local_static", port)
        self.assertEqual("mix" in port, suffix != "E9cFull")
        if suffix == "E9c":
          self.assertEqual(port["router"].shape[-1], 544)
        else:
          self.assertEqual(port["down"].shape[0], 1200 if suffix == "E9cFull" else 300)
          self.assertEqual(port["gates"].shape[0], 300 if suffix == "E9cRank" else 1200)
          self.assertEqual(port["up_q"].shape[0], 32)
          self.assertEqual(port["up_k"].shape[0], 32)
    budgets = {"E9V": 432324916, "E9M": 432327444, "E9Selected": 432327444,
               "E9Post": 432327444, "E9NoLocal": 432325644}
    if suffix in budgets:
      self.assertEqual(sum(p.size for p in jax.tree.leaves(params)), budgets[suffix])
      self.assertEqual((cfg.steps, cfg.learning_rate_schedule_steps), (13500 if suffix == "E9Selected" else 3000, 13500))
      for group in ("layers", "last_layer"):
        layer = params["decoder"][group]
        self.assertIn("mix", layer["x_global_attn"])
        self.assertEqual("ln_2" in layer, suffix in ("E9Post", "E9NoLocal"))
        for key in ("ln_m", "ffn_m"):
          self.assertEqual(key in layer, group == "layers")
        for key in ("ffn_W_w1", "ffn_m_write"):
          self.assertEqual(key in layer, group == "layers" and suffix != "E9V")
        port = layer["x_global_ffn"]
        self.assertNotIn("local_static", port)
        if suffix == "E9NoLocal":
          self.assertEqual(port["read"].shape[-1], 256)
          self.assertEqual(port["gates"].shape[-1], 32)
        else:
          self.assertEqual(port["router"].shape[-1], 1072 if group == "layers" and suffix == "E9V" else 544)
    if suffix == "E9b":
      self.assertEqual((cfg.mlp_dim, cfg.loom_last_ffn_x_dim, cfg.loom_x_global_rank), (3384, 4154, 32))
      total = sum(p.size for p in jax.tree.leaves(params))
      self.assertEqual(total, 432_327_228)
      self.assertLess(abs(total - 432_326_116), 3 * cfg.emb_dim // 2)
      for group in ("layers", "last_layer"):
        layer = params["decoder"][group]
        self.assertIn("mix", layer["x_global_attn"])
        self.assertIn("local_static", layer["x_global_ffn"])
        self.assertIn("ln_2", layer)
        for key in ("ln_m", "ffn_W_w1", "ffn_m_write", "ffn_m"):
          self.assertEqual(key in layer, group == "layers")
    if suffix == "E9":
      self.assertEqual((cfg.mlp_dim, cfg.loom_last_ffn_x_dim), (3427, 4204))
      total = sum(p.size for p in jax.tree.leaves(params))
      self.assertEqual(total, 432_326_116)
      self.assertLess(abs(total - 432_324_724), 3 * cfg.emb_dim // 2)
      for group in ("layers", "last_layer"):
        layer = params["decoder"][group]
        self.assertFalse(set(layer).intersection(("ln_1", "ln_2", "ln_m", "ffn_W_w1", "ffn_m_write")))
        self.assertEqual("ffn_m" in layer, group == "layers")
        self.assertNotIn("local_static", layer["x_global_ffn"])
        for port in ("x_global_attn", "x_global_ffn"):
          self.assertEqual(layer[port]["read"].shape[-1], 68)
          self.assertEqual(layer[port]["mix"].addressable_shards[0].data.shape, (150, 17, 75) if group == "layers" else (150, 75))
          width = 832 if port == "x_global_attn" else (1072 if group == "layers" else 544)
          self.assertEqual(layer[port]["router"].shape[-1], width)
    if suffix == "E7PreStatic":
      self.assertEqual(sum(p.size for p in jax.tree.leaves(params)), 432_303_124 + 18 * 512)
      for group in ("layers", "last_layer"):
        layer = params["decoder"][group]
        for name in ("q_static_delta", "k_static_delta"):
          self.assertNotIn(name, layer["x_global_ffn"])
          self.assertEqual(layer["x_global_attn"][name].shape, (16, 17, 16) if group == "layers" else (16, 16))
    if suffix in ("E7Pre", "E8Post"):
      expected = 432_324_724 - 1200 * 18 if suffix == "E7Pre" else 411_019_260 + 300 * 18
      self.assertEqual(sum(p.size for p in jax.tree.leaves(params)), expected)
    maxtext_utils.assert_params_sufficiently_sharded(
        params, mesh, cfg.sharding_tolerance, replicated_by_design=train.rank_up_replication_filter(cfg),
    )

  def test_e8_budget(self):
    def shapes(suffix):
      cfg = _init_cfg(self.tmp, ["exp_name=LoomFormerMediumSerialLinearWriteVNorm" + suffix,
                                 "per_device_batch_size=1", "max_target_length=128"])
      self.assertEqual((cfg.mlp_dim, cfg.loom_last_ffn_x_dim, cfg.loom_x_scale_init), (3120, 3904, .001))
      model, mesh = _make_model_and_mesh(cfg)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        tree = jax.eval_shape(lambda k: model.init({"params": k}, *model_args(make_batch()),
                                                  enable_dropout=False), jax.random.PRNGKey(0))
      return max_utils.unbox_logicallypartioned(tree["params"])
    ref, params = shapes("E7"), shapes("E8")
    self.assertEqual(sum(p.size for p in jax.tree.leaves(params)), 411_019_260)
    for group in ("layers", "last_layer"):
      layer = params["decoder"][group]
      self.assertNotIn("ln_1", layer)
      for name, sub in layer.items():
        if name not in ("loom_mha", "x_global_attn"):
          self.assertEqual(jax.tree.map(lambda x: x.shape, sub),
                           jax.tree.map(lambda x: x.shape, ref["decoder"][group][name]))
      mha = layer["loom_mha"]
      self.assertNotIn("W_r1", mha)
      self.assertNotIn("W_w1", mha)
      self.assertEqual(layer["x_global_attn"]["control_static"].shape, (4, 17, 16) if group == "layers" else (4, 16))
      for path, leaf in flatten_dict(mha).items():
        if path[-1] == "kernel" and path[0] != "W_o":
          self.assertEqual(leaf.shape[0], 300, path)

  def test_e8_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE8", *SMALL_UNSHARED_MUDD[1:],
                              "loom_x_control_heads=2"], "full", None)

  def test_e8_identity_and_learning(self):
    cfg = SimpleNamespace(num_query_heads=16, head_dim=75, weight_dtype=jnp.float32, normalization_layer_epsilon=1e-6)
    lc = lf.LoomConfig(loom_x_global_rank=32, loom_x_fixed_identity=True, loom_x_learned_scale=True, loom_x_control_heads=4)
    mod = lf.LoomXGlobalPorts(cfg, lc, control_heads=4)
    x, v = jax.random.normal(jax.random.PRNGKey(12), (2, 1, 4, 1200), dtype=jnp.bfloat16)
    w = max_utils.unbox_logicallypartioned(mod.init(jax.random.PRNGKey(10), x)["params"])
    np.testing.assert_allclose(w["control_static"] @ w["control_static"].T, np.eye(4), atol=1e-6)
    (c, ports), stats = mod.apply({"params": w}, x, mutable=["intermediates"])
    self.assertEqual(c.shape, (1, 4, 300))
    np.testing.assert_allclose(stats["intermediates"]["gain_rms"][0], [.0005, .0005], rtol=.01)
    def loss(p):
      ctrl, writes = mod.apply({"params": p}, x)
      return jnp.sum(ctrl.astype(jnp.float32)) + jnp.sum(lf.x_fixed_identity_update(writes, v).astype(jnp.float32))
    for name, grad in jax.grad(loss)(w).items():
      self.assertTrue(jnp.isfinite(grad).all() and jnp.any(grad != 0), name)

  def test_e8_nonzero_reference(self):
    cfg = SimpleNamespace(num_query_heads=3, head_dim=5, weight_dtype=jnp.float32, normalization_layer_epsilon=1e-6)
    lc = lf.LoomConfig(loom_x_global_rank=4, loom_x_fixed_identity=True, loom_x_learned_scale=True, loom_x_control_heads=2)
    module = lf.LoomXGlobalPorts(cfg, lc, control_heads=2)
    x, v = jax.random.normal(jax.random.PRNGKey(7), (2, 2, 4, 15))
    w = max_utils.unbox_logicallypartioned(module.init(jax.random.PRNGKey(1), x)["params"])
    w["gates"] = jax.random.normal(jax.random.PRNGKey(2), w["gates"].shape) * .3
    w["q_scale"] = jnp.array([.2, -.1, .7])
    w["k_scale"] = jnp.array([-.4, .25, .2])
    c, ports = module.apply({"params": w}, x)
    def norm(a, eps=1e-6):
      return a / np.sqrt(np.mean(a*a, axis=-1, keepdims=True) + eps)
    w = jax.tree.map(np.asarray, w)
    h = norm(np.asarray(x))
    hr, hw = np.split(np.asarray(nn.gelu(h @ w["down"])), 2, axis=-1)
    rq, rl, sl, wk, wl = np.split(1 / (1 + np.exp(-(h @ w["gates"] + w["bias"]))), [2,5,8,11], axis=-1)
    q, ql = np.split(norm((hr @ w["read"]).reshape(2,4,5,3), 1e-4), [2], axis=-2)
    k, kl = np.split(norm((hw @ w["write"]).reshape(2,4,6,3), 1e-4), 2, axis=-2)
    slots = h.reshape(2,4,3,5)
    ctrl = (w["control_static"] + w["q_scale"] * rq[...,None] * q) @ slots
    local = (1.1/.99 * sl[...,None] * w["local_static"] + .1 * rl[...,None] * ql) @ slots
    np.testing.assert_allclose(c, ctrl.reshape(2,4,10), atol=2e-6)
    np.testing.assert_allclose(ports[1], local, atol=2e-6)
    matrix = np.eye(3) + w["k_scale"] * wk[...,None] * k
    update = matrix.swapaxes(-1,-2) @ np.asarray(v).reshape(slots.shape)
    update += .05 * (wl[...,None] * kl).swapaxes(-1,-2) @ norm(local)
    np.testing.assert_allclose(lf.x_fixed_identity_update(ports, v), update.reshape(v.shape), atol=2e-6)

  def test_e7_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE7", *SMALL_UNSHARED_MUDD[1:]], "full", None)

  def test_e6b_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE6b", *SMALL_UNSHARED_MUDD[1:]], "full", None)

  def test_e6b_nonzero_reference(self):
    self._check_fixed_nonzero_reference(False)

  def test_e7_nonzero_reference(self):
    self._check_fixed_nonzero_reference(True)

  def _check_fixed_nonzero_reference(self, learned):
    cfg = SimpleNamespace(num_query_heads=3, head_dim=5, weight_dtype=jnp.float32, normalization_layer_epsilon=1e-6)
    module = lf.LoomXGlobalPorts(cfg, lf.LoomConfig(loom_x_global_rank=4, loom_x_fixed_identity=True, loom_x_learned_scale=learned))
    x, v, g = jax.random.normal(jax.random.PRNGKey(0), (3, 2, 4, 15))
    w = max_utils.unbox_logicallypartioned(module.init(jax.random.PRNGKey(1), x)["params"])
    w["gates"] = jax.random.normal(jax.random.PRNGKey(2), w["gates"].shape) * .3
    if learned:
      w["q_scale"] = jnp.array([.2, -.1, .7])
      w["k_scale"] = jnp.array([-.4, .25, .2])
    (u, ports), stats = module.apply({"params": w}, x, mutable=["intermediates"])
    def norm(a, eps=1e-6):
      return a / np.sqrt(np.mean(a*a, axis=-1, keepdims=True) + eps)
    w = jax.tree.map(np.asarray, w)
    h = norm(np.asarray(x))
    hr, hw = np.split(np.asarray(nn.gelu(h @ w["down"])), 2, axis=-1)
    rq, rl, sl, wk, wl = np.split(1 / (1 + np.exp(-(h @ w["gates"] + w["bias"]))), 5, axis=-1)
    q, ql = np.split(norm((hr @ w["read"]).reshape(2,4,6,3), 1e-4), 2, axis=-2)
    k, kl = np.split(norm((hw @ w["write"]).reshape(2,4,6,3), 1e-4), 2, axis=-2)
    slots = np.asarray(x).reshape(2,4,3,5)
    if learned:
      expected = [np.sqrt(np.mean(gate**2) * np.mean(w[key]**2)) for gate, key in ((rq,"q_scale"), (wk,"k_scale"))]
      np.testing.assert_allclose(stats["intermediates"]["gain_rms"][0], expected, atol=1e-6)
    main = (np.eye(3) + w.get("q_scale", .1) * rq[...,None] * q) @ slots
    local = (1.1/.99 * sl[...,None] * w["local_static"] + .1 * rl[...,None] * ql) @ slots
    np.testing.assert_allclose(u, main.reshape(x.shape), atol=2e-6)
    np.testing.assert_allclose(ports[1], local, atol=2e-6)
    matrix = np.eye(3) + w.get("k_scale", .25) * wk[...,None] * k
    update = matrix.swapaxes(-1,-2) @ np.asarray(v).reshape(slots.shape)
    update += .05 * (wl[...,None] * kl).swapaxes(-1,-2) @ norm(local)
    np.testing.assert_allclose(lf.x_fixed_identity_update(ports, v), update.reshape(v.shape), atol=2e-6)
    grad = jax.grad(lambda z: jnp.sum(lf.x_fixed_identity_update(ports, z)*g))(v)
    np.testing.assert_allclose(grad, (matrix @ np.asarray(g).reshape(slots.shape)).reshape(v.shape), atol=2e-6)

  def test_e6b_identity_and_learning(self):
    self._check_fixed_identity_and_learning(False)

  def test_e7_identity_and_learning(self):
    self._check_fixed_identity_and_learning(True)

  def _check_fixed_identity_and_learning(self, learned):
    cfg = SimpleNamespace(num_query_heads=16, head_dim=75, weight_dtype=jnp.float32, normalization_layer_epsilon=1e-6)
    module = lf.LoomXGlobalPorts(cfg, lf.LoomConfig(loom_x_global_rank=32, loom_x_fixed_identity=True, loom_x_learned_scale=learned))
    x, v, target = jax.random.normal(jax.random.PRNGKey(3), (3, 2, 8, 1200))
    x, v = (x * .01).astype(jnp.bfloat16), (v * .01).astype(jnp.bfloat16)
    p = max_utils.unbox_logicallypartioned(module.init(jax.random.PRNGKey(4), x)["params"])
    self.assertNotIn("main_static", p)
    gates = [.5, .05, .9, .5, .1] if learned else [.05, .05, .9, .1, .1]
    np.testing.assert_allclose(jax.nn.sigmoid(p["bias"]), np.repeat(gates, 16), atol=1e-6)
    if learned:
      for key in ("q_scale", "k_scale"):
        np.testing.assert_array_equal(p[key], jnp.full((16,), .001))
    def loss(w, a, b):
      u, ports = module.apply({"params": w}, a)
      correction = lf.x_fixed_identity_update(ports, b)
      self.assertEqual((u.dtype, correction.dtype), (jnp.bfloat16, jnp.bfloat16))
      return jnp.sum((u + correction).astype(jnp.float32) * target)
    grads, gx, gv = jax.grad(loss, argnums=(0,1,2))(p, x, v)
    for g in [*grads.values(), gx, gv, *jnp.split(grads["gates"], 5, axis=-1)]:
      self.assertTrue(jnp.all(jnp.isfinite(g)) and jnp.any(g != 0))
    u, ports = module.apply({"params": dict(p, read=p["read"]*0, write=p["write"]*0)}, x)
    np.testing.assert_allclose(u.astype(jnp.float32), x.astype(jnp.float32), rtol=.01)
    np.testing.assert_array_equal(lf.x_fixed_identity_update(ports, v), v)

  def test_e4_budget(self):
    cfg = _init_cfg(self.tmp, ["exp_name=LoomFormerMediumSerialLinearWriteVNormE4",
                               "per_device_batch_size=1", "max_target_length=128"])
    self.assertTrue(cfg.loom_x_dynamic_rw and cfg.loom_x_local_o and cfg.loom_ffn_write_v_norm)
    self.assertTrue(cfg.scan_layers and cfg.record_training_health_metrics and cfg.sa_use_fused_bwd_kernel)
    self.assertFalse(cfg.record_internal_nn_metrics)
    self.assertEqual((cfg.mlp_dim, cfg.loom_last_ffn_x_dim, cfg.tensorboard_gcs_rotate_period,
                      cfg.checkpoint_period, cfg.learning_rate_schedule_steps), (3238, 3904, 500, 200, 13500))
    model, mesh = _make_model_and_mesh(cfg)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      tree = jax.eval_shape(lambda k: model.init({"params": k}, *model_args(make_batch()),
                                                 enable_dropout=False), jax.random.PRNGKey(0))
    params = max_utils.unbox_logicallypartioned(tree["params"])
    self.assertEqual(sum(p.size for p in jax.tree.leaves(params)), 432_219_028 + 36 * 75 * 33)

  def test_e4_nonzero_reference(self):
    cfg = SimpleNamespace(num_query_heads=3, head_dim=5, weight_dtype=jnp.float32, normalization_layer_epsilon=1e-6)
    lc = lf.LoomConfig()
    module = lf.LoomXLocalO(cfg, lc)
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 4, 15))
    params = max_utils.unbox_logicallypartioned(module.init(jax.random.PRNGKey(1), x)["params"])
    def run(p):
      return module.apply({"params": p}, x)
    def loss(p):
      return jnp.sum(run(p) * x)
    np.testing.assert_array_equal(run(params), 0)
    grads = jax.grad(loss)(params)
    np.testing.assert_array_equal(grads["read"], 0)
    self.assertGreater(np.linalg.norm(grads["write_gate"][:, :-1]), 0)
    updated = jax.tree.map(lambda w, g: w - 1e-4 * g, params, grads)
    for g in jax.tree.leaves(jax.grad(loss)(updated)):
      self.assertTrue(np.isfinite(g).all() and np.any(g != 0))
    def norm(y, eps):
      return y / np.sqrt(np.mean(y**2, axis=-1, keepdims=True) + eps)
    slots = np.asarray(x).reshape(2, 4, 3, 5)
    u = norm(np.asarray(x), 1e-6).reshape(slots.shape)
    r = norm(u @ np.asarray(updated["read"]), 1e-4)
    kg = u @ np.asarray(updated["write_gate"])
    k = norm(kg[..., :-1], 1e-4) * (0.1 / (1 + 19 * np.exp(-kg[..., -1:])))
    ref = k.swapaxes(-1, -2) @ norm(r @ slots, 1e-6)
    np.testing.assert_allclose(run(updated), ref.reshape(x.shape), atol=1e-7, rtol=1e-5)

  def test_e4_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE4", *SMALL_UNSHARED_MUDD[1:]], "full", None)

  def test_e4_identity_and_learning(self):
    self.check_x_identity("E3", "E4")

  def test_e3_identity_and_learning(self):
    self.check_x_identity("", "E3")

  def check_x_identity(self, parent, child):
    def run(suffix):
      cfg = _init_cfg(self.tmp, ["exp_name=LoomFormerMediumSerialLinearWriteVNorm" + suffix,
                                  *SMALL_UNSHARED_MUDD[1:], "loom_pallas=False"])
      model, mesh = _make_model_and_mesh(cfg)
      args = model_args(make_batch())
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        params = model.init({"params": jax.random.PRNGKey(11)}, *args, enable_dropout=False)["params"]
        def loss(p):
          xent, _, _ = model.apply({"params": p}, *args, enable_dropout=False)
          return jnp.mean(xent), xent
        xent = loss(params)[1]
        leaves = flatten_dict(max_utils.unbox_logicallypartioned(params))
        if suffix == parent:
          return xent, leaves, None
        (_, differentiated), grads = jax.value_and_grad(loss, has_aux=True)(params)
        np.testing.assert_allclose(differentiated, xent, rtol=1e-6, atol=1e-6)
        return xent, leaves, max_utils.unbox_logicallypartioned(grads)["decoder"]
    base, original, _ = run(parent)
    actual, extended, grads = run(child)
    for path, ref in original.items():
      np.testing.assert_array_equal(extended[path], ref, err_msg="/".join(path))
    if child == "E4":
      np.testing.assert_array_equal(base, actual)
      for group in ("layers", "last_layer"):
        for name in ("x_local_attn", "x_local_ffn"):
          np.testing.assert_array_equal(extended["decoder", group, name, "write_gate"], 0)
          g = np.asarray(grads[group][name]["write_gate"])
          self.assertTrue(np.isfinite(g).all() and np.any(g[..., :-1] != 0), (group, name))
          np.testing.assert_array_equal(g[..., -1], 0)
      return
    for path in extended.keys() - original.keys():
      self.assertIn(path[-2], ("x_address_attn", "x_address_ffn"))
      np.testing.assert_array_equal(extended[path], 0)
    np.testing.assert_array_equal(base, actual)
    for group in ("layers", "last_layer"):
      for name in ("x_address_attn", "x_address_ffn"):
        for g in np.split(np.asarray(grads[group][name]["kernel"]), 2, axis=-1):
          self.assertTrue(np.isfinite(g).all() and np.any(g != 0), (group, name))

  def test_e3_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormE3", *SMALL_UNSHARED_MUDD[1:]], "full", None)

  def test_serial_linear_pair(self):
    for suffix, count in [("", 432_132_628), ("Mudd", 432_595_006)]:
      exp = "LoomFormerMediumSerialLinearWriteVNorm" + suffix
      cfg = _init_cfg(self.tmp, [f"exp_name={exp}", "per_device_batch_size=1", "max_target_length=128"])
      self.assertEqual((cfg.num_decoder_layers, cfg.loom_loop_repeats, cfg.steps), (18, 1, 13500))
      self.assertEqual((cfg.mlp_dim, cfg.loom_last_ffn_x_dim), (3238, 3904))
      self.assertTrue(cfg.loom_serial_ffn_m and cfg.loom_serial_linear and cfg.loom_ffn_write_v_norm)
      self.assertIsNone(cfg.loom_embed_write_divisor)
      self.assertFalse(cfg.rope_overwrite)
      model, mesh = _make_model_and_mesh(cfg)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        tree = jax.eval_shape(lambda k: model.init({"params": k}, *model_args(make_batch()),
                                                   enable_dropout=False), jax.random.PRNGKey(0))
      params = max_utils.unbox_logicallypartioned(tree["params"])
      self.assertEqual(sum(p.size for p in jax.tree.leaves(params)), count)
      decoder = params["decoder"]
      self.assertNotIn("ffn_m", decoder["last_layer"])
      if suffix:
        for h, name in enumerate([f"coda_layer_{i}" for i in range(17)] + ["last_layer"], 1):
          router = decoder[name]["vector_mudd"]["router"]
          self.assertEqual(router["dynamic_dense_conn1"]["kernel"].shape, (1200, 2 * h))
          if h < 18:
            self.assertEqual(decoder[name]["ffn_m"]["kernel"].shape, (1200, 1200))
      else:
        self.assertEqual(decoder["layers"]["ffn_m"]["kernel"].size, 17 * 1200 ** 2)

  def test_serial_linear_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNorm", *SMALL_UNSHARED_MUDD[1:]], "full", None)

  def test_serial_linear_mudd_native_vs_fused(self):
    self.check_fused_adapter(["exp_name=LoomFormerMediumSerialLinearWriteVNormMudd", *SMALL_UNSHARED_MUDD[1:]], "full", None)

  def test_unshared_mudd_exact_slots_and_budget(self):
    cfg = _init_cfg(self.tmp, [
        f"exp_name={UNSHARED_MUDD_EXP}", "per_device_batch_size=1", "max_target_length=128",
    ])
    model, mesh = _make_model_and_mesh(cfg)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      shapes = jax.eval_shape(
          lambda key: model.init({"params": key}, *model_args(make_batch()), enable_dropout=False),
          jax.random.PRNGKey(0),
      )
    params = max_utils.unbox_logicallypartioned(shapes["params"])
    decoder = params["decoder"]
    self.assertEqual((cfg.num_decoder_layers, cfg.loom_loop_repeats, cfg.steps), (34, 1, 15600))
    self.assertEqual(sum(leaf.size for leaf in jax.tree.leaves(params)), 682_670_094)
    self.assertFalse(any(name.startswith(("middle_layer", "loop_boundary")) for name in decoder))
    layer_names = [f"coda_layer_{i}" for i in range(33)] + ["last_layer"]
    wd = train.get_wd_tree(cfg, params)["decoder"]
    for slots, layer in enumerate(layer_names, start=1):
      with self.subTest(layer=layer):
        router = decoder[layer]["vector_mudd"]["router"]
        self.assertEqual(router["dynamic_dense_conn1"]["kernel"].shape, (1200, 2 * slots))
        self.assertEqual(router["dynamic_dense_conn2"]["kernel"].shape, (2 * slots, 2, slots))
        self.assertEqual(router["dense_proj2.bias"].shape, (2, slots))
        self.assertEqual(wd[layer]["vector_mudd"]["router"]["dense_proj2.bias"], 0.0)
    self.assertTrue(all("ffn_m_write" in decoder[name] for name in layer_names[:-1]))
    self.assertNotIn("ffn_m_write", decoder["last_layer"])

  def test_unshared_mudd_fused_forward_and_gradients(self):
    self.check_fused_adapter(SMALL_UNSHARED_MUDD, "full", None)

  def test_m_slot_attnres_matches_native_attention_and_flat_carry(self):
    cfg = SimpleNamespace(head_dim=3, weight_dtype=jnp.float32, attnres_norm_epsilon=1e-6)
    module = lf.LoomMSlotAttnRes(cfg, replace(lf.LoomConfig(), loom_d_k=2))
    values = jnp.array([[[[1.0, -2.0, 3.0], [7.0, -3.0, 4.0]],
                         [[2.0, 1.0, -1.0], [0.0, 0.0, 0.0]]]], dtype=jnp.bfloat16)
    delta = jnp.flip(values, axis=-1) * 4
    params = module.init(jax.random.PRNGKey(0), values, delta)["params"]
    np.testing.assert_array_equal(
        module.apply({"params": params}, values, delta),
        ((values.astype(jnp.float32) + delta.astype(jnp.float32)) * 0.5).astype(values.dtype),
    )
    query = jnp.array([[0.7, 0.2, -0.3], [0.1, -0.4, 0.2]])
    scale = jnp.array([[1.1, 1.0, 1.1], [0.9, 1.2, 1.0]])
    params = {"query": params["query"].replace_boxed(query), "key_scale": params["key_scale"].replace_boxed(scale)}
    reference = residual_connections.FullAttentionResidual(cfg)
    expected = jnp.stack([
        reference.apply({"params": {"query": query[k], "key_scale": scale[k]}},
                        (values[..., k, :], delta[..., k, :]))
        for k in range(2)
    ], axis=-2)
    actual = module.apply({"params": params}, values, delta)
    flat = module.apply({"params": params}, values.reshape(1, 2, 6), delta.reshape(1, 2, 6))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(flat.reshape(values.shape), actual)

  def test_m_slot_attnres_budget_and_weight_decay(self):
    cfg = _init_cfg(self.tmp, [
        f"exp_name={M_SLOT_ATTNRES_EXP}", "per_device_batch_size=1",
        "max_target_length=128", "loom_pallas=False",
    ])
    model, mesh = _make_model_and_mesh(cfg)
    args = model_args(make_batch())
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      shapes = jax.eval_shape(
          lambda key: model.init({"params": key}, *args, enable_dropout=False), jax.random.PRNGKey(0),
      )
    params = max_utils.unbox_logicallypartioned(shapes["params"])
    self.assertEqual(sum(leaf.size for leaf in jax.tree.leaves(params)), 432_009_294)
    wd = train.get_wd_tree(cfg, params)["decoder"]
    for name in ("m_loop_res_0", "m_loop_res_1", "m_coda_res"):
      route = shapes["params"]["decoder"][name]
      self.assertEqual(set(route), {"query", "key_scale"})
      for leaf in route.values():
        self.assertEqual(leaf.value.shape, (32, 75))
        self.assertEqual(leaf.names, ("kv", None))
      self.assertEqual(wd[name]["query"], cfg.adam_weight_decay)
      self.assertEqual(wd[name]["key_scale"], 0.0)

  def test_m_slot_attnres_carries_only_latest_delta_and_preserves_vector_history(self):
    cfg = _init_cfg(self.tmp, [f"exp_name={M_SLOT_ATTNRES_EXP}", *SMALL_LOOP[1:],
                              "loom_pallas=False", "remat_policy=none", "loom_flat_m_carry=True"])
    model, mesh = _make_model_and_mesh(cfg)
    layers, boundaries = [], []

    def record(next_fun, args, kwargs, context):
      result = next_fun(*args, **kwargs)
      if context.method_name == "__call__":
        if isinstance(context.module, lf.LoomDecoderLayer):
          layers.append((args[0], result[0]))
        elif isinstance(context.module, lf.LoomMSlotAttnRes):
          boundaries.append((context.module.name, args, result))
      return result

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules), nn.intercept_methods(record):
      model.init({"params": jax.random.PRNGKey(0)}, *model_args(make_batch()), enable_dropout=False)
    self.assertEqual([name for name, _, _ in boundaries], ["m_loop_res_0", "m_loop_res_1", "m_coda_res"])
    anchor = layers[0][1][1]
    self.assertIs(layers[1][0][1], anchor)
    for p, (_, (source, delta), mixed) in enumerate(boundaries):
      entry = layers[1 + 2 * p][0]
      exit_carry = layers[2 + 2 * p][1]
      following = layers[3 + 2 * p][0]
      self.assertIs(source, anchor)
      np.testing.assert_array_equal(delta, exit_carry[1] - entry[1])
      np.testing.assert_array_equal(following[1], mixed)
      self.assertIs(following[0], exit_carry[0])
      self.assertIs(following[2], exit_carry[2])

  def test_m_slot_attnres_scanned_plain_loop(self):
    opts = [*SMALL_LOOP, "loom_loop_boundary_gate=False", "loom_loop_m_attnres=True",
            "loom_pallas=False", "remat_policy=full"]
    cfg = _init_cfg(self.tmp, opts)
    model, mesh = _make_model_and_mesh(cfg)
    flat, _ = _make_model_and_mesh(_init_cfg(self.tmp, opts + ["loom_flat_m_carry=True"]))
    args = model_args(make_batch())

    def loss(mod, params):
      xent, _, _ = mod.apply({"params": params}, *args, enable_dropout=False)
      return jnp.mean(xent)

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      params = model.init({"params": jax.random.PRNGKey(0)}, *args, enable_dropout=False)["params"]
      expected, grads = jax.jit(jax.value_and_grad(lambda p: loss(model, p)))(params)
      actual = jax.jit(lambda p: loss(flat, p))(params)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    for name in ("m_loop_res_0", "m_loop_res_1", "m_coda_res"):
      query_grad = np.asarray(nn.meta.unbox(grads["decoder"][name]["query"]))
      self.assertTrue(np.isfinite(query_grad).all())
      self.assertTrue(np.any(query_grad != 0))

  def test_m_slot_attnres_per_pass_mudd_fused(self):
    self.check_fused_adapter([f"exp_name={M_SLOT_ATTNRES_EXP}", *SMALL_LOOP[1:]], "full", None)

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
      return jnp.mean(xent), xent

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      key = jax.random.PRNGKey(0)
      params = model.init({"params": key}, *args, enable_dropout=False)["params"]
      (expected, ref_xent), ref_grads = jax.jit(jax.value_and_grad(lambda p: loss(model, p), has_aux=True))(params)
      with mock.patch.object(lf, "is_tpu_target", return_value=True), \
           mock.patch.object(lp, "read", side_effect=lambda *a, **kw: read(*a, **kw, interpret=True)), \
           mock.patch.object(lp, "write", side_effect=write_interpreted):
        fused_params = fused.init({"params": key}, *args, enable_dropout=False)["params"]
        (actual, xent), grads = jax.jit(jax.value_and_grad(lambda p: loss(fused, p), has_aux=True))(fused_params)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(xent, ref_xent, rtol=1e-5, atol=1e-6)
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
