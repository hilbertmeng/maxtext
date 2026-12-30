"""Check memory experiments on the Stage-Dilated MUDD training path."""

import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from flax import linen as nn
from flax.linen import partitioning as nn_partitioning
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np

from layers import loom_pallas as lp, loomformer as lf
from loom_loop_test import DILATED_MUDD_EXP, SMALL_LOOP, make_batch, model_args
from loomformer_merge_test import _init_cfg, _make_model_and_mesh
import max_utils
import train


ARMS = {"PortRot": (548_864, ("port_angles",)),
        "OsmpDecay": (271_392, ("osmp_update",)),
        "FloquetIR": (1_945_600, ("read_floquet", "write_floquet", "ffn_floquet")),
        "OsmpDecayV2": (76_928, ("osmp_boundary",))}
TOY = [s for s in SMALL_LOOP[1:] if not s.startswith(("loom_d_k=", "head_dim=", "base_emb_dim="))]
TOY += ["loom_d_k=16", "head_dim=33", "base_emb_dim=132"]


class LoomDilatedMemoryTest(unittest.TestCase):

  def setUp(self):
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name
    (Path(self.tmp) / "loom_merge_test").mkdir()
    self.key = jax.random.PRNGKey(0)
    self.args = model_args(make_batch())

  def test_ports_preserve_norm_and_unpaired_coordinate(self):
    x = jax.random.normal(self.key, (2, 4, 16, 75))
    theta = jnp.linspace(-1, 1, 16)[None, None, :, None]
    for odd, unpaired in ((False, -1), (True, 0)):
      rotated = lf.brickwall_rotate(x, theta, odd=odd)
      np.testing.assert_allclose(jnp.linalg.norm(rotated, axis=-1), jnp.linalg.norm(x, axis=-1), rtol=1e-5)
      np.testing.assert_array_equal(rotated[..., unpaired], x[..., unpaired])
      np.testing.assert_array_equal(lf.brickwall_rotate(x, theta * 0, odd=odd), x)

  def test_osmp_initial_rates(self):
    cfg = mock.Mock(weight_dtype=jnp.float32, matmul_precision="default")
    layer = lf.LoomOSMPUpdate(cfg, 1)
    memory = jnp.ones((1, 2, 32, 75))
    zero = jnp.zeros_like(memory)
    xw = jnp.zeros((1, 2, 256))
    variables = layer.init(self.key, memory, zero, xw, 0)
    retained = layer.apply(variables, memory, zero, xw, 0)
    injected = layer.apply(variables, zero, memory, xw, 0)
    np.testing.assert_allclose(retained[..., :8, :], 0.99330715, rtol=1e-6)
    np.testing.assert_allclose(injected[..., :8, :], 0.03668813, rtol=1e-5)
    np.testing.assert_allclose(injected[..., 8, :], 0.25997389, rtol=1e-5)
    np.testing.assert_array_equal(injected[..., -1, :], 1.0)

  def test_formal_configs_and_parameters(self):
    flags = ("loom_m_port_rot", "loom_m_osmp_decay", "loom_m_floquet_ir", "loom_m_osmp_boundary")
    for i, (suffix, (new_params, _)) in enumerate(ARMS.items()):
      with self.subTest(arm=suffix):
        cfg = _init_cfg(self.tmp, [f"exp_name={DILATED_MUDD_EXP}{suffix}",
                                  "max_target_length=128", "per_device_batch_size=1", "loom_pallas=False"])
        self.assertEqual(tuple(getattr(cfg, flag) for flag in flags), tuple(i == q for q in range(len(flags))))
        self.assertEqual((cfg.steps, cfg.learning_rate_schedule_steps), (3000, 15600))
        self.assertEqual((cfg.base_mlp_dim, cfg.loom_last_ffn_x_dim), (2287, 3690))
        model, mesh = _make_model_and_mesh(cfg)
        with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
          params = jax.eval_shape(lambda key: model.init({"params": key}, *self.args, enable_dropout=False),
                                  self.key)["params"]
        values = max_utils.unbox_logicallypartioned(params)
        self.assertEqual(sum(leaf.size for leaf in jax.tree.leaves(values)), 430_827_886 + new_params)
        wd = flatten_dict(train.get_wd_tree(cfg, values))
        for path in wd:
          if path[-1] in ("film", "b_decay", "alpha"):
            self.assertEqual(wd[path], 0.0, path)

  def test_osmp_boundary_formal_fsdp(self):
    if jax.local_device_count() != 8:
      self.skipTest("Set --xla_force_host_platform_device_count=8 for the formal FSDP gate")
    cfg = _init_cfg(self.tmp, [f"exp_name={DILATED_MUDD_EXP}OsmpDecayV2", "max_target_length=128",
                              "per_device_batch_size=1", "loom_pallas=False", "ici_fsdp_parallelism=8"])
    model, mesh = _make_model_and_mesh(cfg)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      params = jax.eval_shape(lambda key: model.init({"params": key}, *self.args, enable_dropout=False)["params"],
                              self.key)
      shardings = flatten_dict(nn.logical_to_mesh_sharding(nn.get_partition_spec(params), mesh, cfg.logical_axis_rules))
    params = flatten_dict(max_utils.unbox_logicallypartioned(params))
    fsdp = mesh.shape["fsdp"]
    self.assertEqual(fsdp, 8)
    prefix = ("decoder", "osmp_boundary")
    self.assertEqual(params[(*prefix, "W_decay")].shape, (2, 1200, 32))
    self.assertEqual(shardings[(*prefix, "W_decay")].shard_shape((2, 1200, 32)), (2, 150, 32))
    for name in ("b_decay", "alpha"):
      self.assertEqual(params[(*prefix, name)].shape, (2, 32))
    include_ideal = train.rank_up_replication_filter(cfg)
    total = sum(value.size for value in params.values())
    actual_per_chip = sum(
        value.size / fsdp if include_ideal(tuple(map(jax.tree_util.DictKey, path)))
        else math.prod(shardings[path].shard_shape(value.shape))
        for path, value in params.items()
    )
    self.assertEqual(total, 430_904_814)
    self.assertLess(actual_per_chip / (total / fsdp) - 1, cfg.sharding_tolerance)

  def check_arm(self, suffix):
    _, modules = ARMS[suffix]
    overrides = [*TOY, "remat_policy=full"]
    baseline_cfg = _init_cfg(self.tmp, [f"exp_name={DILATED_MUDD_EXP}", *overrides, "loom_pallas=False"])
    cfg = _init_cfg(self.tmp, [f"exp_name={DILATED_MUDD_EXP}{suffix}", *overrides, "loom_pallas=False"])
    fused_cfg = _init_cfg(self.tmp, [f"exp_name={DILATED_MUDD_EXP}{suffix}", *overrides, "loom_pallas=True"])
    baseline, _ = _make_model_and_mesh(baseline_cfg)
    model, mesh = _make_model_and_mesh(cfg)
    fused, _ = _make_model_and_mesh(fused_cfg)
    read, write = lp.read, lp.write

    def forward(mod, params):
      xent, _, _ = mod.apply({"params": params}, *self.args, enable_dropout=False)
      return jnp.mean(xent), xent

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      parent = baseline.init({"params": self.key}, *self.args, enable_dropout=False)["params"]
      params = model.init({"params": self.key}, *self.args, enable_dropout=False)["params"]
      untouched = flatten_dict(max_utils.unbox_logicallypartioned(parent))
      for path, value in flatten_dict(max_utils.unbox_logicallypartioned(params)).items():
        if path in untouched:
          np.testing.assert_array_equal(value, untouched[path], err_msg="/".join(path))
      if suffix != "OsmpDecay":
        np.testing.assert_array_equal(forward(model, params)[1], forward(baseline, parent)[1])
      if suffix == "OsmpDecayV2":
        tokens, positions, _, _, segment_ids = self.args
        args = (tokens, positions, None, None, segment_ids)
        actual_logits = model.apply({"params": params}, *args, enable_dropout=False)
        parent_logits = baseline.apply({"params": parent}, *args, enable_dropout=False)
        self.assertEqual(np.asarray(actual_logits).tobytes(), np.asarray(parent_logits).tobytes())

      native = jax.jit(jax.value_and_grad(lambda p: forward(model, p), has_aux=True))
      for update in range(2):
        _, grads = native(params)
        if suffix == "OsmpDecayV2":
          boundary = max_utils.unbox_logicallypartioned(grads)["decoder"]["osmp_boundary"]
          for name in ("alpha", "W_decay", "b_decay"):
            per_boundary = np.asarray(boundary[name]).reshape(2, -1)
            self.assertTrue(np.isfinite(per_boundary).all(), name)
            norm = np.linalg.norm(per_boundary, axis=1)
            if update == 0 and name != "alpha":
              np.testing.assert_array_equal(norm, 0.0, err_msg=name)
            else:
              self.assertTrue(np.all(norm > 0.0), name)
        params = jax.tree.map(lambda v, g: v - 0.05 * g, params, grads)
      (expected, expected_xent), expected_grads = native(params)
      with mock.patch.object(lf, "is_tpu_target", return_value=True), \
           mock.patch.object(lp, "read", side_effect=lambda *a, **kw: read(*a, **kw, interpret=True)), \
           mock.patch.object(lp, "write", side_effect=lambda *a, **kw: write(*a, **kw, interpret=True)):
        fused_forward = jax.jit(jax.value_and_grad(lambda p: forward(fused, p), has_aux=True))
        (actual, xent), grads = fused_forward(params)

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(xent, expected_xent, rtol=1e-5, atol=1e-6)
    actual = flatten_dict(max_utils.unbox_logicallypartioned(grads))
    expected = flatten_dict(max_utils.unbox_logicallypartioned(expected_grads))
    self.assertEqual(actual.keys(), expected.keys())
    seen = set()
    for path, reference in expected.items():
      name = "/".join(path)
      reference = np.asarray(reference)
      result = np.asarray(actual[path])
      self.assertTrue(np.isfinite(result).all(), name)
      tolerance = 8e-4 * np.linalg.norm(reference) + 2e-7 * np.sqrt(reference.size)
      self.assertLess(np.linalg.norm(result - reference), tolerance, name)
      for module in modules:
        if module in name:
          self.assertGreater(np.linalg.norm(reference), 0.0, name)
          self.assertGreater(np.linalg.norm(result), 0.0, name)
          seen.add(module)
    self.assertEqual(seen, set(modules))

  def test_port_rotation_paths_and_gradients(self):
    self.check_arm("PortRot")

  def test_osmp_paths_and_gradients(self):
    self.check_arm("OsmpDecay")

  def test_osmp_boundary_paths_and_gradients(self):
    self.check_arm("OsmpDecayV2")

  def test_floquet_paths_and_gradients(self):
    self.check_arm("FloquetIR")


if __name__ == "__main__":
  unittest.main()
