"""Exercise Inkling's vector routing through the Loom training entry point."""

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


EXPERIMENT = "LoomFormerMediumP5M8x3C5WriteVNormPlainLoopInklingAttnRes"
TOY = [f"exp_name={EXPERIMENT}", *SMALL_LOOP[1:]]


class LoomInklingAttnResTest(unittest.TestCase):

  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.tmp = tmp.name
    (Path(self.tmp) / "loom_merge_test").mkdir()
    self.key = jax.random.PRNGKey(0)
    self.args = model_args(make_batch())

  def test_depth_attention_uses_normalized_values_and_is_per_token(self):
    a = jnp.array([[[1., 2.], [3., 4.]]])
    b = jnp.array([[[2., -1.], [4., 2.]]])
    reader = lf.LoomBlockAttentionResidual(2, num_queries=2)
    params = reader.init(self.key, (a, b))
    values = lf.rms_norm_unit(jnp.stack((a, b), axis=-2), 1e-6)
    out = reader.apply(params, (a, b))
    np.testing.assert_allclose(out, jnp.repeat(values.mean(axis=-2, keepdims=True), 2, axis=-2))
    queries = jnp.array([[1., 0.], [0., 1.]])
    expected = jax.nn.softmax(jnp.einsum("qd,btsd->btqs", queries, values) / np.sqrt(2), axis=-1) @ values
    np.testing.assert_allclose(reader.apply({"params": {"query": queries}}, (a, b)), expected, atol=1e-6)
    changed = reader.apply(params, (a.at[:, 0].set(0), b))
    np.testing.assert_array_equal(out[:, 1], changed[:, 1])

  def test_parameter_budget_and_matrix_leaves(self):
    actual = {}
    for exp in (DILATED_MUDD_EXP, EXPERIMENT):
      cfg = _init_cfg(self.tmp, [f"exp_name={exp}", "per_device_batch_size=1", "max_target_length=128",
                                 "loom_pallas=False"])
      model, mesh = _make_model_and_mesh(cfg)
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        params = jax.eval_shape(lambda key: model.init({"params": key}, *self.args, enable_dropout=False),
                                self.key)["params"]
      flat = flatten_dict(max_utils.unbox_logicallypartioned(params))
      actual[exp] = flat
    baseline, trial = actual[DILATED_MUDD_EXP], actual[EXPERIMENT]
    counts = [sum(v.size for v in leaves.values()) for leaves in (baseline, trial)]
    print(f"Parameters baseline={counts[0]} experiment={counts[1]}", flush=True)
    self.assertLessEqual(abs(counts[0] - counts[1]), 2000)
    matrix_modules = {"embed_write", "loom_mha", "ffn_m", "ffn_m_write", "ffn_W_w1"}
    tree = lambda leaves: {p: (v.shape, v.dtype) for p, v in leaves.items() if matrix_modules.intersection(p)}
    self.assertEqual(tree(baseline), tree(trial))

  def test_loop_resets_only_x_and_keeps_two_previous_blocks(self):
    cfg = _init_cfg(self.tmp, [*TOY, "loom_pallas=False", "remat_policy=none"])
    model, mesh = _make_model_and_mesh(cfg)
    records = []

    def intercept(next_fun, args, kwargs, context):
      result = next_fun(*args, **kwargs)
      if isinstance(context.module, lf.LoomDecoderLayer) and context.method_name == "__call__":
        records.append((context.module.name, args[0], result[0]))
      return result

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      params = model.init({"params": self.key}, *self.args, enable_dropout=False)
      with nn.intercept_methods(intercept):
        model.apply(params, *self.args, enable_dropout=False)
    prelude = records[0][2]
    starts = [r for r in records if r[0] == "middle_layer_0"]
    ends = [r for r in records if r[0] == "middle_layer_1"]
    self.assertEqual(len(starts), 3)
    self.assertEqual(starts[0][1][3], ())
    for i, (_, entry, first_out) in enumerate(starts):
      np.testing.assert_array_equal(entry[0], prelude[0])
      self.assertEqual(len(entry[2]), 1)
      np.testing.assert_array_equal(first_out[2][-1], prelude[0])
      if i:
        previous = ends[i - 1][2]
        np.testing.assert_array_equal(entry[1], previous[1])
        self.assertFalse(np.array_equal(entry[1], prelude[1]))
        self.assertEqual(len(entry[3]), 2)
        np.testing.assert_array_equal(entry[3][0], previous[2][-1])
        np.testing.assert_array_equal(entry[3][1], previous[0])
    np.testing.assert_array_equal(records[-2][1][0], ends[-1][2][0])
    np.testing.assert_array_equal(records[-2][1][1], ends[-1][2][1])
    self.assertEqual(records[-2][1][3], ())

  def test_native_and_interpreted_pallas_gradients(self):
    cfg = _init_cfg(self.tmp, [*TOY, "loom_pallas=False", "remat_policy=full"])
    native, mesh = _make_model_and_mesh(cfg)
    fused_cfg = _init_cfg(self.tmp, [*TOY, "loom_pallas=True", "remat_policy=full"])
    fused, _ = _make_model_and_mesh(fused_cfg)
    read, write = lp.read, lp.write

    def loss(model, params):
      xent, _, _ = model.apply({"params": params}, *self.args, enable_dropout=False)
      return jnp.mean(xent)

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      params = native.init({"params": self.key}, *self.args, enable_dropout=False)["params"]
      expected, grads = jax.jit(jax.value_and_grad(lambda p: loss(native, p)))(params)
      with mock.patch.object(lf, "is_tpu_target", return_value=True), \
           mock.patch.object(lp, "read", side_effect=lambda *a, **kw: read(*a, **kw, interpret=True)), \
           mock.patch.object(lp, "write", side_effect=lambda *a, **kw: write(*a, **kw, interpret=True)):
        actual, fused_grads = jax.jit(jax.value_and_grad(lambda p: loss(fused, p)))(params)

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    unpacked = flatten_dict(max_utils.unbox_logicallypartioned(grads))
    unpacked_fused = flatten_dict(max_utils.unbox_logicallypartioned(fused_grads))
    for p, g in unpacked.items():
      self.assertTrue(np.isfinite(g).all(), p)
      np.testing.assert_allclose(unpacked_fused[p], g, rtol=2e-3, atol=3e-5, err_msg="/".join(p))
      if any(name.startswith("attnres_") for name in p):
        self.assertGreater(np.linalg.norm(g), 0, p)


if __name__ == "__main__":
  unittest.main()
