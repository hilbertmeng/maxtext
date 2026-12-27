"""Deliberate Loom rank-up replication must not disable the ordinary sharding guard."""
import unittest
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import maxtext_utils
import train

class LoomRankUpGuardTest(unittest.TestCase):
  def test_wo_exemption_only_for_dynamic_rank_up(self):
    def allowed(kind, name="W_u2", mode="auto", leaf="kernel"):
      cfg = SimpleNamespace(decoder_block="loom", loom_wo_type=kind, loom_replicate_rank_up=mode)
      path = tuple(jax.tree_util.DictKey(x) for x in ("layers", "W_o", name, leaf))
      return train.rank_up_replication_filter(cfg)(path)
    self.assertTrue(allowed("kronecker_dynamic"))
    self.assertFalse(allowed("kronecker_dynamic", mode="false"))
    self.assertFalse(allowed("kronecker_dynamic", name="V"))
    self.assertFalse(allowed("kronecker_dynamic", leaf="bias"))
    self.assertFalse(allowed("kronecker_static"))

  def test_ctx_head_mix_exemption_scoped(self):
    def allowed(mode_mix, name="W_u2", repl="auto", leaf="kernel", rank=0):
      cfg = SimpleNamespace(
          decoder_block="loom", loom_ctx_head_mix=mode_mix,
          loom_replicate_rank_up=repl, loom_ctx_mix_rank=rank,
      )
      path = tuple(jax.tree_util.DictKey(x) for x in ("layers", "ctx_head_mix", name, leaf))
      return train.rank_up_replication_filter(cfg)(path)
    self.assertTrue(allowed("wo_only"))
    self.assertTrue(allowed("both"))
    self.assertFalse(allowed("wo_only", name="W_dw", rank=0))
    self.assertTrue(allowed("wo_only", name="W_dw", rank=2))
    self.assertFalse(allowed("wo_only", name="W_u2", rank=2))
    self.assertFalse(allowed("wo_only", name="W_dw", rank=2, leaf="bias"))
    self.assertFalse(allowed("wo_only", name="W_dw", rank=2, repl="false"))
    self.assertFalse(allowed("none"))
    self.assertFalse(allowed("wo_only", repl="false"))
    self.assertFalse(allowed("wo_only", name="W_rg"))
    self.assertFalse(allowed("wo_only", leaf="bias"))

  def test_pre_dc_exemption_scoped(self):
    def allowed(attn, name="W_u2", repl="auto", leaf="kernel"):
      cfg = SimpleNamespace(decoder_block="loom", loom_attention=attn, loom_replicate_rank_up=repl)
      path = tuple(jax.tree_util.DictKey(x) for x in ("layers", "pre_dc", name, leaf))
      return train.rank_up_replication_filter(cfg)(path)
    self.assertTrue(allowed("pre_dc_flash"))
    self.assertTrue(allowed("pre_dc_ref"))
    self.assertFalse(allowed("splash"))
    self.assertFalse(allowed("dc_flash"))
    self.assertFalse(allowed("pre_dc_flash", repl="false"))
    self.assertFalse(allowed("pre_dc_flash", name="W_rg"))
    self.assertFalse(allowed("pre_dc_flash", leaf="bias"))

  def test_replication_exemption_is_architecture_and_parameter_scoped(self):
    if jax.device_count() != 4:
      self.skipTest('Run with --xla_force_host_platform_device_count=4')
    axes=('fsdp','fsdp_transpose','sequence','tensor','tensor_transpose','tensor_sequence','stage','expert')
    mesh=Mesh(np.array(jax.devices()).reshape(4,1,1,1,1,1,1,1),axes)
    sharded=jax.device_put(jnp.zeros((64,8)),NamedSharding(mesh,P('fsdp')))
    replicated=jax.device_put(jnp.zeros((64,8)),NamedSharding(mesh,P()))
    params={'read_q':{'W_r2':{'kernel':replicated}},'m_write':{'W_w2':{'kernel':replicated}},'mlp':{'kernel':sharded}}
    for architecture in ('loom','loom_pythia'):
      guard=train.rank_up_replication_filter(SimpleNamespace(decoder_block=architecture))
      maxtext_utils.assert_params_sufficiently_sharded(params,mesh,.02,replicated_by_design=guard)
      bad=dict(params,W_o={'kernel':replicated})
      with self.assertRaises(AssertionError):
        maxtext_utils.assert_params_sufficiently_sharded(bad,mesh,.02,replicated_by_design=guard)
    legacy=train.rank_up_replication_filter(SimpleNamespace(decoder_block='llama2'))
    with self.assertRaises(AssertionError):
      maxtext_utils.assert_params_sufficiently_sharded(params,mesh,.02,replicated_by_design=legacy)
    old={'W_R_up':{'kernel':replicated},'mlp':{'kernel':sharded}}
    maxtext_utils.assert_params_sufficiently_sharded(old,mesh,.02,replicated_by_design=legacy)

if __name__=='__main__':unittest.main()
