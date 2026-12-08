"""Packed ROM optimizations: same model/gradients, one gather/scatter, three dots."""
import copy
import dataclasses
import itertools
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen import partitioning as part
from flax.traverse_util import flatten_dict, unflatten_dict
import sys
sys.path.insert(0,'MaxText');sys.path.insert(0,'MaxText/tests')
from layers import loomformer as lf
from layers import loom_pallas as lp
import max_utils
import train
import loom_dme_test as reference
from loomformer_merge_test import _init_cfg, _make_model_and_mesh


def pack_tables(params, groups):
  """Pure parameter/gradient bijection used only to prove numerical equivalence."""
  result=copy.deepcopy(params)
  dec=result['decoder']
  tables=[]
  for g in range(groups):
    bank=dec[f'DMEEmbed_{g}']
    tables.append(bank.pop('embedding'))
    if not bank: del dec[f'DMEEmbed_{g}']
  dec['DMEEmbedding']={'embedding':jnp.concatenate(tables,axis=-1)}
  return result


def primitives(jaxpr):
  out=[]
  def walk(obj):
    if hasattr(obj,'jaxpr'):walk(obj.jaxpr)
    elif hasattr(obj,'eqns'):
      for eq in obj.eqns:
        out.append(eq.primitive.name)
        walk(eq.params)
    elif isinstance(obj,dict):
      for v in obj.values():walk(v)
    elif isinstance(obj,(list,tuple)):
      for v in obj:walk(v)
  walk(jaxpr)
  return out


class DMEFusionTest(unittest.TestCase):
  def setUp(self):
    self.tmp=tempfile.TemporaryDirectory();(Path(self.tmp.name)/'loom_merge_test').mkdir()
  def tearDown(self):self.tmp.cleanup()
  cfg=reference.DMETest.cfg
  batch=staticmethod(reference.DMETest.batch)

  def test_formal_budget_and_one_lookup(self):
    cfg=_init_cfg(self.tmp.name,['exp_name=LoomFormerMediumDME16G6Fused','per_device_batch_size=1','max_target_length=128','loom_pallas=False','loom_splash=False'])
    model,mesh=_make_model_and_mesh(cfg);ids=jnp.ones((1,128),jnp.int32)
    with mesh,part.axis_rules(cfg.logical_axis_rules):
      shapes=jax.eval_shape(lambda k:model.init(k,ids,ids,ids,ids,ids,enable_dropout=False),jax.random.PRNGKey(0))
    flat=flatten_dict(max_utils.unbox_logicallypartioned(shapes['params']))
    self.assertEqual(sum(np.prod(v.shape) for v in flat.values()),795224868)
    table=flat[('decoder','DMEEmbedding','embedding')]
    self.assertEqual(table.shape,(50432,7200))
    self.assertFalse(any('/DMEEmbed_'in'/'.join(p)and p[-1]=='embedding' for p in flat))
    self.assertEqual(cfg.compare_runs,['LoomFormerMedium'])
    wd=flatten_dict(train.get_wd_tree(cfg,max_utils.unbox_logicallypartioned(shapes['params'])))
    self.assertEqual(wd[('decoder','DMEEmbedding','embedding')],cfg.adam_weight_decay)
    self.assertEqual(sum(v==0 for p,v in wd.items()if p[-1]=='b_w'),5)
    cfg=self.cfg('loom_dme_fuse_tables=True');_,mesh=_make_model_and_mesh(cfg)
    bank=lf.PackedDMEEmbedding(cfg,lf.LoomConfig.from_config(cfg))
    ids=jnp.array([[1,2,1]],jnp.int32)
    with mesh,part.axis_rules(cfg.logical_axis_rules):
      variables=bank.init(jax.random.PRNGKey(2),ids)
      fn=lambda p:jnp.sum(bank.apply({'params':p},ids)**2)
      fwd=primitives(jax.make_jaxpr(lambda p:bank.apply({'params':p},ids))(variables['params']))
      bwd=primitives(jax.make_jaxpr(jax.grad(fn))(variables['params']))
    self.assertEqual(fwd.count('gather'),1,fwd)
    self.assertEqual(bwd.count('scatter-add'),1,bwd)

  def test_adam_updates_commute_with_table_packing(self):
    import optax
    from optimizers import adam_pax
    cfg=self.cfg()
    params={'decoder':{'DMEEmbed_0':{'embedding':jnp.arange(32,dtype=jnp.float32).reshape(4,8)*.006},
                       'DMEEmbed_1':{'embedding':jnp.arange(32,dtype=jnp.float32).reshape(4,8)*-.004,'b_w':jnp.zeros((4,))}}}
    packed=pack_tables(params,2)
    def optimizer(p):
      return adam_pax(lambda _:3e-4,cfg.adam_b1,cfg.adam_b2,cfg.adam_eps,cfg.adam_eps_root,
                      cfg.adam_weight_decay,wd_tree=train.get_wd_tree(cfg,p))
    tx=optimizer(params);ptx=optimizer(packed)
    state=tx.init(params);pstate=ptx.init(packed)
    for _ in range(3):
      g=jax.tree.map(lambda x:x*.2+.001,params);pg=pack_tables(g,2)
      np.testing.assert_allclose(optax.global_norm(g),optax.global_norm(pg),rtol=1e-6)
      updates,state=tx.update(g,state,params);pupdates,pstate=ptx.update(pg,pstate,packed)
      params=optax.apply_updates(params,updates);packed=optax.apply_updates(packed,pupdates)
      for a,b in zip(jax.tree.leaves(pack_tables(params,2)),jax.tree.leaves(packed)):
        np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)
      for first,second in ((state.mu,pstate.mu),(state.nu,pstate.nu)):
        for a,b in zip(jax.tree.leaves(pack_tables(first,2)),jax.tree.leaves(second)):
          np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)

  def test_g3_formal_budget_and_segment_widths(self):
    cfg=_init_cfg(self.tmp.name,['exp_name=LoomFormerMediumDME16G3Fused',
        'per_device_batch_size=1','max_target_length=128','loom_pallas=False','loom_splash=False'])
    model,mesh=_make_model_and_mesh(cfg);ids=jnp.ones((1,128),jnp.int32)
    with mesh,part.axis_rules(cfg.logical_axis_rules):
      shapes=jax.eval_shape(lambda k:model.init(k,ids,ids,ids,ids,ids,enable_dropout=False),jax.random.PRNGKey(0))
    flat=flatten_dict(max_utils.unbox_logicallypartioned(shapes['params']))
    total=sum(np.prod(v.shape)for v in flat.values())
    table=flat[('decoder','DMEEmbedding','embedding')]
    self.assertEqual(table.shape,(50432,3600))
    self.assertEqual(total,613669620)
    self.assertEqual(total-np.prod(table.shape)-50432*1200,371596020)
    self.assertEqual((cfg.mlp_dim,cfg.loom_last_ffn_x_dim),(2391,3788))
    for group,count in enumerate((6,6,5)):
      leaves=[v for p,v in flat.items()if f'layers_dme_{group}' in p]
      self.assertTrue(leaves)
      self.assertTrue(all(v.shape[cfg.param_scan_axis]==count for v in leaves))
    wd=flatten_dict(train.get_wd_tree(cfg,max_utils.unbox_logicallypartioned(shapes['params'])))
    self.assertEqual(sum(v==0 for p,v in wd.items()if p[-1]=='b_w'),2)
    self.assertTrue(cfg.loom_dme_pallas_read)
    self.assertEqual((cfg.steps,cfg.learning_rate_schedule_steps,cfg.eval_interval),(13500,13500,0))

  def test_three_dots_per_reader_and_all_parameter_gradients(self):
    for dtype,legacy in itertools.product(('float32','bfloat16'),(False,True)):
      with self.subTest(dtype=dtype,legacy=legacy):
        cfg=self.cfg('base_num_decoder_layers=2',f'dtype={dtype}')
        opt_cfg=self.cfg('base_num_decoder_layers=2',f'dtype={dtype}','loom_dme_fuse_projections=True','loom_dme_fuse_tables=True','loom_pallas=True',f'loom_dme_legacy_projection_layout={legacy}','loom_replicate_rank_up=true')
        model,mesh=_make_model_and_mesh(cfg);optimized,_=_make_model_and_mesh(opt_cfg)
        tok,pos,seg=self.batch()
        with mesh,part.axis_rules(cfg.logical_axis_rules):
          variables=model.init(jax.random.PRNGKey(0),tok,pos,tok,jnp.ones_like(tok),seg,enable_dropout=False)
          flat=flatten_dict(max_utils.unbox_logicallypartioned(variables['params']))
          for path,value in list(flat.items()):
            if '/dme_read_'in'/'.join(path):
              if path[-1]=='q_bar' or path[-1]=='kernel'and path[-2]in('W_rg','W_rg_bar'):
                flat[path]=jax.random.normal(jax.random.PRNGKey(len(path)),value.shape)*.03
          params=unflatten_dict(flat);packed=pack_tables(params,2)
          def loss(m,p):return jnp.mean(m.apply({'params':p},tok,pos,tok,jnp.ones_like(tok),seg,enable_dropout=False)[0])
          expected,g_expected=jax.jit(jax.value_and_grad(lambda p:loss(model,p)))(params)
          read0,write0=lp.read,lp.write
          def read(*a,**kw):return read0(*a,**kw,interpret=True)
          def write(*a,**kw):return write0(*a,**kw,interpret=True)
          with mock.patch.object(lf,'is_tpu_target',return_value=True),mock.patch.object(lp,'read',side_effect=read),mock.patch.object(lp,'write',side_effect=write):
            actual,grads=jax.jit(jax.value_and_grad(lambda p:loss(optimized,p)))(packed)
          np.testing.assert_allclose(actual,expected,rtol=1e-5 if dtype=='float32'else 1e-3,atol=2e-6 if dtype=='float32'else 1e-4)
          ref=flatten_dict(pack_tables(g_expected,2));got=flatten_dict(grads)
          self.assertEqual(ref.keys(),got.keys())
          if dtype=='float32':
            for path,value in ref.items():
              np.testing.assert_allclose(got[path],value,rtol=1e-3,atol=3e-6,err_msg='/'.join(path))
          else:
            error=sum(float(jnp.sum((got[p]-v).astype(jnp.float32)**2))for p,v in ref.items())**.5
            norm=sum(float(jnp.sum(v.astype(jnp.float32)**2))for v in ref.values())**.5
            self.assertLess(error/norm,.03)
          # Isolate the reader to count its packed gate/up/read contractions.
          lc=lf.LoomConfig.from_config(opt_cfg);mha=lf.LoomMHA(config=opt_cfg,mesh=mesh,loom_cfg=lc)
          E=jnp.ones((1,128,4,32),getattr(jnp,dtype));x=jnp.ones((1,128,128),getattr(jnp,dtype));xr=jnp.ones((1,128,64),getattr(jnp,dtype))
          reader_params=packed['decoder']['last_layer']['loom_mha']
          jaxpr=jax.make_jaxpr(lambda p:mha.apply({'params':p},E,x,xr,method=mha.dme_reads))(reader_params)
          names=primitives(jaxpr)
          self.assertEqual(names.count('dot_general'),3,names)


  def test_profiles_match_formal_rank_replication(self):
    cfg=_init_cfg(self.tmp.name,['exp_name=LoomFormerMediumDME16G6Fused','per_device_batch_size=1','max_target_length=128'])
    lc=lf.LoomConfig.from_config(cfg)
    mesh8=SimpleNamespace(shape={'fsdp':8});mesh4=SimpleNamespace(shape={'fsdp':4})
    self.assertTrue(lf.replicate_rank_up(lc,16,18,mesh8,256))
    self.assertFalse(lf.replicate_rank_up(lc,16,18,mesh4,256))
    for name in ('LoomDMEProfileBoth','LoomDMEProfileDirect','LoomDMEProfileUnfused',
                 'LoomDMEProfilePorts','LoomDMEProfileTables','LoomDMEProfileControl',
                 'LoomDMEProfileROMRead'):
      with self.subTest(profile=name):
        cfg=_init_cfg(self.tmp.name,[f'exp_name={name}','per_device_batch_size=1','max_target_length=128'])
        lc=lf.LoomConfig.from_config(cfg)
        self.assertTrue(lf.replicate_rank_up(lc,16,18,mesh4,256))
        self.assertTrue(cfg.record_training_health_metrics)
        self.assertFalse(cfg.record_internal_nn_metrics)


if __name__=='__main__':unittest.main()
