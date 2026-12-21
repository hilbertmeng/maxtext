"""Segment ROM isolation, active budget, WD and native/fused complete gradients."""
import dataclasses
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.linen import partitioning as part
from flax.traverse_util import flatten_dict

sys.path.insert(0, 'MaxText')
sys.path.insert(0, 'MaxText/tests')
import max_utils
import train
from layers import loomformer as lf
from layers import loom_pallas as lp
from loomformer_merge_test import _init_cfg, _make_model_and_mesh


class DMETest(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    (Path(self.tmp.name) / 'loom_merge_test').mkdir()

  def tearDown(self):
    self.tmp.cleanup()

  def cfg(self, *more):
    return _init_cfg(self.tmp.name, [
        'exp_name=LoomFormerMediumDME16G6', 'base_emb_dim=128',
        'base_num_query_heads=4', 'base_num_kv_heads=4', 'head_dim=32',
        'base_mlp_dim=128', 'base_num_decoder_layers=4', 'vocab_size=64',
        'loom_d_k=8', 'loom_d_r=64', 'loom_rope_dim=8', 'loom_ffn_m_dim=64',
        'loom_last_ffn_x_dim=128', 'loom_dme_slots=4', 'loom_dme_groups=2',
        'max_target_length=128', 'per_device_batch_size=1',
        'dtype=float32', 'weight_dtype=float32', 'remat_policy=none',
        'loom_splash=False', 'loom_pallas=False', *more])

  @staticmethod
  def batch():
    tok = jax.random.randint(jax.random.PRNGKey(7), (1, 128), 1, 64)
    pos = jnp.tile(jnp.arange(64), 2)[None]
    seg = jnp.repeat(jnp.array([[1, 2]]), 64, axis=1)
    return tok, pos, seg

  def test_budget_and_formal_contract(self):
    cfg = _init_cfg(self.tmp.name, ['exp_name=LoomFormerMediumDME16G6',
        'per_device_batch_size=1', 'max_target_length=128', 'loom_pallas=False', 'loom_splash=False'])
    model, mesh = _make_model_and_mesh(cfg)
    tok = jnp.ones((1, 128), jnp.int32)
    with mesh, part.axis_rules(cfg.logical_axis_rules):
      shape = jax.eval_shape(lambda key: model.init({'params': key}, tok,
          jnp.arange(128)[None], tok, tok, tok, enable_dropout=False), jax.random.PRNGKey(0))
    params = max_utils.unbox_logicallypartioned(shape['params'])
    flat = flatten_dict(params)
    count = lambda pred: sum(np.prod(v.shape) for p,v in flat.items() if pred('/'.join(p)))
    total = count(lambda _:True)
    tables = count(lambda p:'/DMEEmbed_' in p and p.endswith('/embedding'))
    self.assertEqual(tables, 363110400)
    self.assertEqual(total, 795224868)
    self.assertEqual(total-tables, 432112228+2240)
    self.assertEqual(sum('/DMEEmbed_' in '/'.join(p) and p[-1]=='b_w' for p in flat), 5)
    self.assertEqual(count(lambda p:'/dme_read_' in p), 7522560)
    self.assertEqual(count(lambda p:'/DMEEmbed_' in p and not p.endswith('/embedding')), 450080)
    cfg = _init_cfg(self.tmp.name, ['exp_name=LoomFormerMediumDME16G6'])
    self.assertEqual((cfg.mlp_dim,cfg.loom_last_ffn_x_dim), (2387,3781))
    self.assertEqual((cfg.steps,cfg.learning_rate_schedule_steps), (13500,13500))
    self.assertTrue(cfg.scan_layers and cfg.loom_pallas and cfg.loom_splash)
    self.assertFalse(cfg.qk_norm or cfg.loom_mha_head_gate or cfg.record_internal_nn_metrics)
    self.assertEqual(cfg.eval_interval, 0)
    self.assertTrue(cfg.record_training_health_metrics)
    self.assertEqual(cfg.compare_runs, ['LoomFormerMedium'])

  def test_segment_rom_isolation_initialization_wd_and_context_gradient(self):
    cfg=self.cfg();lc=lf.LoomConfig.from_config(cfg);_,mesh=_make_model_and_mesh(cfg)
    ids=jnp.array([[1,2,1,3]],jnp.int32);x=jax.random.normal(jax.random.PRNGKey(1),(1,4,128))
    for contextual in (False,True):
      bank=lf.DeepMatrixEmbedding(cfg,lc,contextual=contextual,name='DMEEmbed_1'if contextual else'DMEEmbed_0')
      with mesh,part.axis_rules(cfg.logical_axis_rules):
        vars=bank.init(jax.random.PRNGKey(2),ids,x)
        output=bank.apply(vars,ids,x)
        matrix=vars['params']['embedding'].value[ids].reshape((1,4,4,32))
        if contextual:
          kernel=vars['params']['W_c']['kernel'].value
          q=lf.rms_norm_unit(lf.rms_norm_unit(x,cfg.normalization_layer_epsilon)@kernel,cfg.normalization_layer_epsilon)
          rows=lf.rms_norm_unit(matrix,cfg.normalization_layer_epsilon)
          gates=jax.nn.sigmoid(jnp.einsum('btkd,btd->btk',rows,q)/np.sqrt(32))
          matrix=matrix*gates[...,None]
          np.testing.assert_array_equal(vars['params']['b_w'].value,0)
        reference=lf.m_norm(matrix,cfg.normalization_layer_epsilon)
        np.testing.assert_allclose(output,reference,rtol=2e-6,atol=2e-6)
        # No MShift: modifying another token never moves its table entry here.
        changed=bank.apply(vars,ids.at[0,0].set(4),x)
        np.testing.assert_array_equal(changed[:,1:],output[:,1:])
        weights=jnp.arange(output.size,dtype=jnp.float32).reshape(output.shape)/output.size
        grads=jax.grad(lambda p:jnp.sum(bank.apply({'params':p},ids,x)*weights))(vars['params'])
        self.assertGreater(float(jnp.linalg.norm(grads['embedding'].value)),0)
        np.testing.assert_array_equal(grads['embedding'].value[0],0)
        if contextual:
          self.assertGreater(float(jnp.linalg.norm(grads['W_c']['kernel'].value)),0)
          self.assertGreater(float(jnp.linalg.norm(grads['b_w'].value)),0)
    model,_=_make_model_and_mesh(cfg);tok,pos,seg=self.batch()
    with mesh,part.axis_rules(cfg.logical_axis_rules):
      variables=model.init(jax.random.PRNGKey(0),tok,pos,tok,jnp.ones_like(tok),seg,enable_dropout=False)
    params=max_utils.unbox_logicallypartioned(variables['params']);flat=flatten_dict(params)
    for p,v in flat.items():
      if '/dme_read_'in'/'.join(p) and p[-1]=='q_bar':np.testing.assert_array_equal(v,0)
    wd=flatten_dict(train.get_wd_tree(cfg,params));biases=[(p,v)for p,v in wd.items()if p[-1]=='b_w']
    self.assertEqual(len(biases),1)
    self.assertTrue(all(v==0 for p,v in biases))
    self.assertTrue(all(v==cfg.adam_weight_decay for p,v in wd.items()if 'DMEEmbed_'in'/'.join(p)and p[-1]in('embedding','kernel')))
    banks=[v for p,v in flat.items()if 'DMEEmbed_'in'/'.join(p)and p[-1]=='embedding']
    self.assertFalse(np.array_equal(*banks))

  def test_segment_lookup_once_rom_carry_readonly_and_causal_prefix(self):
    cfg=self.cfg();model,mesh=_make_model_and_mesh(cfg);tok,pos,seg=self.batch()
    with mesh,part.axis_rules(cfg.logical_axis_rules):
      variables=model.init(jax.random.PRNGKey(0),tok,pos,tok,jnp.ones_like(tok),seg,enable_dropout=False)
      calls=[]
      def intercept(next_fun,args,kwargs,context):
        if isinstance(context.module,lf.DeepMatrixEmbedding)and context.method_name=='__call__':calls.append(context.module.name)
        return next_fun(*args,**kwargs)
      with nn.intercept_methods(intercept):
        original=model.apply(variables,tok,pos,None,None,enable_dropout=False,decoder_segment_ids=seg)
      self.assertEqual(calls,['DMEEmbed_0','DMEEmbed_1'])
      altered=model.apply(variables,tok.at[:,64:].set(5),pos,None,None,enable_dropout=False,decoder_segment_ids=seg)
      np.testing.assert_array_equal(original[:,:64],altered[:,:64])
      lc=lf.LoomConfig.from_config(cfg);layer=lf.LoomDecoderLayer(cfg,mesh,loom_cfg=lc)
      x=jnp.ones((1,128,128))*.01;M=jnp.ones((1,128,8,32));E=jax.random.normal(jax.random.PRNGKey(5),(1,128,4,32))
      lv=layer.init(jax.random.PRNGKey(4),(x,M,E),seg,pos,True)
      carry,_=layer.apply(lv,(x,M,E),seg,pos,True)
      np.testing.assert_array_equal(carry[2],E)
      self.assertGreater(float(jnp.max(jnp.abs(carry[1]-M))),0)

  def test_native_pallas_complete_parameter_gradients(self):
    original_read,original_write=lp.read,lp.write
    def read(*args,**kwargs):return original_read(*args,**kwargs,interpret=True)
    def write(*args,**kwargs):return original_write(*args,**kwargs,interpret=True)
    for overwrite in (False,True):
      with self.subTest(rope_overwrite=overwrite):
        cfg=self.cfg(f'rope_overwrite={overwrite}');fused_cfg=self.cfg(f'rope_overwrite={overwrite}','loom_pallas=True')
        model,mesh=_make_model_and_mesh(cfg);fused,_=_make_model_and_mesh(fused_cfg);tok,pos,seg=self.batch()
        with mesh,part.axis_rules(cfg.logical_axis_rules):
          variables=model.init(jax.random.PRNGKey(0),tok,pos,tok,jnp.ones_like(tok),seg,enable_dropout=False)
          # Exercise nonzero static E ports too, independent of the zero-init contract.
          params=max_utils.unbox_logicallypartioned(variables['params']);flat=flatten_dict(params)
          from flax.traverse_util import unflatten_dict
          for p,v in list(flat.items()):
            if '/dme_read_'in'/'.join(p)and p[-1]=='q_bar':flat[p]=jax.random.normal(jax.random.PRNGKey(len(p)),v.shape)*.03
          params=unflatten_dict(flat)
          def loss(m,p):return jnp.mean(m.apply({'params':p},tok,pos,tok,jnp.ones_like(tok),seg,enable_dropout=False)[0])
          expected,g_expected=jax.jit(jax.value_and_grad(lambda p:loss(model,p)))(params)
          with mock.patch.object(lf,'is_tpu_target',return_value=True),mock.patch.object(lp,'read',side_effect=read),mock.patch.object(lp,'write',side_effect=write):
            actual,grads=jax.jit(jax.value_and_grad(lambda p:loss(fused,p)))(params)
          np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=2e-6)
          for (p,ref),value in zip(jax.tree.leaves_with_path(g_expected),jax.tree.leaves(grads)):
            self.assertTrue(np.isfinite(value).all(),jax.tree_util.keystr(p))
            np.testing.assert_allclose(value,ref,rtol=8e-4,atol=3e-6,err_msg=jax.tree_util.keystr(p))
          interesting=[float(jnp.linalg.norm(v))for p,v in jax.tree.leaves_with_path(grads)if 'DMEEmbed_'in jax.tree_util.keystr(p)]
          self.assertTrue(interesting and all(v>0 for v in interesting))

  def test_bfloat16_fused_training_and_table_update(self):
    cfg = self.cfg('base_num_decoder_layers=2', 'dtype=bfloat16')
    fused_cfg = self.cfg('base_num_decoder_layers=2', 'dtype=bfloat16', 'loom_pallas=True')
    init_rng, _, _, mesh, model, _, tx = train.setup_mesh_and_model(cfg)
    state, _, _, _ = max_utils.setup_training_state(model, None, tx, cfg, init_rng, mesh, None)
    fused, _ = _make_model_and_mesh(fused_cfg)
    tok, pos, seg = self.batch()
    batch = dict(inputs=tok, inputs_position=pos, inputs_segmentation=seg,
                 targets=jnp.roll(tok,-1,axis=1), targets_position=pos, targets_segmentation=seg)
    original_read, original_write = lp.read, lp.write
    def read(*args, **kwargs): return original_read(*args, **kwargs, interpret=True)
    def write(*args, **kwargs): return original_write(*args, **kwargs, interpret=True)
    with mesh, part.axis_rules(cfg.logical_axis_rules):
      def loss(m, p):
        return jnp.mean(m.apply(p,tok,pos,tok,jnp.ones_like(tok),seg,enable_dropout=False)[0])
      native_loss, native_grad = jax.jit(jax.value_and_grad(lambda p: loss(model,p)))(state.params)
      with mock.patch.object(lf,'is_tpu_target',return_value=True), mock.patch.object(lp,'read',side_effect=read), mock.patch.object(lp,'write',side_effect=write):
        fused_loss, fused_grad = jax.jit(jax.value_and_grad(lambda p: loss(fused,p)))(state.params)
      np.testing.assert_allclose(fused_loss, native_loss, rtol=1e-3, atol=1e-4)
      # FP32 complete-gradient parity is tested above. BF16 moves a rounding site
      # at the packed query sum, so compare its total gradient error as well.
      ref = jax.tree.leaves(native_grad); got = jax.tree.leaves(fused_grad)
      norm = sum(float(jnp.sum(v.astype(jnp.float32)**2)) for v in ref)**.5
      error = sum(float(jnp.sum((a.astype(jnp.float32)-b.astype(jnp.float32))**2)) for a,b in zip(ref,got))**.5
      self.assertLess(error/norm, .02)
      step = jax.jit(lambda s: train.train_step(model,cfg,None,s,batch,jax.random.PRNGKey(99)))
      s1, _ = step(state)
      s2, metrics = step(s1)  # step0 has zero LR; step1 must actually learn ROM.
      self.assertEqual(int(s2.step),2)
      self.assertTrue(np.isfinite(float(metrics['scalar']['learning/raw_grad_norm'])))
      before=flatten_dict(max_utils.unbox_logicallypartioned(s1.params))
      after=flatten_dict(max_utils.unbox_logicallypartioned(s2.params))
      for path, value in before.items():
        if 'DMEEmbed_' in '/'.join(path) and path[-1]=='embedding':
          self.assertGreater(float(jnp.linalg.norm(after[path]-value)),0)

  def test_config_validation(self):
    lc=lf.LoomConfig()
    with self.assertRaisesRegex(ValueError,'positive integers'):dataclasses.replace(lc,loom_dme_enabled=True,loom_dme_slots=0).validate(16,75,1200)
    with self.assertRaisesRegex(ValueError,'Llama/Splash'):dataclasses.replace(lc,loom_dme_enabled=True,loom_backbone='pythia').validate(16,75,1200)


if __name__=='__main__':unittest.main()
