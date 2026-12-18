"""Whole-model checks for readonly ROM reuse of the unchanged RAM read primitive."""
import pathlib
import json
import tempfile
import unittest
from unittest import mock
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen import partitioning as part
from flax.traverse_util import flatten_dict, unflatten_dict
from tests import loom_dme_test as reference
from tests.loomformer_merge_test import _make_model_and_mesh
from layers import loomformer as lf
from layers import loom_pallas as lp
import max_utils

class ROMReadTest(unittest.TestCase):
  cfg = reference.DMETest.cfg
  batch = staticmethod(reference.DMETest.batch)

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    (pathlib.Path(self.tmp.name)/'loom_merge_test').mkdir()

  def tearDown(self):
    self.tmp.cleanup()

  def _check_cases(self,cases,ram_reference=False):
    original_read, original_write = lp.read, lp.write
    for dtype,overwrite,layers,groups in cases:
      with self.subTest(dtype=dtype,rope_overwrite=overwrite,layers=layers,groups=groups):
        args=[f'base_num_decoder_layers={layers}',f'loom_dme_groups={groups}',
              'loom_dme_slots=16','loom_dme_fuse_projections=True',
              'loom_dme_fuse_tables=True',f'dtype={dtype}',f'rope_overwrite={overwrite}']
        cfg=self.cfg(*args,*(['loom_pallas=True'] if ram_reference else []))
        opt_cfg=self.cfg(*args,'loom_pallas=True','loom_dme_pallas_read=True')
        model,mesh=_make_model_and_mesh(cfg);optimized,_=_make_model_and_mesh(opt_cfg)
        tok,pos,seg=self.batch()
        rom_calls=[]
        def read(*args,**kwargs):
          if args[0].shape[-2]==16:
            rom_calls.append((kwargs.get('shift'),kwargs.get('m_norm'),args[9].shape[-1]))
          kwargs['interpret']=True
          return original_read(*args,**kwargs)
        def write(*args,**kwargs):
          kwargs['interpret']=True
          return original_write(*args,**kwargs)
        with mesh,part.axis_rules(cfg.logical_axis_rules):
          variables=model.init(jax.random.PRNGKey(0),tok,pos,tok,jnp.ones_like(tok),seg,enable_dropout=False)
          initialized=optimized.init(jax.random.PRNGKey(0),tok,pos,tok,jnp.ones_like(tok),seg,enable_dropout=False)
          initial_ref=max_utils.unbox_logicallypartioned(variables['params'])
          initial_opt=max_utils.unbox_logicallypartioned(initialized['params'])
          self.assertEqual(jax.tree.structure(initial_ref),jax.tree.structure(initial_opt))
          for a,b in zip(jax.tree.leaves(initial_ref),jax.tree.leaves(initial_opt)):
            np.testing.assert_array_equal(a,b)
          flat=flatten_dict(max_utils.unbox_logicallypartioned(variables['params']))
          for index,(path,value) in enumerate(list(flat.items())):
            if '/dme_read_' not in '/'.join(path):
              continue
            # Exercise learned, distinct static ports and token-dependent gates.
            key=jax.random.fold_in(jax.random.PRNGKey(71),index)
            if path[-1]=='q_bar':
              flat[path]=jax.random.normal(key,value.shape)*.03
            elif path[-1]=='kernel' and path[-2] in ('W_rg','W_rg_bar'):
              flat[path]=jax.random.normal(key,value.shape)*.001
            elif path[-1] in ('b_rg','b_rg_bar'):
              flat[path]=value+jax.random.normal(key,value.shape)*.2
          params=unflatten_dict(flat)
          def loss(m,p):return jnp.mean(m.apply({'params':p},tok,pos,tok,jnp.ones_like(tok),seg,enable_dropout=False)[0])
          with mock.patch.object(lf,'is_tpu_target',return_value=True),mock.patch.object(lp,'read',side_effect=read),mock.patch.object(lp,'write',side_effect=write):
            expected,g_ref=jax.jit(jax.value_and_grad(lambda p:loss(model,p)))(params)
            actual,g_opt=jax.jit(jax.value_and_grad(lambda p:loss(optimized,p)))(params)
          self.assertTrue(rom_calls,'ROM silently fell back to JAX')
          self.assertTrue(all(v==(None,None,1)for v in rom_calls),rom_calls)
          self.assertEqual(jax.tree.structure(g_ref),jax.tree.structure(g_opt))
          ref=jax.tree.leaves(g_ref);got=jax.tree.leaves(g_opt)
          self.assertTrue(all(np.isfinite(v).all()for v in got))
          norm=sum(float(jnp.sum(v.astype(jnp.float32)**2))for v in ref)**.5
          error=sum(float(jnp.sum((a.astype(jnp.float32)-b.astype(jnp.float32))**2))for a,b in zip(ref,got))**.5
          print(json.dumps(dict(dtype=dtype,rope_overwrite=overwrite,reference='pallas_ram' if ram_reference else 'native',loss_native=float(expected),
                                loss_rom_kernel=float(actual),gradient_relative_l2=error/norm)),flush=True)
          if dtype=='float32':
            np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=2e-6)
            for(path,a),b in zip(jax.tree.leaves_with_path(g_ref),got):
              np.testing.assert_allclose(a,b,rtol=8e-4,atol=3e-6,err_msg=jax.tree_util.keystr(path))
          else:
            np.testing.assert_allclose(actual,expected,rtol=1e-3,atol=1e-4)
            self.assertLess(error/norm,.02)
          word_grad=flatten_dict(g_opt)
          self.assertTrue(any('/DMEEmbedding/'in'/'.join(p)and p[-1]=='embedding'and float(jnp.linalg.norm(v))>0 for p,v in word_grad.items()))

  def test_full_model_forward_and_all_gradients(self):
    self._check_cases([('float32',False,2,2),('float32',True,2,2),('bfloat16',False,2,2)])

  def test_three_groups_scanned_forward_and_all_gradients(self):
    self._check_cases([('float32',False,6,3)])

  def test_three_groups_bfloat16_rom_parity(self):
    # Match the formal RAM backend, so this isolates the ROM implementation.
    self._check_cases([('bfloat16',False,6,3)],ram_reference=True)

if __name__=='__main__':unittest.main()
