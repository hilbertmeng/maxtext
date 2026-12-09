"""Read-only same-checkpoint C256/Splash MHA numerical audit.

Run against a sealed runtime checkout. Keeps formal width, heads, RoPE and T4096;
uses one sequence/device, not the formal distributed train graph. This tests
single-batch numerical equivalence, not accumulated retraining effects.
The 2x2 is attention kernel (C256/Splash) x CE input dtype (BF16/FP32).
The old control ignored cast_logits_to_fp32; modern OutputHead honors it.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, json, os
from pathlib import Path
import sys, time


def c256_attention(query, key, value, segments, *, chunk=256, fp32_softmax=False,
                   soft_cap=0., mask_value=-2.3819763e38):
  """Exact legacy control's chunked BF16-logits/softmax/AV operations."""
  import jax
  import jax.numpy as jnp
  b,t,n,d=query.shape
  if t % chunk: raise ValueError('query chunk must divide sequence length')
  source=jnp.arange(t)[None,:]
  def block(index):
    lo=index*chunk
    q=jax.lax.dynamic_slice_in_dim(query,lo,chunk,axis=1)
    valid=(source <= (lo+jnp.arange(chunk))[:,None])[None]
    if segments is not None:
      s=jax.lax.dynamic_slice_in_dim(segments,lo,chunk,axis=1)
      valid=valid & (s[:,:,None]==segments[:,None,:])
    logits=jnp.einsum('bqnd,bsnd->bnqs',q,key)
    if soft_cap:logits=jnp.tanh(logits/soft_cap)*soft_cap
    logits=jnp.where(valid[:,None],logits,mask_value)
    if fp32_softmax:logits=logits.astype(jnp.float32)
    alpha=jax.nn.softmax(logits,axis=-1)
    return jnp.einsum('bnqs,bsnd->bqnd',alpha,value)
  out=jax.lax.map(block,jnp.arange(t//chunk))
  return out.transpose(1,0,2,3,4).reshape(b,t,n,d)


@contextlib.contextmanager
def attention_mode(mode):
  from layers import attentions
  original=attentions.AttentionOp.tpu_flash_attention
  if mode=='splash':yield;return
  def replacement(self,q,k,v,segments,attn_logits_soft_cap=None):
    return c256_attention(q,k,v,segments,fp32_softmax=mode=='c256_fp32_softmax',
                          soft_cap=attn_logits_soft_cap or 0.,
                          mask_value=attentions.DEFAULT_MASK_VALUE)
  attentions.AttentionOp.tpu_flash_attention=replacement
  try:yield
  finally:attentions.AttentionOp.tpu_flash_attention=original


def main():
  p=argparse.ArgumentParser(description=__doc__)
  for k in ('runtime-dir','cohort','output'):p.add_argument('--'+k,type=Path,required=True)
  p.add_argument('--checkpoint',required=True);p.add_argument('--gate',action='store_true')
  p.add_argument('--mlp-width',type=int,required=True);p.add_argument('--sequences',type=int,default=32)
  a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
  os.chdir(a.runtime_dir);sys.path.insert(0,str(a.runtime_dir/'MaxText'))
  sys.path.insert(0,str(Path(__file__).parent))
  import jax,jax.numpy as jnp,numpy as np
  from flax import linen as nn
  from flax.core import unfreeze
  import max_utils,pyconfig
  from layers.models import Transformer
  from h_write_balance_probe import restore_params
  assert jax.process_count()==1
  (a.output/'config'/'mha-kernel-audit').mkdir(parents=True,exist_ok=True)
  cfg=pyconfig.initialize([None,'MaxText/configs/base.yml'],
      exp_class='MHAMediumPropHeadGateTruePile',run_name='mha-kernel-audit',
      base_output_directory=str(a.output/'config')+'/',enable_checkpointing=False,
      only_eval=True,dataset_type='synthetic',target_train_batch_size=None,
      per_device_batch_size=1.,base_mlp_dim=a.mlp_width,mha_head_gate=a.gate,
      max_target_length=4096,max_prefill_predict_length=4096,
      record_internal_nn_metrics=False,record_training_health_metrics=False,
      jax_cache_dir='',log_config=False)
  assert cfg.emb_dim==1200 and cfg.head_dim==75 and cfg.num_query_heads==16 and cfg.num_decoder_layers==18
  assert not cfg.qk_norm and cfg.remat_policy=='full' and cfg.attention=='flash'
  mesh=jax.sharding.Mesh(max_utils.create_device_mesh(cfg),cfg.mesh_axes)
  model=Transformer(cfg,mesh,quant=None)
  with np.load(a.cohort)as f:
    cohort={k:f[k][:a.sequences]for k in ['inputs','inputs_position','inputs_segmentation','targets','targets_segmentation']}
  assert cohort['inputs'].shape==(a.sequences,4096)
  hashes=[hashlib.sha256(x.tobytes()).hexdigest()for x in cohort['inputs']]
  def loss(params,batch):
    ce,_,_=model.apply(params,batch['inputs'],batch['inputs_position'],
        decoder_segment_ids=batch['inputs_segmentation'],
        decoder_target_tokens=batch['targets'],decoder_target_mask=batch['targets_segmentation'],
        enable_dropout=False)
    mask=batch['targets_segmentation']!=0
    return jnp.sum(ce.astype(jnp.float32)*mask)/jnp.maximum(1,jnp.sum(mask))
  result=dict(checkpoint=a.checkpoint,gate=a.gate,mlp_width=a.mlp_width,
      geometry=dict(layers=18,D=1200,heads=16,head_dim=75,T=4096,batch=1),
      cohort_sha256=hashlib.sha256(a.cohort.read_bytes()).hexdigest(),sequence_hashes=hashes,
      reference_legacy_commit='0d31a3d4f2df68885d5c6e3d61cceeb8986adf2f',
      runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),modes={})
  with mesh,nn.partitioning.axis_rules(cfg.logical_axis_rules):
    print('RESTORE_BEGIN',a.checkpoint,flush=True)
    params=jax.device_put(unfreeze(nn.unbox(restore_params(a.checkpoint))),jax.sharding.SingleDeviceSharding(jax.devices()[0]))
    jax.block_until_ready(params);print('RESTORE_OK',flush=True)
    @jax.jit
    def stats(g,r):
      g=g.astype(jnp.float32);r=r.astype(jnp.float32)
      den=jnp.sum(r*r)
      return jnp.stack([jnp.sqrt(jnp.sum(g*g)),jnp.sqrt(den),jnp.sqrt(jnp.sum((g-r)**2)/jnp.maximum(den,1.e-30)),jnp.max(jnp.abs(g-r))])
    ref_grads=None;reference_losses=None
    variants=[('splash',True),('c256_bf16',True),('splash',False),('c256_bf16',False)]
    for kernel,ce_fp32 in variants:
      mode=kernel+('_ce_fp32'if ce_fp32 else'_ce_bf16')
      cfg.get_keys()['cast_logits_to_fp32']=ce_fp32
      start=time.monotonic()
      # Distinct Python callable identities force retracing after each static
      # kernel hook / CE setting. Re-jitting the same loss can reuse its cache.
      def variant_loss(params,batch):
        print('VARIANT_TRACE',mode,'cast_logits_to_fp32',cfg.cast_logits_to_fp32,flush=True)
        return loss(params,batch)
      with attention_mode(kernel):
        forward=jax.jit(variant_loss);backward=jax.jit(jax.value_and_grad(variant_loss))
        values=[]
        for i in range(a.sequences):
          batch={k:jnp.asarray(v[i:i+1])for k,v in cohort.items()}
          values.append(float(forward(params,batch)))
          if i==0:print('FIRST_FORWARD',mode,values[-1],flush=True)
        first={k:jnp.asarray(v[:1])for k,v in cohort.items()}
        value,grads=backward(params,first);jax.block_until_ready(grads)
      if ref_grads is None:ref_grads=grads;reference_losses=values
      records={}
      for (path,g),(_,ref)in zip(jax.tree.leaves_with_path(grads),jax.tree.leaves_with_path(ref_grads)):
        # Reduce on device; never transfer full gradient matrices to the host.
        records[jax.tree_util.keystr(path)]=np.asarray(stats(g,ref)).tolist()
      delta=np.asarray(values)-reference_losses
      result['modes'][mode]=dict(losses=values,mean_loss=float(np.mean(values)),
          delta_vs_splash_mean=float(delta.mean()),delta_vs_splash_min=float(delta.min()),
          delta_vs_splash_max=float(delta.max()),first_gradient_loss=float(value),
          gradients=records,seconds=time.monotonic()-start)
      (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
      print('MODE_COMPLETE',mode,result['modes'][mode]['mean_loss'],result['modes'][mode]['delta_vs_splash_mean'],flush=True)
  print('PROBE_COMPLETE',a.output/'result.json',flush=True)


if __name__=='__main__':main()
