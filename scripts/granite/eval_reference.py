"""Score pinned Granite 3.1 Base anchors on the full fixed holdout, with no optimizer."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax.linen import partitioning

import granite_checkpoint
import loomformer_merge_test as setup
import max_utils
import train

VALID_SHA = 'd56a291ed971e613cfde4221737f19f853e19dbcba9ae8aab845b78285e2d239'
TOK_SHA = 'd3b4df07a0ce3940b15c77e2ea17ab5627ca0c4bf982d2eb37966aea0a81c918'
REFS = {
    '1b': ('ibm-granite/granite-3.1-1b-a400m-base', '408b6e90baab8cf24f4aa9f8e19703ffa0a53b29'),
    '3b': ('ibm-granite/granite-3.1-3b-a800m-base', 'd4dd87aa3a6c201bc374851d7d7ff4cf39a0b82a'),
}


def make_reference(root, size, tmp, length, fp32):
  meta = json.loads((root/'config.json').read_text())
  assert hashlib.sha256((root/'tokenizer.json').read_bytes()).hexdigest() == TOK_SHA
  assert meta['hidden_size'] == 64*meta['num_attention_heads']
  assert (meta['vocab_size'], meta['num_key_value_heads'], meta['num_experts_per_tok'],
          meta['intermediate_size'], meta['tie_word_embeddings'], meta['attention_multiplier'],
          meta['embedding_multiplier'],meta['residual_multiplier'],meta['logits_scaling'],
          meta['rms_norm_eps']) == (49152,8,8,512,True,1/64,12.,.22,6.,1e-6)
  overrides = ['exp_name=Granite31Base10B','only_eval=True','per_device_batch_size=1','eval_per_device_batch_size=1',
               f'max_target_length={length}',"base_emb_dim="+str(meta['hidden_size']),
               "base_num_decoder_layers="+str(meta['num_hidden_layers']),"num_experts="+str(meta['num_local_experts']),
               "base_num_query_heads="+str(meta['num_attention_heads']),"rope_theta="+str(float(meta['rope_theta'])),
               "rope_max_timescale="+str(int(meta['rope_theta']))]
  if fp32:
    overrides.extend(['dtype=float32','loom_splash=False','loom_pallas=False'])
  cfg = setup._init_cfg(tmp, overrides)
  assert cfg.only_eval and cfg.granite_arm == 'base' and jax.device_count()==1
  model, mesh = setup._make_model_and_mesh(cfg)
  tree = jax.eval_shape(lambda k:train.model_init(model,cfg,k), jax.random.PRNGKey(0))
  params = granite_checkpoint.load(max_utils.unbox_logicallypartioned(tree),root,a800m=size=='3b')
  n = sum(v.size for v in jax.tree.leaves(params))
  assert n == json.loads((root/'model.safetensors.index.json').read_text())['metadata']['total_size']//2
  print(size, 'num_params',n,'theta',cfg.rope_theta,'layers',cfg.num_decoder_layers,flush=True)
  return cfg,model,mesh,params,n


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--base', type=Path, required=True)
  parser.add_argument('--size', choices=REFS, required=True)
  parser.add_argument('--data', type=Path)
  parser.add_argument('--out', type=Path)
  parser.add_argument('--golden', type=Path, help='CPU FP32 check against a local HF logits NPZ')
  parser.add_argument('--resume-gcs', help='One GCS prefix for this paired probe, saved in 128-row blocks')
  args = parser.parse_args()
  with tempfile.TemporaryDirectory() as tmp:
    Path(tmp,'loom_merge_test').mkdir()
    cfg,model,mesh,p,n = make_reference(args.base,args.size,tmp,64 if args.golden else 4096,bool(args.golden))
    with mesh, partitioning.axis_rules(cfg.logical_axis_rules):
      if args.golden:
        golden = np.load(args.golden)
        tokens = jnp.asarray(golden['tokens'])
        logits = jax.jit(lambda v,t:model.apply(v,t,jnp.arange(t.shape[1])[None],None,None,jnp.ones_like(t)))(p,tokens)
        diff = np.abs(np.array(logits)-golden['logits'])
        print('HF parity',float(diff.max()),float(diff.mean()),np.mean(logits.argmax(-1)==golden['logits'].argmax(-1)))
        np.testing.assert_array_equal(logits.argmax(-1),golden['logits'].argmax(-1))
        assert diff.max() < .001
        return
      import tensorflow as tf
      assert hashlib.sha256(args.data.read_bytes()).hexdigest()==VALID_SHA
      rows=np.asarray([tf.train.Example.FromString(r).features.feature['input_ids'].int64_list.value
                       for r in tf.compat.v1.io.tf_record_iterator(str(args.data))],dtype=np.int32)
      assert rows.shape==(1024,4097) and rows.min()>=0 and rows.max()<49152

      @jax.jit
      def score(v,row):
        mask=jnp.ones_like(row[:,:-1])
        ce,_,correct,_,_,_,_,metrics = model.apply(v,row[:,:-1],jnp.arange(4096)[None],row[:,1:],mask,
                                                   decoder_segment_ids=mask,enable_dropout=False)
        return dict(ce=ce/4096,accuracy=correct/4096,**metrics)

      results=[]
      start=time.monotonic()
      prefix=None
      if args.resume_gcs:
        from google.cloud import storage
        from google.api_core.exceptions import PreconditionFailed
        name,prefix=args.resume_gcs.removeprefix('gs://').rstrip('/').split('/',1)
        bucket=storage.Client().bucket(name)
      # Exact diagnostic cohort first. Preserve the original row order in the complete results.
      ids = np.random.default_rng(1125).permutation(len(rows))[:32]
      digest = hashlib.sha256(rows[ids].tobytes()).hexdigest()
      assert digest == "3b3d5ec9ddcd25769c5a5afe29dea77ba64d81aea3856113b72a5fad83d2781a"
      early = {}
      for i in ids:
        vals = jax.device_get(score(p,rows[i][None]))
        assert all(np.isfinite(v) for v in vals.values())
        early[int(i)] = {k:float(v) for k,v in vals.items()}
      cohort=dict(sha256=digest,ids=ids.tolist(),model=REFS[args.size][0],revision=REFS[args.size][1],
                  targets=32*4096,rows=list(early.values()))
      if prefix:
        bucket.blob(f'{prefix}/{args.size}-32.json').upload_from_string(json.dumps(cohort),checksum='crc32c')
      args.out.with_name(args.out.stem+'-32.json').write_text(json.dumps(cohort))
      print('FIRST_STEP cohort32',args.size,np.mean([r['ce'] for r in early.values()]),flush=True)
      for i,row in enumerate(rows):
        if prefix and i%128==0:
          key = dict(model=REFS[args.size][0],revision=REFS[args.size][1],sha256=VALID_SHA,
                     start=i,dtype=str(cfg.dtype),kind=jax.devices()[0].device_kind)
          blob = bucket.blob(f'{prefix}/parts/{args.size}-{i:04}.json')
          if blob.exists():
            part = json.loads(blob.download_as_bytes())
            assert part['key']==key and len(part['rows'])==128 and len(results)==i
            results.extend(part['rows'])
            print('RESUMED',args.size,len(results),flush=True)
        if len(results)>i:
          continue
        if i in early:
          results.append(early[i])
        else:
          values=jax.device_get(score(p,row[None]))
          assert all(np.isfinite(v) for v in values.values())
          results.append({k:float(v) for k,v in values.items()})
        if prefix and (i+1)%128==0:
          part=dict(key=key,rows=results[-128:])
          try:
            blob.upload_from_string(json.dumps(part),if_generation_match=0,checksum='crc32c')
          except PreconditionFailed:
            assert json.loads(blob.download_as_bytes()) == part
        if i==0 or (i+1)%128==0:
          print('FIRST_STEP' if not i else 'progress',i+1,round(time.monotonic()-start,2),
                np.mean([r['ce'] for r in results]),flush=True)
      avg = {k:float(np.mean([r[k] for r in results])) for k in ('ce','accuracy')}
      report = dict(model=REFS[args.size][0],revision=REFS[args.size][1],params=n,sha256=VALID_SHA,targets=rows.size-len(rows),
                    device=str(jax.devices()[0]),dtype=str(cfg.dtype),averages=avg,rows=results)
      args.out.write_text(json.dumps(report))
      print('REFERENCE_OK',args.size,avg,flush=True)


if __name__=='__main__':
  main()
