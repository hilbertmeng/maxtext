"""Metadata-only FSDP=8 audit; run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""
import json
from pathlib import Path
import sys
import tempfile
import jax
sys.path.insert(0,'MaxText');sys.path.insert(0,'MaxText/tests')
import train
import max_utils
from loomformer_merge_test import _init_cfg

with tempfile.TemporaryDirectory() as tmp:
  (Path(tmp)/'loom_merge_test').mkdir()
  cfg=_init_cfg(tmp,['exp_name=LoomFormerMediumDME16G6Fused','max_target_length=128','loom_pallas=False','loom_splash=False'])
  rng,_,_,mesh,model,_,tx=train.setup_mesh_and_model(cfg)
  abstract,annotations,shardings=max_utils.get_abstract_state(model,tx,cfg,rng,mesh)
  shapes=dict((jax.tree_util.keystr(p),v.shape) for p,v in jax.tree.leaves_with_path(abstract))
  found=[]
  for path,value in jax.tree.leaves_with_path(shardings):
    key=jax.tree_util.keystr(path)
    if 'DMEEmbedding' not in key:continue
    assert shapes[key]==(50432,7200),(key,shapes[key])
    assert value.mesh.size==8 and not value.is_fully_replicated,(key,value)
    assert 'fsdp'in str(value.spec),(key,value.spec)
    assert len(set(map(str,value.devices_indices_map(shapes[key]).values())))==8
    found.append(dict(path=key,shape=shapes[key],spec=str(value.spec),mesh_size=value.mesh.size))
  assert len(found)==3,found  # Weight and both Adam moments.
  print('DME_SHARDING_OK '+json.dumps(found))
