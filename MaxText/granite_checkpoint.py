"""Load pinned Granite Base into the native scanned tree only on a fresh start."""
import contextlib
import hashlib
import json
from pathlib import Path
import tempfile

import jax
from safetensors import safe_open
import numpy as np

SHARDS = {
    'model-00001-of-00002.safetensors': '6933b6375074dc6cc4c0b98c9e126cd5fc899ef0cd80db0a932a232c6393c9cd',
    'model-00002-of-00002.safetensors': '271870f88e36f28ca87e86e11fa971b0b3e268fb9ac4495d42c66fdd1bc9d060',
}
# ibm-granite/granite-3.1-3b-a800m-base at d4dd87aa3a6c201bc374851d7d7ff4cf39a0b82a.
A800M_SHARDS = {
    'model-00001-of-00002.safetensors': 'bc37c61db3b08c0ea0fe5df20cef994060ee84801c2c843d920b88d616e1f425',
    'model-00002-of-00002.safetensors': '13ea399d25de5d60cef80a58e3c7e490f8b317542e0967735d0d425bcc588369',
}
KEYS = {
    'wi': 'block_sparse_moe.input_linear',
    'wo': 'block_sparse_moe.output_linear',
    'router': 'block_sparse_moe.router.layer',
    'ln1': 'input_layernorm',
    'ln2': 'post_attention_layernorm',
    **{'original_'+s: 'self_attn.'+s+'_proj' for s in 'qkvo'},
}


@contextlib.contextmanager
def model_files(root, shards=SHARDS):
  if not str(root).startswith('gs://'):
    yield Path(root)
    return
  from google.cloud import storage
  bucket, prefix = root[5:].split('/', 1)
  source = storage.Client().bucket(bucket)
  with tempfile.TemporaryDirectory(prefix='granite31-') as work:
    for shard in shards:
      source.blob(prefix+'/'+shard).download_to_filename(str(Path(work)/shard))
    yield Path(work)


def read_shards(directory, shards=SHARDS):
  arrays = {}
  for name, sha in shards.items():
    path = directory / name
    with path.open('rb') as f:
      digest = hashlib.sha256()
      for chunk in iter(lambda: f.read(8<<20), b''):
        digest.update(chunk)
      if digest.hexdigest() != sha:
        raise ValueError('Granite checkpoint SHA256 mismatch: '+name)
    with safe_open(path, framework='np') as checkpoint:
      for key in checkpoint.keys():
        tensor = checkpoint.get_tensor(key)
        if tensor.dtype != jax.numpy.bfloat16 or key in arrays:
          raise ValueError(key)
        arrays[key] = tensor
  return arrays


def load(params, root, *, a800m=False):
  """Replace pretrained leaves, preserving sharding. Router_m starts equal but independently trainable."""
  from flax.traverse_util import flatten_dict, unflatten_dict
  flat = flatten_dict(params)
  used = set()
  shards = A800M_SHARDS if a800m else SHARDS
  last_index = 31 if a800m else 23
  with model_files(root, shards) as directory:
    tensors = read_shards(directory, shards)
    def fetch(key):
      used.add(key)
      return tensors[key]
    for path, leaf in flat.items():
      name = path[-1]
      if path[-2:] == ('token_embedder', 'embedding'):
        value = fetch('model.embed_tokens.weight')
      elif name == 'final_norm':
        value = fetch('model.norm.weight')
      elif path[-2] in ('layers', 'last_layer') and (name in KEYS or name == 'router_m'):
        suffix = KEYS['router' if name == 'router_m' else name]
        def get(i):
          x = fetch(f'model.layers.{i}.{suffix}.weight')
          return x if x.ndim == 1 else x.swapaxes(-1, -2)
        value = np.stack([get(i) for i in range(last_index)]) if path[-2] == 'layers' else get(last_index)
      else:
        continue
      if value.shape != leaf.shape:
        raise ValueError((path, value.shape, leaf.shape))
      sharding = getattr(leaf, 'sharding', None)
      if sharding is None:
        flat[path] = jax.device_put(value.astype(leaf.dtype))
      else:
        flat[path] = jax.make_array_from_callback(leaf.shape, sharding, lambda idx: value[idx].astype(leaf.dtype))
    if set(tensors) != used:
      raise ValueError('Unconsumed Granite tensors: '+str(sorted(set(tensors)-used)))
  return unflatten_dict(flat)


def check_data(config):
  """Require the completed single-ingredient pack before calling the Pile reader."""
  from google.cloud import storage
  root = config.dataset_path.rstrip('/')
  if not root.endswith('/granite31-dolmino1125-i1-seed1125-v1') or config.eval_split != 'validation':
    raise ValueError('Granite runs require the ingredient1 pack with the validation split')
  name, prefix = root.removeprefix('gs://').split('/', 1)
  bucket = storage.Client().bucket(name)
  meta = json.loads(bucket.blob(prefix+'/manifest.json').download_as_bytes())
  rows = meta['shards']
  expected = {prefix+'/'+row['name']: row['crc32c'] for row in rows}
  actual = {b.name: b.crc32c for b in bucket.list_blobs(prefix=prefix+'/') if '.tfrecord' in b.name}
  if (actual != expected or len(actual) != len(rows) or meta['seq_length'] != config.max_target_length
      or meta['train_records'] != 38147 * 64 or meta['validation_records'] != 1024
      or not all(item[0].startswith('data/ingredient1-') for item in meta['sources'])):
    raise ValueError('Granite pack is incomplete or inconsistent')
