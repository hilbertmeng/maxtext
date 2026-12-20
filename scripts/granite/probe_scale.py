"""Read-only paired Granite probes. PYTHONPATH=MaxText:MaxText/tests python scripts/granite/probe_scale.py --help"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np

import granite_checkpoint
import loomformer_merge_test as setup
import max_utils
from layers import granite_loom as g, loomformer as lf


def rms(x):
  return jnp.sqrt(jnp.mean(jnp.square(x.astype(jnp.float32))))


def cosine(x, y):
  return jnp.mean(x.astype(jnp.float32)*y.astype(jnp.float32)) / (rms(x)*rms(y)+1e-20)


def write_delta(factors, normalize):
  content, gate, key = factors
  dt = content.dtype
  # Reconstruct each term of the fused write with the same BF16 operands and FP32 accumulation.
  if normalize:
    content = lf.rms_norm_unit(content.astype(jnp.float32), 1e-6)
  value = content.astype(jnp.float32)*jax.nn.sigmoid(gate.astype(jnp.float32))[..., None]
  key = lf.rms_norm_unit(key.astype(jnp.float32), 1e-6)
  return jnp.einsum('btnk,btnd->btkd', key.astype(dt), value.astype(dt), preferred_element_type=jnp.float32)


def observe(carry, t, s, mid, x, teacher, memory, top, target_top, aw, fw, coeff):
  prev, m0, t0 = carry
  a, b = t.astype(jnp.float32), s.astype(jnp.float32)
  t_mid = t0 + 0.22*t
  zero = jnp.float32(0.)
  wa, wf = (zero, zero) if aw is None else (write_delta(aw, True), write_delta(fw, False))
  dm = memory.astype(jnp.float32)-m0.astype(jnp.float32)
  tail = slice(16, None)
  def peak(v):
    return jnp.max(jnp.sqrt(jnp.mean(jnp.square(v.astype(jnp.float32)), axis=-1)))
  return dict(t_att=rms(t), s_att=rms(s), t_in=rms(t0), s_in=rms(prev), t_mid=rms(t_mid), s_mid=rms(mid),
              t_out=rms(teacher), s_out=rms(x), t_update=rms(.22*a), s_update=rms(coeff*b),
              t_moe_update=rms(teacher.astype(jnp.float32)-t_mid), s_moe_update=rms(x.astype(jnp.float32)-mid),
              t_att_tail=rms(t[:, 16:]), s_att_tail=rms(s[:, 16:]), t_in_tail=rms(t0[:, 16:]), s_in_tail=rms(prev[:, 16:]),
              t_mid_tail=rms(t_mid[:,tail]), s_mid_tail=rms(mid[:,tail]),
              t_out_tail=rms(teacher[:,tail]), s_out_tail=rms(x[:,tail]),
              t_peak=peak(teacher), s_peak=peak(x),
              t_first=rms(teacher[:,0]), s_first=rms(x[:,0]),
              t_att_in_cos=cosine(t0[:,tail], t[:,tail]), s_att_in_cos=cosine(prev[:,tail], s[:,tail]),
              t_moe_tail=rms(teacher[:,tail].astype(jnp.float32)-t_mid[:,tail]),
              s_moe_tail=rms(x[:,tail].astype(jnp.float32)-mid[:,tail]),
              residual_cos_tail=cosine(teacher[:,tail], x[:,tail]),
              residual_error_tail=rms(teacher[:,tail].astype(jnp.float32)-x[:,tail]),
              att_cos=cosine(t, s), residual_cos=cosine(teacher, x), residual_error=rms(teacher.astype(jnp.float32)-x),
              feature=jnp.mean((a-b)**2)/(jnp.mean(a*a)+1e-8),
              route=jnp.mean(jnp.any(top[..., :, None] == target_top[..., None, :], -1)),
              m_in=rms(m0), m_out=rms(memory), m_att=rms(wa), m_ffn=rms(wf), m_delta=rms(dm),
              m_rounding=rms(dm-wa-wf))


def forward(params, row, scales, cfg, mesh, final_observer=None):
  lc = lf.LoomConfig.from_config(cfg)
  d = params['decoder']
  table = params['token_embedder']['embedding'].astype(cfg.dtype)
  x = table[row[:, :-1]] * 12.
  pos = jnp.arange(x.shape[1], dtype=jnp.int32)[None]
  seg = jnp.ones_like(pos)
  memory = lf.LoomEmbedWrite(cfg, lc).apply({'params':d['embed_write']}, lf.rms_norm_unit(x, 1e-6))
  def final(*args):
    return final_observer(d['last_layer'], *args)
  def layer(carry, pair, last=False):
    p, scale = pair
    block = g.Block(cfg, mesh, lc, write_M=not last, is_last_layer=last,
                    observe=final if last and final_observer else observe)
    return block.apply({'params':p}, carry, pos, seg, True, scale)
  carry, stats = jax.lax.scan(layer, (x, memory, x), (d['layers'], scales[:-1]))
  (x, _, teacher), end = layer(carry, (d['last_layer'], scales[-1]), last=True)
  if final_observer:
    return end
  metrics = jax.tree.map(lambda a,b:jnp.concatenate((a,b[None])), stats, end)
  y = row[:, 1:]
  ce, kl, _, tce = g.logit_loss(g.norm(x, d['final_norm']), g.norm(teacher, d['final_norm']),
                                table, y, jnp.ones_like(y, jnp.float32), True) / y.size
  return dict(ce=ce, teacher_ce=tce, kl=kl, **metrics)


def check_direct(args, rows, meta, init, model, cfg, mesh):
  """No layer instrumentation. Scale only W_o, which feeds the residual and is downstream of the M write."""
  @jax.jit
  def run(p, r):
    pos = jnp.arange(args.length)[None]
    seg = jnp.ones_like(pos)
    ce, kl, _, tce, feat, _, overlap = model.apply(p, r[:, :-1], pos, r[:, 1:], seg,
                                                 decoder_segment_ids=seg, granite_step=0)
    return jnp.stack((ce/args.length, tce/args.length, kl/args.length, overlap))

  def last(w, carry, t, s, mid, x, teacher, memory, top, target_top, aw, fw, coeff):
    del memory, aw, fw, coeff
    def per_token(z):
      return jnp.sqrt(jnp.mean(z.astype(jnp.float32)**2, axis=-1))[0]
    # Post-hoc subtraction at fixed top-8 and softmax weights, with no rerouting.
    h = g.norm(mid, w['ln2'])
    logits = g.router_logits(h, w['router'])
    probs = jax.nn.softmax(jnp.take_along_axis(logits, top, axis=-1), axis=-1)
    weight21 = jnp.sum(probs*(top == 21), axis=-1).astype(h.dtype)
    gate, up = jnp.split(h @ w['wi'][21].astype(h.dtype), 2, -1)
    expert21 = (jax.nn.silu(gate)*up) @ w['wo'][21].astype(h.dtype)
    delta21 = .22*weight21.astype(jnp.float32)[...,None]*expert21.astype(jnp.float32)
    return dict(without21=per_token(x.astype(jnp.float32)-delta21), e21=per_token(delta21),
                s=per_token(x), t=per_token(teacher), mid=per_token(mid), prev=per_token(carry[0]),
                s_att=per_token(s), t_att=per_token(t), top=top[0], target_top=target_top[0])

  detail = jax.jit(lambda p,r: forward(p['params'],r,jnp.full((24,),.22),cfg,mesh,last))
  initialize = jax.jit(init)
  for seed in args.direct_seeds:
    tree = max_utils.unbox_logicallypartioned(initialize(jax.random.PRNGKey(seed)))
    params = granite_checkpoint.load(tree, args.base)
    del tree
    for scale in args.scales:
      # Exact for powers of 2 in BF16. Other scale ratios have one weight rounding difference.
      def rescale(path, v):
        if tuple(getattr(k,'key',None) for k in path[-3:]) == ('loom_mha','W_o','kernel'):
          return v*(scale/.22)
        return v
      p = jax.tree_util.tree_map_with_path(rescale, params)
      if scale != .22:
        assert sum(a is not b for a,b in zip(jax.tree.leaves(p),jax.tree.leaves(params))) == 2
      stats = np.stack([np.asarray(run(p,r[None])) for r in rows])
      assert np.isfinite(stats).all()
      print("DIRECT",seed,scale,stats.mean(0),flush=True)
      meta[f'{seed}:{scale}'] = stats.tolist()
      args.out.write_text(json.dumps(meta))
      del p
    if seed == args.direct_seeds[0]:
      values = [jax.device_get(detail(params,r[None])) for r in rows]
      np.savez_compressed(args.out.with_suffix('.npz'),**jax.tree.map(lambda *a:np.stack(a),*values))
    del params


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--data', type=Path, required=True, help='Local validation TFRecord')
  parser.add_argument('--base', type=Path, required=True, help='Local pinned HF checkpoint directory')
  parser.add_argument('--out', type=Path, required=True)
  parser.add_argument('--arm', choices=list('ABDE'), required=True)
  parser.add_argument('--n', type=int, default=32)
  parser.add_argument('--length', type=int, default=4096)
  parser.add_argument('--seed', type=int, default=9876)
  parser.add_argument('--scales', type=float, nargs='+', default=[.22, .11, .44, 1., .055, 0.])
  parser.add_argument('--verify', action='store_true', help='Cross-check original decoder on first sequence')
  parser.add_argument('--direct-seeds', type=int, nargs='+', help='Run direct decoder CE checks and per-token final probe')
  parser.add_argument('--b-gain', action='store_true', help='Fold pretrained RMS gains into B writer inputs for diagnosis')
  args = parser.parse_args()
  import tensorflow as tf
  records = list(tf.compat.v1.io.tf_record_iterator(str(args.data)))
  assert len(records) == 1024 and 16 < args.length <= 4096 and 0 < args.n <= 1024
  ids = np.random.default_rng(1125).permutation(len(records))[:args.n]
  rows = [tf.train.Example.FromString(records[i]).features.feature['input_ids'].int64_list.value for i in ids]
  rows = np.asarray(rows, dtype=np.int32)[:, :args.length+1]
  assert rows.shape == (args.n,args.length+1) and rows.max() < 49152 and rows.min() >= 0
  exp = 'LoomGranite31'+args.arm+'10B'
  meta = dict(exp=exp, seed=args.seed, length=args.length, platform=str(jax.devices()[0]),
              ids=ids.tolist(), sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
              data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest())
  print('INPUT', meta, flush=True)
  with tempfile.TemporaryDirectory() as tmp:
    Path(tmp, 'loom_merge_test').mkdir()
    cfg = setup._init_cfg(tmp, ['exp_name='+exp, 'only_eval=True', 'per_device_batch_size=1',
                               'eval_per_device_batch_size=1', 'max_target_length='+str(args.length)])
    model, mesh = setup._make_model_and_mesh(cfg)
    assert cfg.only_eval and jax.device_count() == 1 and cfg.loom_ffn_m_dim == 1024
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      def init(key):
        tok = jnp.ones((1, args.length), jnp.int32)
        return model.init({'params':key,'dropout':key,'aqt':key}, tok, tok, tok, tok)
      if args.direct_seeds:
        return check_direct(args, rows, meta, init, model, cfg, mesh)
      tree = max_utils.unbox_logicallypartioned(jax.jit(init)(jax.random.PRNGKey(args.seed)))
      params = granite_checkpoint.load(tree, args.base)
      del tree
      if args.b_gain:
        # A read-only counterfactual. No change to the trainable architecture or checkpoint.
        # B uses unit RMS after the MoE residual. Fold the layer's pretrained RMS
        # gain into the rows of each input matrix. The write gate starts at zero.
        assert args.arm == 'B'
        layers = params['params']['decoder']['layers']
        gain = layers['ln2']
        def apply_gain(path, v):
          names = tuple(getattr(k, 'key', None) for k in path)
          if names in (('memory_up','kernel'), ('ffn_W_w1','kernel'), ('ffn_m_write','W_wg','kernel')):
            return v*gain[...,None]
          return v
        scaled = jax.tree_util.tree_map_with_path(apply_gain, layers)
        assert sum(a is not b for a,b in zip(jax.tree.leaves(layers),jax.tree.leaves(scaled))) == 3
        params['params']['decoder']['layers'] = scaled
        meta['b_gain'] = True
      run = jax.jit(lambda p,r,s:forward(p['params'],r,s,cfg,mesh))
      for scale in args.scales:
        start = time.monotonic()
        seq = []
        for i,row in enumerate(rows):
          result = jax.device_get(run(params, row[None], jnp.full((24,), scale, jnp.float32)))
          if not all(np.isfinite(x).all() for x in result.values()):
            raise ValueError((i, scale))
          seq.append({k:v.tolist() for k,v in result.items()})
          if args.verify and i == 0 and scale == .22:
            def direct(p, r):
              pos = jnp.arange(args.length)[None]
              seg = jnp.ones_like(pos)
              return model.apply(p, r[:, :-1], pos, r[:, 1:], seg, decoder_segment_ids=seg, granite_step=0)
            ce, kl, _, tce, feat, _, overlap = jax.device_get(jax.jit(direct)(params, row[None]))
            actual = [result['ce'], result['teacher_ce'], result['kl'], result['feature'].mean(), result['route'].mean()]
            ref = [ce/args.length, tce/args.length, kl/args.length, feat, overlap]
            print('PROBE vs ORIGINAL', actual, ref, flush=True)
            np.testing.assert_allclose(actual, ref, rtol=.005, atol=1e-4)
          if i == 0:
            print('FIRST_STEP forward only', scale, seq[0]['ce'], seq[0]['teacher_ce'], flush=True)
        meta['s'+str(scale)] = seq
        args.out.write_text(json.dumps(meta))
        print('SCALE', scale, 'elapsed', round(time.monotonic()-start,2),
              {k:round(float(np.mean([v[k] for v in seq])),5) for k in ('ce','teacher_ce','kl','route','feature')},
              flush=True)


if __name__ == '__main__':
  main()
