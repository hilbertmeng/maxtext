from typing import Any, Optional

import numpy as np
from flax import linen as nn
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import Mesh
from einops import rearrange

from layers import initializers
from layers import normalizations
from layers import linears
from layers import quantizations
from layers import embeddings
import max_logging

# Type alias for quantization
Quant = quantizations.AqtQuantization

# Constants
def l2norm(x: jnp.ndarray) -> jnp.ndarray:
  """Compute L2 norm of input tensor."""
  return jnp.sqrt(jnp.sum(jnp.square(x)))


def wsum(w: jnp.ndarray, # CBTL1
         hids: list[jnp.ndarray], # list of BTD
         ) -> jnp.ndarray:  # CBTD
  C, B, T, L, _ = w.shape
  D = hids[0].shape[-1]
  out = jnp.zeros((C, B, T, D), dtype=hids[0].dtype)
  for l in range(L): # 每层
    out += w[..., l, :] * hids[l]
  return out


def mix_head_history(weights, history):
  """Mix the routes with one batched contraction per source layer."""
  mixed = None
  for index, heads in enumerate(history):
    contribution = jnp.einsum(
        "btch,bthd->btcd", weights[..., index, :], heads,
        preferred_element_type=jnp.float32,
    )
    mixed = contribution if mixed is None else mixed + contribution
  return mixed.astype(history[0].dtype)


class Norm(nn.Module):
  config: Any
  mesh: Mesh
  quant: Optional[Quant] = None

  @nn.compact
  def __call__(self, inputs):
    cfg = self.config
    assert isinstance(inputs, (tuple, list, jnp.ndarray)) and len(inputs) == 3
    name = 'pre_self_attention_layer_norm'
    lnx_q, lnx_k, lnx_v = [normalizations.get_decoder_norm(f'{name}_{suffix}', cfg)(inp) for inp, suffix in zip(inputs, 'qkv')]
    return lnx_q, lnx_k, lnx_v


class Mlp(nn.Module):
  config: Any
  mesh: Mesh
  quant: Optional[Quant] = None
  hids_length: int = None
  use_bias: bool = True
  C: int = 4
  source_heads: int = 0
  force_router: bool = False  # Reuse the native controller at selective BAM sites.
  hidden_expand_override: Optional[int] = None
  extra_routes: int = 0

  def setup(self):
    cfg = self.config
    if not cfg.dense_conn and not self.force_router: return

    if not getattr(cfg, 'mudd_prenorm', False):
        self.pre_dense_proj1_norm = normalizations.get_rmsnorm("pre_dense_proj1_norm", cfg, scale_init=None)
    else:
      self.pre_dense_proj1_norm = normalizations.get_rmsnorm("pre_dense_proj1_norm", cfg)
    
    hids_length = self.hids_length
    C = self.C
    dw_shape = (C, hids_length) # lsp
    # The first projection uses the original layer-only bottleneck.
    head_slots = (hids_length - 1) * self.source_heads
    self.dw_shape = (C + self.extra_routes, hids_length + head_slots)
    self.head_slots = head_slots
    if head_slots and cfg.mudd_use_scale:
      raise ValueError("Per-head MUDD does not support learned tanh scales")
    # lsp
    dynamic_dense_hidden_expand = len(cfg.dynamic_dense_type) if hids_length == cfg.num_decoder_layers - 1 + cfg.mtp_num_layers else 1
    expands = cfg.get_keys().get('mudd_router_hidden_expand')
    if expands:
      # Before layer i+1 (or final readout): embedding + i+1 completed outputs.
      dynamic_dense_hidden_expand = expands[hids_length - 2]
    if self.hidden_expand_override is not None:
      if self.hidden_expand_override <= 0:
        raise ValueError('Mudd hidden expansion must be positive')
      dynamic_dense_hidden_expand = self.hidden_expand_override
    dynamic_dense_inter_dim = int(np.prod(dw_shape) * dynamic_dense_hidden_expand)

    if cfg.dynamic_dense_hidden_round:  # default: round to 64 or 128
      dynamic_dense_inter_dim = (dynamic_dense_inter_dim// 64 + 1) * 64

    self.dynamic_dense_inter_dim = dynamic_dense_inter_dim
    max_logging.log(f'hids length: {hids_length} dw_shape: {dw_shape} dynamic_dense_inter_dim: {dynamic_dense_inter_dim}', debug=cfg.debug)
    kwargs = dict(dtype=cfg.dtype, weight_dtype=cfg.weight_dtype, quant=self.quant)
    # (model_dim, inter_dim), inter_dim << model_dim
    self.dense_proj1 = linears.DenseGeneral(
                                    dynamic_dense_inter_dim,
                                    kernel_init=initializers.nd_dense_init(1.0, "fan_in", "normal"),
                                    kernel_axes=('embed', None),
                                    use_bias=False,
                                    name='dynamic_dense_conn1',
                                    **kwargs)
    self.dense_activation = linears._convert_to_activation_function(cfg.dynamic_dense_act_cls)
    
    self.dense_proj2 = linears.DenseGeneral(
                                    self.dw_shape if not cfg.mudd_use_muon else np.prod(self.dw_shape),
                                    kernel_init=initializers.contant_dense_init(0.0), 
                                    kernel_axes=('kv', None, None) if not cfg.mudd_use_muon else ('kv', None), 
                                    use_bias=False, 
                                    name='dynamic_dense_conn2', 
                                    **kwargs)
    if self.use_bias:
      self.dense2_bias_init_value = 0.0 if cfg.mudd_postnorm else 1.0
      init_v = jnp.array([0] * (dw_shape[1] - 1) + [self.dense2_bias_init_value]).astype(cfg.weight_dtype)
      init_v = init_v[None].repeat(C + self.extra_routes, 0)
      self.dense_proj2_bias = self.param(f"dense_proj2.bias", init_fn=lambda rng: init_v)
    
    if cfg.mudd_use_scale:
      self.mudd_scale = self.param(f"mudd_scale", init_fn=lambda rng: jnp.ones_like(init_v.reshape(-1)))

  @nn.compact
  def __call__(
      self,
      layer_output,
  ):
    cfg = self.config
    dyn_dense_w = None
    if self.force_router or (cfg.dynamic_dense_type == 'qkvm' and cfg.dense_conn):
      x_out_normed = self.pre_dense_proj1_norm(layer_output)
      dense_w_inner = self.dense_activation(self.dense_proj1(x_out_normed))
      dyn_dense_kernel_out = self.dense_proj2(dense_w_inner)
      if cfg.mudd_use_muon:
        # bt(c*l) -> btcl
        dyn_dense_kernel_out = dyn_dense_kernel_out.reshape(*dyn_dense_kernel_out.shape[:-1], *self.dw_shape)

      if cfg.dynamic_dense_scale_dw:
        dyn_dense_kernel_out /= jnp.sqrt(self.dynamic_dense_inter_dim)

      if cfg.record_internal_nn_metrics:

        for op in [jnp.max, jnp.mean, jnp.min, jnp.std, l2norm]:
          self.sow('intermediates', f'dyn_dense_kernel_out/{op.__name__}', op(dyn_dense_kernel_out.astype(jnp.float32)))

        if cfg.mudd_use_scale:
          self.sow('intermediates', 'mudd_scale/std', jnp.std(self.mudd_scale))
          self.sow('intermediates', 'mudd_scale/mean', jnp.mean(self.mudd_scale))

      max_logging.log(f'mudd_cap: {cfg.mudd_cap} mudd_use_scale: {cfg.mudd_use_scale} ', debug=cfg.debug)
      if cfg.mudd_cap:
        dyn_dense_kernel_out = jnp.tanh(dyn_dense_kernel_out / cfg.mudd_cap) * cfg.mudd_cap
      elif cfg.mudd_use_scale:
        # mudd_scale: cl, dyn_dense_kernel_out: btcl
        dyn_dense_kernel_out = jnp.tanh(dyn_dense_kernel_out) * self.mudd_scale.reshape(self.dw_shape)
       
      if self.use_bias:
        bias = self.dense_proj2_bias.astype(dyn_dense_kernel_out.dtype)
        if self.head_slots:
          bias = jnp.pad(bias, ((0, 0), (0, self.head_slots)))
        dyn_dense_w = dyn_dense_kernel_out + bias
      else:
        dyn_dense_w = dyn_dense_kernel_out

    return dyn_dense_w


class Compose(nn.Module):
  config: Any
  mesh: Mesh
  quant: Optional[Quant] = None
  C: int = 4
  compose: bool = False
  force_router: bool = False
  hidden_expand_override: Optional[int] = None
  local_o: bool = False
    
  @nn.compact
  def __call__(
      self,
      layer_output,
      hids,
      lidx=None, # if layer index is None, compose all layers
      head_hids=(),
      head_slots=None,
  ):
    cfg = self.config
    
    y = layer_output
    C = self.C
    if not self.compose:
      return (y, hids, head_slots) if head_slots is not None else (y, hids)

    source_heads = 0
    if head_hids:
      # Cotangent slots keep the logical [B,T,H,D] shape even when history is packed.
      logical_heads = head_hids if head_slots is None else head_slots
      source_heads = logical_heads[0].shape[-2]
    if head_hids and (len(head_hids) + 1 != len(hids) or cfg.mudd_prenorm or not cfg.mudd_postnorm):
      raise ValueError("Per-head MUDD requires full history, raw writes, and postnorm")
    dyn_dense_w = Mlp(
        self.config, self.mesh, self.quant, len(hids), name='mlp', C=C,
        source_heads=source_heads, extra_routes=int(self.local_o),
        force_router=self.force_router,
        hidden_expand_override=self.hidden_expand_override)(layer_output)
    
    if head_hids:
      layer_w = dyn_dense_w[..., :len(hids)]
      head_w = dyn_dense_w[..., len(hids):].reshape(*layer_w.shape[:-1], len(head_hids), source_heads)
      if head_slots is None:
        head_mix = mix_head_history(head_w, head_hids)
      else:
        from layers import mudd_head_pallas
        head_mix, head_slots = mudd_head_pallas.read(
            head_w, head_hids, head_slots,
            forward_tile=getattr(cfg, "mudd_head_forward_tile", 8),
            head_major=getattr(cfg, "mudd_head_history_head_major", False),
            packed_gate_grad=getattr(cfg, "mudd_head_packed_gate_grad", False),
            interpret=cfg.mudd_head_pallas_interpret,
        )
        if cfg.remat_policy == "full_save_mudd_head_mix":
          head_mix = checkpoint_name(head_mix, "mudd_head_mix")
      layer_mix = wsum(rearrange(layer_w, 'B T C L -> C B T L 1'), hids)
      combined = layer_mix + jnp.moveaxis(head_mix, -2, 0)
      post_norm = normalizations.get_rmsnorm(
          "mudd_postnorm", cfg, scale_init=nn.initializers.constant(0.001), direct_scale=True)
      y = tuple(y + combined[c] for c in range(C - 1)) + (y + post_norm(combined[C - 1]),)
      if self.local_o:
        y += (combined[C],)
      return (y, hids, head_slots) if head_slots is not None else (y, hids)

    if cfg.mudd_postnorm:
      post_norm = normalizations.get_rmsnorm("mudd_postnorm", cfg, scale_init=nn.initializers.constant(0.001), direct_scale=True)
      if C == 2:
        mudd_postnorm_mtp = normalizations.get_rmsnorm("mudd_postnorm_mtp", cfg, scale_init=nn.initializers.constant(0.001), direct_scale=True)
        post_norms = [mudd_postnorm_mtp, post_norm]
      else:
        post_norms = [None] * (C - 1) + [post_norm]

      dyn_dense_w = rearrange(dyn_dense_w, 'B T C L -> C B T L 1', C=C)
      y = tuple(
        [y + (post_norms[cidx](wsum(dyn_dense_w[cidx: cidx + 1], hids).squeeze(0))
          if cidx == C - 1 or C == 2 else   # C == 2 means mtp_num_layers > 0
        wsum(dyn_dense_w[cidx: cidx + 1], hids).squeeze(0))
          for cidx in range(C)])
    else:
        # (btl, btl, btl, btl)
        dyn_dense_w = rearrange(dyn_dense_w, 'B T C L -> C B T L 1', C=C)
        y = tuple([wsum(dyn_dense_w[cidx: cidx + 1], hids).squeeze(0) for cidx in range(C)])
        
    return (y, hids, head_slots) if head_slots is not None else (y, hids)
