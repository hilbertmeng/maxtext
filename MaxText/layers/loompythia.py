"""LoomPythia (GPT-NeoX LayerNorm / parallel residual / GeLU-MLP backbone) merged back into MaxText.

Shares all matrix-memory primitives (`MShift`, `MRead`, `MWrite`, `LoomEmbedWrite`) and
`loom_pallas` kernels with `layers/loomformer.py`, replacing only the backbone normalization,
parallel residual topology, QK-norm, and biased 2-matrix GeLU FFN to match EleutherAI's Pythia.
"""

from __future__ import annotations

from typing import Any, Optional

from flax import linen as nn
import jax
import jax.numpy as jnp

import common_types
from layers import linears
from layers import loom_pallas
from layers import loomformer as lf
from layers import normalizations

Array = jax.Array
LoomConfig = lf.LoomConfig
MODEL_MODE_TRAIN = common_types.MODEL_MODE_TRAIN


def pythia_init(width: int, depth: int, *, residual_output: bool = False):
  """EleutherAI GPT-NeoX `small_init` / `wang_init` normal initializers."""
  std = (2.0 / depth / (width ** 0.5)) if residual_output else ((2.0 / (5.0 * width)) ** 0.5)
  return nn.initializers.normal(std)


def layer_norm(cfg: Any, name: str):
  """GPT-NeoX affine LayerNorm with FP32 centered variance (`layers.normalizations.LayerNorm`)."""
  return normalizations.LayerNorm(
      name=name,
      epsilon=cfg.normalization_layer_epsilon,
      dtype=cfg.dtype,
      weight_dtype=cfg.weight_dtype,
  )


class LoomPythiaMHA(nn.Module):
  """Loom Multi-Head Attention sub-layer on GPT-NeoX / Pythia backbone."""

  config: Any
  loom_cfg: LoomConfig
  mesh: Any
  write_M: bool = True

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n, d, D, L = cfg.num_query_heads, cfg.head_dim, cfg.emb_dim, cfg.num_decoder_layers
    d_r, r_dim = lc.loom_d_r, lc.loom_rope_dim
    loom_init = nn.initializers.normal(lc.loom_init_std)
    base_init = pythia_init(D, L, residual_output=False)
    out_init = pythia_init(D, L, residual_output=True)
    up_lead = None if lf.replicate_rank_up(lc, n, L, self.mesh, d_r) else "embed"

    self.m_shift = lf.MShift(config=cfg, loom_cfg=lc, name="m_shift")
    self.W_r1 = lf.dense_proj(d_r, loom_init, ("embed", None), cfg, name="W_r1")

    parent = self
    def vo_clone_init(_key, shape, dtype):
      src = nn.meta.unbox(parent.variables["params"]["read_o"]["W_r2"]["kernel"])
      return jnp.reshape(src, shape).astype(dtype)

    v_up_init = vo_clone_init if lc.loom_clone_vo_init else None
    self.read_q = lf.MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="read_q")
    self.read_k = lf.MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="read_k")
    self.read_o = lf.MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="read_o")
    self.read_v = lf.MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, is_value_arm=True,
                           up_init_override=v_up_init, name="read_v")
    self.c_qk = self.param("c_qk", nn.with_logical_partitioning(nn.initializers.ones, (None,)), (1,), cfg.weight_dtype)
    self.c_vo = self.param("c_vo", nn.with_logical_partitioning(nn.initializers.ones, (None,)), (1,), cfg.weight_dtype)

    self.W_q = lf.dense_proj((n, r_dim), base_init, ("embed", "q_heads", "kv"), cfg, use_bias=True, name="W_q")
    self.W_k = lf.dense_proj((n, r_dim), base_init, ("embed", "kv_heads", "kv_head_dim"), cfg, use_bias=True, name="W_k")
    self.q_norm_scale = self.param(
        "q_norm_scale", nn.with_logical_partitioning(nn.initializers.ones, ("norm",)),
        (lc.qk_nope_dim(d) + r_dim,), cfg.weight_dtype,
    )
    self.k_norm_scale = self.param(
        "k_norm_scale", nn.with_logical_partitioning(nn.initializers.ones, ("norm",)),
        (lc.qk_nope_dim(d) + r_dim,), cfg.weight_dtype,
    )
    self.rotary_q = lf.rotary_layer(cfg, r_dim, name="rotary_q")
    self.rotary_k = lf.rotary_layer(cfg, r_dim, name="rotary_k")
    self.W_o = lf.dense_proj(D, out_init, ("heads", "kv", "embed"), cfg,
                             in_features=(n, d), axis=(-2, -1), use_bias=True, name="W_o")
    if lc.loom_mha_head_gate:
      self.W_head_gate = lf.dense_proj(n, loom_init, ("embed", "q_heads"), cfg, name="W_head_gate")

    if self.write_M:
      self.W_w1 = lf.dense_proj(d_r, loom_init, ("embed", None), cfg, name="W_w1")
      self.m_write = lf.MWrite(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="m_write")

  def attend(self, q: Array, k: Array, v: Array, segment_ids, window: int, seq_minor_default: bool) -> Array:
    return lf.strict_causal_attention(q, k, v, segment_ids, self.config, self.loom_cfg, self.mesh, window, seq_minor_default)

  def __call__(self, x: Array, positions: Array, segment_ids, M_in: Array, window: int):
    cfg, lc = self.config, self.loom_cfg
    d = cfg.head_dim
    use_qknorm = bool(getattr(cfg, "use_qk_norm", True))
    nope_dim = lc.qk_nope_dim(d)
    qk_dim = nope_dim + lc.loom_rope_dim
    scale_dim = qk_dim if lc.loom_qk_scale_dim == "qk_dim" else d

    x = nn.with_logical_constraint(x, ("activation_batch", "activation_length", "activation_embed"))
    if lc.loom_pallas and lf.is_tpu_target(cfg, self.mesh):
      valid = lf.m_shift_valid_mask(x.shape, segment_ids, positions)
      return loom_pallas.mha_forward(
          self, x, positions, segment_ids, M_in, window,
          use_qk_norm=use_qknorm, logit_scale_dim=scale_dim, valid_shift_mask=valid,
      )

    M_tilde = lf.m_norm(self.m_shift(M_in, x, segment_ids, positions), float(cfg.normalization_layer_epsilon))
    xr = nn.gelu(self.W_r1(x))                                                # btD,Dm->btm
    q_tilde = self.read_q(M_tilde, x, xr, self.c_qk[0])                       # btnk,btkd->btnd
    k_tilde = self.read_k(M_tilde, x, xr, self.c_qk[0])                       # btnk,btkd->btnd
    o_m = self.read_o(M_tilde, x, xr, self.c_vo[0])                           # btnk,btkd->btnd
    v = self.read_v(M_tilde, x, xr, self.c_vo[0])                             # btnk,btkd->btnd

    qr, kr = self.W_q(x), self.W_k(x)                                         # btD,D(nr)->btnr
    q_tilde, k_tilde = q_tilde[..., :nope_dim], k_tilde[..., :nope_dim]
    if use_qknorm:
      eps = float(cfg.normalization_layer_epsilon)
      q = lf.rms_norm_unit(jnp.concatenate((q_tilde, qr), axis=-1), eps) * jnp.asarray(self.q_norm_scale, cfg.dtype)
      k = lf.rms_norm_unit(jnp.concatenate((k_tilde, kr), axis=-1), eps) * jnp.asarray(self.k_norm_scale, cfg.dtype)
      q = jnp.concatenate((q[..., :nope_dim], self.rotary_q(q[..., nope_dim:], positions)), axis=-1)
      k = jnp.concatenate((k[..., :nope_dim], self.rotary_k(k[..., nope_dim:], positions)), axis=-1)
    else:
      q = jnp.concatenate((q_tilde, self.rotary_q(qr, positions)), axis=-1)
      k = jnp.concatenate((k_tilde, self.rotary_k(kr, positions)), axis=-1)

    q = nn.with_logical_constraint(q, ("activation_kv_batch", "activation_length", "activation_kv_heads", "activation_kv_head_dim"))
    k = nn.with_logical_constraint(k, ("activation_kv_batch", "activation_length", "activation_kv_heads", "activation_kv_head_dim"))
    v = nn.with_logical_constraint(v, ("activation_kv_batch", "activation_length", "activation_kv_heads", "activation_kv_head_dim"))

    q_scaled = q / jnp.sqrt(jnp.asarray(scale_dim, cfg.dtype))
    context = self.attend(q_scaled, k, v, segment_ids, window, seq_minor_default=False)
    o = lf.mix_attention_outputs(self, x, context, o_m)                       # btnd
    o = nn.with_logical_constraint(o, ("activation_batch", "activation_length", "activation_heads", "activation_kv"))
    dx = self.W_o(o)                                                          # btnd,(nd)D->btD

    if not self.write_M:
      return dx, M_in, None
    xw = nn.gelu(self.W_w1(x))                                                # btD,Dm->btm
    return dx, M_in, self.m_write.factors(o, x, xw)


class LoomPythiaDecoderLayer(nn.Module):
  """GPT-NeoX parallel-residual Loom block (`x_out = x + attn(ln_1(x)) + ffn_x(ln_2(x))`)."""

  config: Any
  mesh: Any
  quant: Any = None
  loom_cfg: LoomConfig = LoomConfig(loom_backbone="pythia")
  write_M: bool = True
  is_last_layer: bool = False

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    D, L = cfg.emb_dim, cfg.num_decoder_layers
    loom_init = nn.initializers.normal(lc.loom_init_std)
    base_init = pythia_init(D, L, residual_output=False)
    out_init = pythia_init(D, L, residual_output=True)
    write_here = self.write_M and not self.is_last_layer

    self.ln_1 = layer_norm(cfg, "ln_1")
    self.loom_mha = LoomPythiaMHA(config=cfg, loom_cfg=lc, mesh=self.mesh, write_M=write_here, name="loom_mha")
    self.ln_2 = layer_norm(cfg, "ln_2")

    ffn_x_dim = lc.loom_last_ffn_x_dim if self.is_last_layer else cfg.mlp_dim
    self.ffn_x = linears.MlpBlock(
        config=cfg,
        intermediate_dim=ffn_x_dim,
        activations=("gelu_exact",),
        kernel_init=lambda k, s, dt, *_: base_init(k, s, dt),
        output_kernel_init=lambda k, s, dt, *_: out_init(k, s, dt),
        intermediate_dropout_rate=cfg.dropout_rate,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        use_bias=True,
        quant=self.quant,
        name="ffn_x",
    )

    if write_here:
      n, d_r = cfg.num_query_heads, lc.loom_d_r
      up_lead = None if lf.replicate_rank_up(lc, n, L, self.mesh, d_r) else "embed"
      self.ffn_m = linears.MlpBlock(
          config=cfg,
          intermediate_dim=lc.loom_ffn_m_dim,
          activations=("gelu_exact",),
          kernel_init=lambda k, s, dt, *_: loom_init(k, s, dt),
          output_kernel_init=lambda k, s, dt, *_: loom_init(k, s, dt),
          intermediate_dropout_rate=cfg.dropout_rate,
          dtype=cfg.dtype,
          weight_dtype=cfg.weight_dtype,
          use_bias=False,
          quant=self.quant,
          name="ffn_m",
      )
      self.ffn_W_w1 = lf.dense_proj(d_r, loom_init, ("embed", None), cfg, quant=self.quant, name="ffn_W_w1")
      self.ffn_m_write = lf.MWrite(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="ffn_m_write")

    self.dropout = nn.Dropout(rate=cfg.dropout_rate, broadcast_dims=(-2,))

  def __call__(self, carry, decoder_segment_ids, decoder_positions,
               deterministic: bool = False, model_mode: str = MODEL_MODE_TRAIN):
    del model_mode
    cfg, lc = self.config, self.loom_cfg
    write_here = self.write_M and not self.is_last_layer
    x, M = carry
    was_flat = M.ndim == 3
    if was_flat:
      M = M.reshape(x.shape[:2] + (lc.loom_d_k, cfg.head_dim))

    x = nn.with_logical_constraint(x, ("activation_batch", "activation_norm_length", "activation_embed"))
    x = jax.ad_checkpoint.checkpoint_name(x, "decoder_layer_input")

    h1 = nn.with_logical_constraint(self.ln_1(x), ("activation_batch", "activation_norm_length", "activation_embed"))
    dx, M, attn_write = self.loom_mha(h1, decoder_positions, decoder_segment_ids, M, cfg.max_target_length)
    x_mid = x + nn.with_logical_constraint(dx, ("activation_batch", "activation_norm_length", "activation_embed"))

    h2 = nn.with_logical_constraint(self.ln_2(x_mid), ("activation_batch", "activation_norm_length", "activation_embed"))
    df_x = self.ffn_x(h2, deterministic=deterministic)                        # btD->btD
    df_x = nn.with_logical_constraint(df_x, ("activation_batch", "activation_norm_length", "activation_embed"))

    if write_here:
      n, d = cfg.num_query_heads, cfg.head_dim
      write_eps = float(lc.loom_write_eps if lc.loom_write_eps is not None else cfg.normalization_layer_epsilon)
      o_ffn = self.ffn_m(h2, deterministic=deterministic).reshape(h2.shape[:2] + (n, d))  # bt(nd)->btnd
      xw_f = nn.gelu(self.ffn_W_w1(h2))                                       # btD,Dm->btm

      if lc.loom_pallas and lf.is_tpu_target(cfg, self.mesh):
        M = loom_pallas.write(
            M, [attn_write, self.ffn_m_write.factors(o_ffn, h2, xw_f)],
            epsilon=write_eps, content_divisors=(None, 1.0),
            forward_tile=128, reverse_tile=128, vmem_mib=lc.loom_pallas_vmem_mib,
        )
      else:
        o_attn, wg_a_logits, km_a_raw = attn_write
        km_a = lf.rms_norm_unit(km_a_raw, write_eps) * jax.nn.sigmoid(wg_a_logits)[..., None]
        dM_attn = jnp.einsum("btnk,btnd->btkd", km_a, lf.rms_norm_unit(o_attn, write_eps))
        dM_ffn = self.ffn_m_write(o_ffn, h2, xw_f)
        M = (M + dM_attn + dM_ffn).astype(cfg.dtype)

    x_out = self.dropout(x_mid + df_x, deterministic=deterministic)
    x_out = nn.with_logical_constraint(x_out, ("activation_batch", "activation_norm_length", "activation_embed"))
    if was_flat:
      M = nn.with_logical_constraint(
          M.reshape(x_out.shape[:2] + (lc.loom_d_k * cfg.head_dim,)),
          ("activation_batch", "activation_norm_length", None),
      )
    return (x_out, M), None


class LoomPythiaDecoder(nn.Module):
  """Dual-stream `(x, M)` LoomPythia decoder stack compatible with MaxText's `Transformer` & `OutputHead`."""

  config: Any
  shared_embedding: nn.Module
  mesh: Any
  quant: Any = None
  deep_embedding: Any = None

  def setup(self):
    from layers import models as models_lib

    cfg = self.config
    lc = dataclasses.replace(LoomConfig.from_config(cfg), loom_backbone="pythia") if getattr(cfg, "loom_backbone", "llama") != "pythia" else LoomConfig.from_config(cfg)
    lc.validate(cfg.num_query_heads, cfg.head_dim, cfg.emb_dim)
    self.loom_cfg = lc

    self.emb_dropout = nn.Dropout(rate=cfg.dropout_rate, broadcast_dims=(-2,))
    self.embed_write = lf.LoomEmbedWrite(config=cfg, loom_cfg=lc, name="embed_write")

    policy = models_lib.get_remat_policy(cfg)
    RematLayer = (
        nn.remat(
            LoomPythiaDecoderLayer,
            prevent_cse=True,
            policy=policy,
            static_argnums=(3,),
            rngs={"params": True, "aqt": True, "dropout": True},
        )
        if cfg.remat_policy != "none"
        else LoomPythiaDecoderLayer
    )

    if cfg.scan_layers and cfg.num_decoder_layers > 1:
      self.layers = lf.scan_loom_layers(
          self, cfg, RematLayer, cfg.num_decoder_layers - 1, "layers", self.mesh, self.quant, lc
      )
      self.last_layer = RematLayer(
          config=cfg, mesh=self.mesh, name="last_layer", quant=self.quant,
          loom_cfg=lc, write_M=False, is_last_layer=True,
      )
    else:
      self.unscanned_layers = [
          RematLayer(
              config=cfg, mesh=self.mesh, name=f"layers_{lyr}", quant=self.quant,
              loom_cfg=lc, write_M=(lyr < cfg.num_decoder_layers - 1),
              is_last_layer=(lyr == cfg.num_decoder_layers - 1),
          )
          for lyr in range(cfg.num_decoder_layers)
      ]

    self.lm_head = models_lib.OutputHead(
        config=cfg,
        shared_embedding=self.shared_embedding,
        mesh=self.mesh,
        quant=self.quant,
        name="lm_head",
    )

  def logits_from_hidden_states(self, hidden_states: Array, deterministic: bool = True, mtp_layer: bool = False):
    return self.lm_head.logits_from_hidden_states(
        hidden_states, deterministic=deterministic, mtp_layer=mtp_layer
    )

  def __call__(
      self,
      decoder_input_tokens: Array,
      decoder_positions: Array,
      decoder_target_tokens: Optional[Array] = None,
      decoder_target_mask: Optional[Array] = None,
      decoder_segment_ids: Optional[Array] = None,
      deterministic: bool = False,
      model_mode: str = MODEL_MODE_TRAIN,
  ):
    cfg = self.config
    x = self.shared_embedding(decoder_input_tokens.astype("int32"))
    x = self.emb_dropout(x, deterministic=deterministic).astype(cfg.dtype)
    M = self.embed_write(x)                                                   # btD->btkd
    if self.loom_cfg.loom_flat_m_carry:
      M = nn.with_logical_constraint(
          M.reshape(x.shape[:2] + (M.shape[2] * M.shape[3],)),
          ("activation_batch", "activation_norm_length", None),
      )
    carry = (x, M)

    del model_mode
    bcast = (decoder_segment_ids, decoder_positions, deterministic)
    if cfg.scan_layers and cfg.num_decoder_layers > 1:
      carry, _ = self.layers(carry, *bcast)
      carry, _ = self.last_layer(carry, *bcast)
    else:
      for layer in self.unscanned_layers:
        carry, _ = layer(carry, *bcast)

    hidden_state = carry[0]
    if decoder_target_tokens is None:
      return self.lm_head.logits_from_hidden_states(hidden_state, deterministic=deterministic)
    return self.lm_head(
        hidden_state,
        decoder_target_tokens,
        decoder_target_mask,
        cfg.loss_chunk_size,
        deterministic,
        mtp_layer=False,
    )
