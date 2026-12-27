"""LoomFormer (Llama RMSNorm / SwiGLU backbone) merged back from Caiyun-AI/LoomFormer into MaxText.

Preserves the clean `setup()` + `__call__()` module hierarchy from the open-source repository
(`MShift`, `MRead`, `MWrite`, `LoomEmbedWrite`, `LoomMHA`, `LoomDecoderLayer`, `LoomDecoder`),
while plugging natively into MaxText's `Transformer`, `OutputHead`, `pyconfig`, and `exp.py` classes.

Subscript notation used in `einsum` / shape comments:
  b = batch size, t = seq len, D = emb_dim (n * d), m = port bottleneck width d_r
  n = num_heads, d = head_dim, k = matrix slots d_k, r = RoPE dim (floor(d / 4))
  h = full Q/K head width (d + r). Per-token matrix memory M has shape [b, t, k, d] (btkd).
"""

from __future__ import annotations

from functools import partial
import dataclasses
import math
import os
from typing import Any, Optional

from flax import linen as nn
import jax
from jax import lax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np

import common_types
from layers import dc
from layers import dc_pallas
from layers import embeddings
from layers import engram
from layers import linears
from layers import loom_pallas

Array = jax.Array
MODEL_MODE_TRAIN = common_types.MODEL_MODE_TRAIN
ScanIn = common_types.ScanIn
NEG_INF = -1e9


# ==============================================================================
# 0. LoomConfig (resolved directly from MaxText `config` / `exp.py` attributes)
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class LoomConfig:
  """Architecture hyperparameters specific to LoomFormer / LoomPythia."""

  loom_backbone: str = "llama"  # 'llama' | 'pythia'
  loom_d_k: int = 32
  loom_d_r: int = 256
  loom_rope_dim: int = 18
  rope_overwrite: bool = False  # Replace trailing M-read Q/K coordinates instead of appending RoPE.
  loom_wo_type: str = "dense"  # 'dense' | 'kronecker_static' | 'kronecker_dynamic'
  loom_wo_modes: int = 4
  loom_ctx_head_mix: str = "none"  # 'none' | 'wo_only' | 'both'
  loom_ctx_key_mode: str = "none"  # 'none' | 'shared' | 'per_head'
  loom_ctx_mix_rank: int = 0  # 0 = full n x n; r > 0 = DC-dw-style n -> r -> n low-rank mix
  loom_ctx_mix_d_r: int = 0  # 0 = reuse shared xr; d_u > 0 = dedicated GELU bottleneck width
  loom_serial_ffn_m: bool = False
  loom_post_attn_write: bool = False
  loom_write_erase: str = "none"  # 'none' | 'xw' | 'x'
  loom_write_erase_init: float = 0.05
  loom_write_erase_max: float = 1.5
  loom_ffn_m_type: str = "swiglu"
  loom_mha_head_gate: bool = False
  loom_dme_enabled: bool = False
  loom_dme_slots: int = 16
  loom_dme_groups: int = 6
  loom_dme_fuse_projections: bool = False
  loom_dme_fuse_tables: bool = False
  loom_dme_legacy_projection_layout: bool = False  # Reproduce the first packed implementation for timing controls.
  loom_dme_pallas_read: bool = False
  loom_dme_fused_ram_rom: bool = False
  loom_dme_broadcast_rom: bool = False
  loom_dme_legacy_tier0: bool = False
  loom_dme_write_gate: bool = True
  loom_dme_ngram_slots: int = 0
  loom_dme_ngram_vocab_mult: int = 2
  loom_dme_canonical_vocab_path: str = ""
  loom_ffn_m_dim: int = 1128
  loom_last_ffn_x_dim: int = 3904
  loom_pallas: bool = True
  loom_splash: bool = True
  loom_splash_seq_minor: Optional[bool] = None
  loom_splash_ignore_segments: bool = False
  loom_splash_residual_name: str = ""
  loom_pallas_vmem_mib: int = 48
  loom_pallas_read_tile: int = 128
  loom_pallas_read_chunk: int = 8
  loom_replicate_rank_up: str = "auto"  # 'auto' | 'true' | 'false'
  loom_flat_m_carry: bool = False  # Optional [B, T, d_k * d] block carry avoiding d < 128 TPU lane padding.
  loom_read_gate_init: float = 0.05
  loom_static_read_gate_init: float = 0.99
  loom_write_gate_init: float = 0.1
  loom_m_shift_init: float = 0.5
  loom_read_key_scale: float = 0.1
  loom_read_key_eps: float = 1e-4
  loom_write_eps: Optional[float] = None
  loom_embed_write_divisor: Optional[float] = None
  loom_qk_scale_dim: str = "head_dim"  # 'head_dim' | 'qk_dim'
  loom_clone_vo_init: bool = True
  loom_init_std: float = 0.006
  loom_situ_beta1: float = 0.0
  loom_situ_beta2: float = 0.0
  # Optional DCMHA horizontal composition (`'splash'` | `'dc_flash'` | `'dc_ref'`)
  loom_attention: str = "splash"
  loom_dc_num_groups: int = 4
  loom_dc_rank: int = 1
  loom_dc_qk_norm: bool = False
  loom_dc_fuse_qknorm: bool = True
  loom_dc_share_xr: bool = False
  loom_dc_use_dd: bool = True

  @classmethod
  def from_config(cls, cfg: Any) -> "LoomConfig":
    kwargs = {}
    for f in dataclasses.fields(cls):
      val = getattr(cfg, f.name, f.default)
      kwargs[f.name] = f.default if val is None and f.default is not None else val
    # Fall back to `bam_splash_residual_name` when `loom_splash_residual_name` is unset
    if not kwargs["loom_splash_residual_name"]:
      kwargs["loom_splash_residual_name"] = getattr(cfg, "bam_splash_residual_name", "") or ""
    return cls(**kwargs)

  def qk_nope_dim(self, head_dim: int) -> int:
    return head_dim - self.loom_rope_dim if self.rope_overwrite else head_dim

  def validate(self, num_heads: int, head_dim: int, emb_dim: int) -> None:
    if self.loom_backbone not in ("llama", "pythia"):
      raise ValueError(f"loom_backbone must be 'llama' or 'pythia', got {self.loom_backbone!r}")
    if num_heads * head_dim != emb_dim:
      raise ValueError(f"LoomFormer requires emb_dim == num_query_heads * head_dim ({emb_dim} != {num_heads} * {head_dim})")
    for name in ("loom_d_k", "loom_d_r", "loom_rope_dim", "loom_ffn_m_dim", "loom_last_ffn_x_dim"):
      val = getattr(self, name)
      if not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    if self.loom_rope_dim % 2 != 0:
      raise ValueError(f"loom_rope_dim must be even, got {self.loom_rope_dim}")
    if not isinstance(self.rope_overwrite, bool):
      raise ValueError(f"rope_overwrite must be bool, got {self.rope_overwrite!r}")
    if self.loom_wo_type not in ("dense", "kronecker_static", "kronecker_dynamic"):
      raise ValueError(f"Unknown loom_wo_type: {self.loom_wo_type!r}")
    if type(self.loom_wo_modes) is not int or self.loom_wo_modes <= 0:
      raise ValueError(f"loom_wo_modes must be a positive int, got {self.loom_wo_modes!r}")
    if self.loom_wo_type != "dense" and self.loom_backbone != "llama":
      raise ValueError("Kronecker W_o requires the Llama LoomFormer backbone")
    if self.loom_ctx_head_mix not in ("none", "wo_only", "both"):
      raise ValueError(f"Unknown loom_ctx_head_mix: {self.loom_ctx_head_mix!r}")
    if self.loom_ctx_key_mode not in ("none", "shared", "per_head"):
      raise ValueError(f"Unknown loom_ctx_key_mode: {self.loom_ctx_key_mode!r}")
    if self.loom_ctx_key_mode != "none" and self.loom_ctx_head_mix == "none":
      raise ValueError("loom_ctx_key_mode requires loom_ctx_head_mix != 'none'")
    if type(self.loom_ctx_mix_rank) is not int or self.loom_ctx_mix_rank < 0:
      raise ValueError(f"loom_ctx_mix_rank must be a nonnegative int, got {self.loom_ctx_mix_rank!r}")
    if self.loom_ctx_mix_rank > 0:
      if self.loom_ctx_head_mix == "none":
        raise ValueError("loom_ctx_mix_rank > 0 requires loom_ctx_head_mix != 'none'")
      if self.loom_ctx_key_mode != "none":
        raise ValueError("loom_ctx_mix_rank > 0 does not combine with loom_ctx_key_mode != 'none'")
    if type(self.loom_ctx_mix_d_r) is not int or self.loom_ctx_mix_d_r < 0:
      raise ValueError(f"loom_ctx_mix_d_r must be a nonnegative int, got {self.loom_ctx_mix_d_r!r}")
    if self.loom_ctx_mix_d_r > 0 and self.loom_ctx_head_mix == "none":
      raise ValueError("loom_ctx_mix_d_r > 0 requires loom_ctx_head_mix != 'none'")
    if self.loom_ctx_head_mix != "none":
      if self.loom_backbone != "llama":
        raise ValueError("loom_ctx_head_mix requires the Llama LoomFormer backbone")
      if self.loom_mha_head_gate:
        raise ValueError("loom_ctx_head_mix already includes diagonal head gating and cannot combine with loom_mha_head_gate")
    if self.loom_ffn_m_type not in ("swiglu", "linear"):
      raise ValueError(f"Unknown memory FFN type: {self.loom_ffn_m_type}")
    if self.loom_ffn_m_type != "swiglu" and not self.loom_serial_ffn_m:
      raise ValueError("Alternative memory FFNs require serial FFN_m")
    if self.loom_serial_ffn_m and self.loom_backbone != "llama":
      raise ValueError("Serial FFN_m requires the Llama LoomFormer backbone")
    if type(self.loom_post_attn_write) is not bool:
      raise ValueError(f"loom_post_attn_write must be bool, got {self.loom_post_attn_write!r}")
    if self.loom_post_attn_write and self.loom_backbone != "llama":
      raise ValueError("loom_post_attn_write requires the Llama LoomFormer backbone")
    if self.loom_write_erase not in ("none", "xw", "x"):
      raise ValueError(f"Unknown loom_write_erase: {self.loom_write_erase!r}")
    if self.loom_write_erase != "none":
      if self.loom_backbone != "llama":
        raise ValueError("loom_write_erase requires the Llama LoomFormer backbone")
      if not (math.isfinite(self.loom_write_erase_init) and 0.0 < self.loom_write_erase_init < 2.0):
        raise ValueError(f"loom_write_erase_init must be in (0, 2), got {self.loom_write_erase_init!r}")
      if not (math.isfinite(self.loom_write_erase_max) and 0.0 < self.loom_write_erase_max < 2.0):
        raise ValueError(f"loom_write_erase_max must be in (0, 2), got {self.loom_write_erase_max!r}")
    if not isinstance(self.loom_mha_head_gate, bool):
      raise ValueError(f"loom_mha_head_gate must be bool, got {self.loom_mha_head_gate!r}")
    if type(self.loom_dme_enabled) is not bool:
      raise ValueError("loom_dme_enabled must be bool")
    if any(type(v) is not bool for v in (self.loom_dme_fuse_projections, self.loom_dme_fuse_tables,
                                       self.loom_dme_legacy_projection_layout, self.loom_dme_pallas_read,
                                       self.loom_dme_fused_ram_rom, self.loom_dme_broadcast_rom,
                                       self.loom_dme_legacy_tier0, self.loom_dme_write_gate)):
      raise ValueError("DME fusion switches must be bool")
    if self.loom_dme_enabled:
      if self.loom_dme_pallas_read and not self.loom_dme_fuse_projections:
        raise ValueError("DME Pallas read requires packed projections")
      if any(type(v) is not int or v <= 0 for v in (self.loom_dme_slots, self.loom_dme_groups)):
        raise ValueError("DME slots and groups must be positive integers")
      if type(self.loom_dme_ngram_slots) is not int or not (0 <= self.loom_dme_ngram_slots <= self.loom_dme_slots):
        raise ValueError("loom_dme_ngram_slots must be an integer in [0, loom_dme_slots]")
      if self.loom_dme_ngram_slots > 0:
        if self.loom_dme_fuse_tables:
          raise ValueError("loom_dme_fuse_tables cannot be combined with N-gram DME slots")
        if type(self.loom_dme_ngram_vocab_mult) is not int or self.loom_dme_ngram_vocab_mult <= 0:
          raise ValueError("loom_dme_ngram_vocab_mult must be a positive integer")
      if self.loom_backbone != "llama" or self.loom_attention != "splash":
        raise ValueError("Initial DME implementation supports the Llama/Splash Loom backbone")
    if self.rope_overwrite and self.loom_rope_dim > head_dim:
      raise ValueError("rope_overwrite requires loom_rope_dim <= head_dim")
    if not 0.0 < self.loom_static_read_gate_init < 1.1:
      raise ValueError(f"loom_static_read_gate_init must be in (0, 1.1), got {self.loom_static_read_gate_init}")
    if (self.loom_situ_beta1 != 0.0 or self.loom_situ_beta2 != 0.0) and not (
        math.isfinite(self.loom_situ_beta1) and self.loom_situ_beta1 > 0
        and math.isfinite(self.loom_situ_beta2) and self.loom_situ_beta2 > 0
    ):
      raise ValueError("SiTU requires both loom_situ_beta1 and loom_situ_beta2 to be finite positive numbers")
    if self.loom_attention not in ("splash", "dc_flash", "dc_ref", "pre_dc_flash", "pre_dc_ref"):
      raise ValueError(
          f"loom_attention must be 'splash', 'dc_flash', 'dc_ref', 'pre_dc_flash', or 'pre_dc_ref', got {self.loom_attention!r}"
      )
    if self.loom_attention != "splash":
      if self.loom_dc_num_groups <= 0 or num_heads % self.loom_dc_num_groups != 0:
        raise ValueError(
            f"num_query_heads ({num_heads}) must be divisible by loom_dc_num_groups ({self.loom_dc_num_groups})"
        )
      if self.loom_dc_rank <= 0:
        raise ValueError(f"loom_dc_rank must be positive, got {self.loom_dc_rank}")


# ==============================================================================
# 1. Parameter-Free Norms, Activations & Helper Builders
# ==============================================================================


def is_tpu_target(cfg: Any, mesh: Any = None) -> bool:
  """True on live TPU runtime as well as CPU-hosted TPU AOT compilation (`train_compile.py`)."""
  return (
      jax.default_backend() == "tpu"
      or (mesh is not None and getattr(mesh.devices.flat[0], "platform", "") == "tpu")
      or bool(getattr(cfg, "compile_topology", ""))
  )


def rms_norm_unit(x: Array, eps: float) -> Array:
  """Parameter-free RMSNorm over the last axis with FP32 statistics (Paper Eqs. 5, 6, 8)."""
  f = x.astype(jnp.float32)
  return (f * lax.rsqrt(jnp.mean(jnp.square(f), axis=-1, keepdims=True) + eps)).astype(x.dtype)


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def m_norm(M: Array, eps: float) -> Array:
  """Whole-matrix RMSNorm over `(-2, -1) = (k, d)` of `M` `[b, t, k, d]` (Paper Eq. 7)."""
  f = M.astype(jnp.float32)
  return (f * lax.rsqrt(jnp.mean(jnp.square(f), axis=(-2, -1), keepdims=True) + eps)).astype(M.dtype)


def _m_norm_fwd(M: Array, eps: float):
  f = M.astype(jnp.float32)
  s = lax.rsqrt(jnp.mean(jnp.square(f), axis=(-2, -1), keepdims=True) + eps)
  y = (f * s).astype(M.dtype)
  # Save (y, s) rather than raw M: y aliases the output and s is 1/(k*d) the size of M.
  return y, (y, s)


def _m_norm_bwd(eps: float, res, g: Array):
  del eps
  y, s = res
  yf, gf = y.astype(jnp.float32), g.astype(jnp.float32)
  gy = jnp.mean(gf * yf, axis=(-2, -1), keepdims=True)
  return ((s * (gf - yf * gy)).astype(y.dtype),)


m_norm.defvjp(_m_norm_fwd, _m_norm_bwd)


def m_shift_valid_mask(shape, segment_ids=None, positions=None) -> Array:
  """Valid previous-token mask `[b, t]` for `MShift` (excludes `t = 0` and packed segment boundaries)."""
  valid = jnp.broadcast_to(jnp.arange(shape[1])[None, :] > 0, shape[:2])
  if segment_ids is not None:
    prev_seg = jnp.concatenate((segment_ids[:, :1], segment_ids[:, :-1]), axis=1)
    valid &= (segment_ids == prev_seg) & (segment_ids != 0)
  if positions is not None:
    prev_pos = jnp.concatenate((positions[:, :1], positions[:, :-1]), axis=1)
    valid &= (positions == prev_pos + 1)
  return valid


def logit(p: float) -> float:
  return math.log(p / (1.0 - p))


def replicate_rank_up(lc: LoomConfig, num_heads: int, num_layers: int, mesh: Any, rank: int) -> bool:
  mode = str(lc.loom_replicate_rank_up).lower()
  if mode != "auto":
    return mode == "true"
  if mesh is None:
    return False
  fsdp = mesh.shape.get("fsdp", 1) * mesh.shape.get("fsdp_transpose", 1)
  if fsdp <= 1 or rank >= 64 * fsdp:
    return False
  return (num_layers * 6 * rank * num_heads * lc.loom_d_k * 16 / (2 ** 30)) <= 2.0


def dense_proj(features, init, axes: tuple[Optional[str], ...], cfg: Any, *,
               in_features=None, axis=-1, use_bias=False, quant=None, name: str):
  """Configure `layers.linears.DenseGeneral` with 3-arg or 5-arg initializer compatibility."""
  del in_features  # Linen DenseGeneral infers input shape from inputs on first call
  return linears.DenseGeneral(
      features=features,
      axis=axis,
      weight_dtype=cfg.weight_dtype,
      dtype=cfg.dtype,
      kernel_init=lambda k, s, dt, *_: init(k, s, dt),
      kernel_axes=axes,
      use_bias=use_bias,
      quant=quant,
      matmul_precision=cfg.matmul_precision,
      name=name,
  )


def mix_attention_outputs(mha, x: Array, context: Array, local_o: Array, *, gate_logits=None) -> Array:
  """Gate query-token context per head, then merge the unchanged localO bypass.

  Both the vector-stream projection and attention M write consume this mixture.
  The fused path supplies logits from its existing packed input projection.
  """
  if mha.loom_cfg.loom_mha_head_gate:
    if gate_logits is None:
      gate_logits = mha.W_head_gate(x)
    context = context * jax.nn.sigmoid(gate_logits)[..., None].astype(context.dtype)
  return local_o + context


def resolve_attention_outputs(
    mha, x: Array, xr: Array, context: Array, local_o: Array, *, gate_logits=None, mix_gates=None, xu_raw=None
) -> tuple[Array, Array]:
  """Return `(o_for_wo, o_for_m_write)` under scalar head gating or `n -> n` `context` head mixing."""
  mode = getattr(mha.loom_cfg, "loom_ctx_head_mix", "none")
  if mode == "none":
    o = mix_attention_outputs(mha, x, context, local_o, gate_logits=gate_logits)
    o = nn.with_logical_constraint(o, ("activation_batch", "activation_length", "activation_heads", "activation_kv"))
    return o, o
  mixed_ctx = mha.ctx_head_mix(context, x, xr, gate_logits=mix_gates, xu_raw=xu_raw)
  o_wo = nn.with_logical_constraint(
      local_o + mixed_ctx, ("activation_batch", "activation_length", "activation_heads", "activation_kv")
  )
  if mode == "both":
    return o_wo, o_wo
  o_write = nn.with_logical_constraint(
      local_o + context, ("activation_batch", "activation_length", "activation_heads", "activation_kv")
  )
  return o_wo, o_write


def rms_norm_layer(cfg: Any, name: str):
  """Standard `flax.linen.RMSNorm` with FP32 statistics."""
  return nn.RMSNorm(
      epsilon=cfg.normalization_layer_epsilon,
      dtype=cfg.dtype,
      param_dtype=cfg.weight_dtype,
      scale_init=nn.with_logical_partitioning(nn.initializers.ones, ("norm",)),
      name=name,
  )


def rotary_layer(cfg: Any, r_dim: int, name: str):
  """Standard `layers.embeddings.RotaryEmbedding` on an even `r_dim` subspace."""
  return embeddings.RotaryEmbedding(
      min_timescale=cfg.rope_min_timescale,
      max_timescale=cfg.rope_max_timescale,
      embedding_dims=r_dim,
      fprop_dtype=cfg.dtype,
      rope_half=getattr(cfg, "rope_half", False),
      name=name,
  )


def strict_causal_attention(query: Array, key: Array, value: Array, segment_ids,
                            cfg: Any, lc: LoomConfig, mesh: Any,
                            window: int, seq_minor_default: bool) -> Array:
  """Strictly causal (`s < t`, row `t = 0` returns zero) horizontal attention (Paper Eq. 8)."""
  t = query.shape[1]
  if lc.loom_splash and t % 128 == 0 and is_tpu_target(cfg, mesh):
    seq_minor = seq_minor_default if lc.loom_splash_seq_minor is None else bool(lc.loom_splash_seq_minor)
    return loom_pallas.strict_causal_splash(query, key, value, segment_ids, cfg, lc, mesh, window=window, seq_minor=seq_minor)

  cs = min(256, t)
  float32_logits = getattr(cfg, "float32_logits", False)
  outs = []
  for q0 in range(0, t, cs):
    q1 = min(q0 + cs, t)
    s0 = max(0, q0 - window) if window < t else 0
    tgt, src = jnp.arange(q0, q1)[:, None], jnp.arange(s0, q1)[None, :]
    valid = (src < tgt)[None]
    if window < q1:
      valid &= (src > tgt - window)
    if segment_ids is not None:
      valid &= segment_ids[:, q0:q1, None] == segment_ids[:, None, s0:q1]
    logits = jnp.einsum("bqnh,bsnh->bnqs", query[:, q0:q1], key[:, s0:q1])  # bqnh,bsnh->bnqs
    if float32_logits:
      logits = logits.astype(jnp.float32)
    logits = jnp.where(valid[:, None], logits, jnp.asarray(NEG_INF, logits.dtype))
    alpha = jax.nn.softmax(logits, axis=-1)
    alpha = jnp.where(jnp.any(valid[:, None], axis=-1, keepdims=True), alpha, jnp.asarray(0, alpha.dtype))
    outs.append(jnp.einsum("bnqs,bsnd->bqnd", alpha.astype(value.dtype), value[:, s0:q1]))  # bnqs,bsnd->bqnd
  return jnp.concatenate(outs, axis=1)


def scan_loom_layers(parent_module: nn.Module, cfg: Any, layer_cls: Any, length: int,
                     name: str, mesh: Any, quant: Any, loom_cfg: LoomConfig,
                     extra_bcast: int = 0):
  """Scan `length` homogeneous dual-stream `(x, M)` Loom layers using MaxText's `param_scan_axis`."""
  initializing = parent_module.is_mutable_collection("params")
  params_spec = cfg.param_scan_axis if initializing else ScanIn(cfg.param_scan_axis)
  scan_fn = nn.scan(
      layer_cls,
      variable_axes={
          "params": params_spec,
          "cache": 0,
          "intermediates": 0,
          "aqt": 0,
          "_overwrite_with_gradient": 0,
      },
      split_rngs={
          "params": True,
          "dropout": cfg.enable_dropout,
      },
      in_axes=(nn.broadcast,) * (3 + extra_bcast),
      length=length,
      unroll=int(getattr(cfg, "scan_layers_unroll", 1)),
      metadata_params={nn.PARTITION_NAME: "layers"},
  )
  return scan_fn(
      config=cfg,
      mesh=mesh,
      name=name,
      quant=quant,
      loom_cfg=loom_cfg,
      write_M=True,
      is_last_layer=False,
  )


# ==============================================================================
# 2. Matrix-Memory Primitives (`MShift`, `MRead`, `MWrite`, `LoomEmbedWrite`)
# ==============================================================================


class MShift(nn.Module):
  """Token-shift mixing `z * M[t-1] + (1 - z) * M[t]` per slot `k` (Paper Eq. 7)."""

  config: Any
  loom_cfg: LoomConfig

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    d_k = lc.loom_d_k
    self.W_sg = dense_proj(d_k, nn.initializers.zeros, ("embed", "kv"), cfg, name="W_sg")
    self.b_sg = self.param(
        "b_sg",
        nn.with_logical_partitioning(nn.initializers.constant(logit(lc.loom_m_shift_init)), ("kv",)),
        (d_k,), cfg.weight_dtype,
    )

  def logits(self, x: Array) -> Array:
    return self.W_sg(x).astype(jnp.float32) + self.b_sg.astype(jnp.float32)  # btD,Dk->btk

  def __call__(self, M: Array, x: Array, segment_ids=None, positions=None) -> Array:
    M_prev = jnp.concatenate((M[:, :1], M[:, :-1]), axis=1)
    z = jax.nn.sigmoid(self.logits(x)).astype(M.dtype)[..., None]
    mixed = z * M_prev + (jnp.asarray(1, M.dtype) - z) * M
    valid = m_shift_valid_mask(M.shape, segment_ids, positions)
    return jnp.where(valid[..., None, None], mixed, M)


class MRead(nn.Module):
  """Vertical linear-attention read over per-token matrix memory `M` (Paper Eq. 5)."""

  config: Any
  loom_cfg: LoomConfig
  up_lead_axis: Optional[str] = "embed"
  is_value_arm: bool = False
  up_init_override: Any = None

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n, d_k, d_r = cfg.num_query_heads, lc.loom_d_k, lc.loom_d_r
    loom_init = nn.initializers.normal(lc.loom_init_std)
    zeros_init = nn.initializers.zeros
    up_init = self.up_init_override if self.up_init_override is not None else loom_init

    read_open = float(lc.loom_read_gate_init)
    stat_bias = math.log(lc.loom_static_read_gate_init / (1.1 - lc.loom_static_read_gate_init))
    qbar_init = nn.initializers.normal(d_k ** -0.5) if self.is_value_arm else zeros_init

    self.W_r2 = dense_proj((n, d_k), up_init, (self.up_lead_axis, "q_heads", "kv"), cfg,
                           in_features=d_r, use_bias=True, name="W_r2")
    self.W_rg = dense_proj(n, zeros_init, ("embed", "q_heads"), cfg, name="W_rg")
    self.b_rg = self.param(
        "b_rg", nn.with_logical_partitioning(nn.initializers.constant(logit(read_open)), ("q_heads",)),
        (n,), cfg.weight_dtype,
    )
    self.q_bar = self.param(
        "q_bar", nn.with_logical_partitioning(qbar_init, ("q_heads", "kv")),
        (n, d_k), cfg.weight_dtype,
    )
    self.W_rg_bar = dense_proj(n, zeros_init, ("embed", "q_heads"), cfg, name="W_rg_bar")
    self.b_rg_bar = self.param(
        "b_rg_bar", nn.with_logical_partitioning(nn.initializers.constant(stat_bias), ("q_heads",)),
        (n,), cfg.weight_dtype,
    )

  def raw_ports(self, x: Array, xr: Array) -> tuple[Array, Array, Array]:
    """Raw `(qm_raw, dyn_gate_logits, stat_gate)` for fused TPU Pallas `read`."""
    cfg, lc = self.config, self.loom_cfg
    stat_init = float(lc.loom_static_read_gate_init)
    qm_raw = self.W_r2(xr)                                                    # btm,m(nk)->btnk
    dyn_logits = self.W_rg(x) + jnp.asarray(self.b_rg, cfg.dtype)             # btD,Dn->btn
    stat_logits = self.W_rg_bar(x) + jnp.asarray(self.b_rg_bar, cfg.dtype)    # btD,Dn->btn
    stat_gate = (1.1 / stat_init) * jax.nn.sigmoid(stat_logits)
    return qm_raw, dyn_logits, stat_gate

  def __call__(self, M: Array, x: Array, xr: Array, scale: Array) -> Array:
    cfg, lc = self.config, self.loom_cfg
    read_eps = float(lc.loom_read_key_eps)
    key_scale = float(lc.loom_read_key_scale)

    qm_raw, dyn_logits, g_bar = self.raw_ports(x, xr)
    g = jax.nn.sigmoid(dyn_logits)[..., None]                                 # btn->btn1
    qm_dyn = key_scale * g * rms_norm_unit(qm_raw, read_eps)                  # btn1,btnk->btnk
    qm_stat = jnp.asarray(self.q_bar, M.dtype) * g_bar[..., None]             # nk,btn1->btnk
    u = jnp.einsum("btnk,btkd->btnd", qm_dyn, M) + jnp.einsum("btnk,btkd->btnd", qm_stat, M)
    return (u.astype(jnp.float32) * scale.astype(jnp.float32)).astype(cfg.dtype)


class MWrite(nn.Module):
  """Vertical outer-product write into per-token matrix memory `M` (Paper Eq. 6)."""

  config: Any
  loom_cfg: LoomConfig
  up_lead_axis: Optional[str] = "embed"
  enable_erase: bool = True

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n, d_k, d_r = cfg.num_query_heads, lc.loom_d_k, lc.loom_d_r
    loom_init = nn.initializers.normal(lc.loom_init_std)
    erase_mode = lc.loom_write_erase if self.enable_erase else "none"

    self.W_w2 = dense_proj((n, d_k), loom_init, (self.up_lead_axis, "q_heads", "kv"), cfg,
                           in_features=d_r, use_bias=True, name="W_w2")
    self.W_wg = dense_proj(n, loom_init, ("embed", "q_heads"), cfg, name="W_wg")
    self.b_wg = self.param(
        "b_wg", nn.with_logical_partitioning(nn.initializers.constant(logit(lc.loom_write_gate_init)), ("q_heads",)),
        (n,), cfg.weight_dtype,
    )
    if erase_mode == "xw":
      self.W_eg = dense_proj(n, loom_init, (self.up_lead_axis, "q_heads"), cfg,
                             in_features=d_r, name="W_eg")
    elif erase_mode == "x":
      self.W_eg = dense_proj(n, loom_init, ("embed", "q_heads"), cfg, name="W_eg")
    if erase_mode != "none":
      erase_bias = logit(0.5 * float(lc.loom_write_erase_init))
      self.b_eg = self.param(
          "b_eg", nn.with_logical_partitioning(nn.initializers.constant(erase_bias), ("q_heads",)),
          (n,), cfg.weight_dtype,
      )

  def factors(self, o: Array, x: Array, xw: Array, *, wg_raw: Optional[Array] = None,
              eg_raw: Optional[Array] = None):
    """Raw `(o, wg_logits, km_raw[, eg_logits])` write factors (used by fused TPU Pallas `write`)."""
    cfg, lc = self.config, self.loom_cfg
    erase_mode = lc.loom_write_erase if self.enable_erase else "none"
    km_raw = self.W_w2(xw)                                                    # btm,m(nk)->btnk
    wg_proj = self.W_wg(x) if wg_raw is None else wg_raw
    wg_logits = wg_proj + jnp.asarray(self.b_wg, cfg.dtype)                   # btD,Dn->btn
    if erase_mode == "none":
      return o, wg_logits, km_raw
    if eg_raw is not None:
      eg_proj = eg_raw
    elif erase_mode == "xw":
      eg_proj = self.W_eg(xw)                                                 # btm,mn->btn
    else:
      eg_proj = self.W_eg(x)                                                  # btD,Dn->btn
    eg_logits = eg_proj + jnp.asarray(self.b_eg, cfg.dtype)
    return o, wg_logits, km_raw, eg_logits

  def __call__(self, o: Array, x: Array, xw: Array) -> Array:
    cfg, lc = self.config, self.loom_cfg
    write_eps = float(lc.loom_write_eps if lc.loom_write_eps is not None else cfg.normalization_layer_epsilon)
    o, wg_logits, km_raw = self.factors(o, x, xw)[:3]
    km = rms_norm_unit(km_raw, write_eps) * jax.nn.sigmoid(wg_logits)[..., None]  # btnk,btn1->btnk
    dM = jnp.einsum("btnk,btnd->btkd", km, o)                                 # btnk,btnd->btkd
    return dM.astype(cfg.dtype)


def apply_m_write_group(
    M_f32: Array,
    factors: tuple,
    write_eps: float,
    dt: Any,
    *,
    content_divisor: Optional[float] = None,
    erase_max: Optional[float] = None,
) -> Array:
  """Reference FP32 single-group `(erase +) outer-product write` matching `loom_pallas.write`."""
  if erase_max is None:
    o, wg_logits, km_raw = factors
    eg_logits = None
  else:
    o, wg_logits, km_raw, eg_logits = factors
  a_f32 = rms_norm_unit(km_raw.astype(jnp.float32), write_eps)                # btnk
  content_f32 = (rms_norm_unit(o.astype(jnp.float32), write_eps)
                 if content_divisor is None else o.astype(jnp.float32) / float(content_divisor))
  c_f32 = jax.nn.sigmoid(wg_logits.astype(jnp.float32))[..., None] * content_f32
  dM_write = jax.lax.dot_general(
      a_f32.astype(dt), c_f32.astype(dt), (((2,), (2,)), ((0, 1), (0, 1))),
      preferred_element_type=jnp.float32,
  )
  if eg_logits is None:
    return M_f32 + dM_write
  d_k = M_f32.shape[-2]
  k_unit = a_f32 * (1.0 / math.sqrt(d_k))                                     # btnk (unit L2 per head)
  e = 2.0 * jax.nn.sigmoid(eg_logits.astype(jnp.float32))                     # btn in (0, 2)
  gram = jax.lax.dot_general(
      k_unit, k_unit, (((3,), (3,)), ((0, 1), (0, 1))),
      preferred_element_type=jnp.float32,
  )                                                                           # btnm
  q = jnp.sum((e[..., :, None] * e[..., None, :]) * jnp.square(gram), axis=(-2, -1))
  beta_max = float(erase_max)
  eta = beta_max * jax.lax.rsqrt(beta_max * beta_max + q)                     # bt
  u = jax.lax.dot_general(
      k_unit, M_f32, (((3,), (2,)), ((0, 1), (0, 1))),
      preferred_element_type=jnp.float32,
  )                                                                           # btnd
  eu = (eta[..., None] * e)[..., None] * u                                    # btnd
  dM_erase = jax.lax.dot_general(
      k_unit, eu, (((2,), (2,)), ((0, 1), (0, 1))),
      preferred_element_type=jnp.float32,
  )                                                                           # btkd
  return M_f32 - dM_erase + dM_write


class KroneckerOutProj(nn.Module):
  """Multi-mode Kronecker output projection `W^O(x) = sum_{k=1}^K U_k(x) \\otimes V_k`."""

  config: Any
  loom_cfg: LoomConfig
  up_lead_axis: Optional[str] = "embed"
  quant: Any = None

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n, d = cfg.num_query_heads, cfg.head_dim
    k_modes, d_r = lc.loom_wo_modes, lc.loom_d_r
    loom_init = nn.initializers.normal(lc.loom_init_std)
    # Match step-0 entrywise variance of dense `W_o ~ N(0, sigma_0^2)`:
    # Var(sum_{k=1}^K U_bar[j,k,i] * V[k,a,c]) = K * (1/n) * (sigma_0^2 * n / K) = sigma_0^2.
    v_init = nn.initializers.normal(lc.loom_init_std * math.sqrt(n / k_modes))
    ubar_init = nn.initializers.normal(n ** -0.5)

    self.V = self.param(
        "V", nn.with_logical_partitioning(v_init, (None, "kv", None)),
        (k_modes, d, d), cfg.weight_dtype,
    )
    self.U_bar = self.param(
        "U_bar", nn.with_logical_partitioning(ubar_init, ("q_heads", None, None)),
        (n, k_modes, n), cfg.weight_dtype,
    )
    if lc.loom_wo_type == "kronecker_dynamic":
      zeros_init = nn.initializers.zeros
      read_open = float(lc.loom_read_gate_init)
      stat_bias = math.log(lc.loom_static_read_gate_init / (1.1 - lc.loom_static_read_gate_init))
      self.W_u2 = dense_proj(
          (n, k_modes, n), loom_init, (self.up_lead_axis, "q_heads", None, None), cfg,
          in_features=d_r, use_bias=True, quant=self.quant, name="W_u2",
      )
      self.W_rg = dense_proj((n, k_modes), zeros_init, ("embed", "q_heads", None), cfg, quant=self.quant, name="W_rg")
      self.b_rg = self.param(
          "b_rg", nn.with_logical_partitioning(nn.initializers.constant(logit(read_open)), ("q_heads", None)),
          (n, k_modes), cfg.weight_dtype,
      )
      self.W_rg_bar = dense_proj((n, k_modes), zeros_init, ("embed", "q_heads", None), cfg, quant=self.quant, name="W_rg_bar")
      self.b_rg_bar = self.param(
          "b_rg_bar", nn.with_logical_partitioning(nn.initializers.constant(stat_bias), ("q_heads", None)),
          (n, k_modes), cfg.weight_dtype,
      )

  def __call__(self, o: Array, x: Array, xr: Array, *, gate_logits=None) -> Array:
    cfg, lc = self.config, self.loom_cfg
    prec = jax.lax.Precision(cfg.matmul_precision)
    u_bar = jnp.asarray(self.U_bar, o.dtype)                                    # jki
    v = jnp.asarray(self.V, o.dtype)                                            # kac
    if lc.loom_wo_type == "kronecker_static":
      o_tilde = jnp.einsum("jki,btia->btjka", u_bar, o, precision=prec)
    else:
      read_eps = float(lc.loom_read_key_eps)
      key_scale = float(lc.loom_read_key_scale)
      stat_init = float(lc.loom_static_read_gate_init)
      u_raw = self.W_u2(xr)                                                     # btm,m(jki)->btjki
      if gate_logits is None:
        dyn_raw, stat_raw = self.W_rg(x), self.W_rg_bar(x)                      # btD,D(jk)->btjk
      else:
        dyn_raw, stat_raw = gate_logits
      dyn_logits = dyn_raw + jnp.asarray(self.b_rg, cfg.dtype)
      stat_logits = stat_raw + jnp.asarray(self.b_rg_bar, cfg.dtype)
      g = jax.nn.sigmoid(dyn_logits)[..., None]                                 # btjk1
      g_bar = ((1.1 / stat_init) * jax.nn.sigmoid(stat_logits))[..., None]      # btjk1
      u_dyn = key_scale * g * rms_norm_unit(u_raw, read_eps)                    # btjki
      u = (u_dyn + u_bar * g_bar).astype(o.dtype)
      o_tilde = jnp.einsum("btjki,btia->btjka", u, o, precision=prec)
    dx = jnp.einsum("btjka,kac->btjc", o_tilde, v, precision=prec)
    return dx.reshape(o.shape[:2] + (cfg.emb_dim,))


class ContextHeadMix(nn.Module):
  """`I_n`-anchored dynamic `n -> n` cross-head mixer on horizontal attention `context` (`o^ctx`)."""

  config: Any
  loom_cfg: LoomConfig
  up_lead_axis: Optional[str] = "embed"
  quant: Any = None

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n, d = cfg.num_query_heads, cfg.head_dim
    d_u = lc.loom_ctx_mix_d_r or lc.loom_d_r
    r_mix = lc.loom_ctx_mix_rank
    loom_init = nn.initializers.normal(lc.loom_init_std)
    zeros_init = nn.initializers.zeros
    read_open = float(lc.loom_read_gate_init)
    stat_bias = math.log(lc.loom_static_read_gate_init / (1.1 - lc.loom_static_read_gate_init))

    if lc.loom_ctx_mix_d_r > 0:
      self.W_u1 = dense_proj(d_u, loom_init, ("embed", None), cfg, quant=self.quant, name="W_u1")
    self.W_rg_bar = dense_proj(n, zeros_init, ("embed", "q_heads"), cfg, quant=self.quant, name="W_rg_bar")
    self.b_rg_bar = self.param(
        "b_rg_bar", nn.with_logical_partitioning(nn.initializers.constant(stat_bias), ("q_heads",)),
        (n,), cfg.weight_dtype,
    )
    if r_mix > 0:
      # DC-dw-style n -> r -> n low-rank dynamic mix matching standalone DC2 step-0 RMS (~0.006)
      w_std = 0.18 / math.sqrt(r_mix * n * d_u)
      self.W_dw = dense_proj(
          (2, r_mix, n), nn.initializers.normal(w_std), (self.up_lead_axis, None, None, "q_heads"), cfg,
          in_features=d_u, use_bias=True, quant=self.quant, name="W_dw",
      )
      return

    self.W_u2 = dense_proj(
        (n, n), loom_init, (self.up_lead_axis, "q_heads", None), cfg,
        in_features=d_u, use_bias=True, quant=self.quant, name="W_u2",
    )
    self.W_rg = dense_proj(n, zeros_init, ("embed", "q_heads"), cfg, quant=self.quant, name="W_rg")
    self.b_rg = self.param(
        "b_rg", nn.with_logical_partitioning(nn.initializers.constant(logit(read_open)), ("q_heads",)),
        (n,), cfg.weight_dtype,
    )
    if lc.loom_ctx_key_mode == "shared":
      self.W_ok = self.param(
          "W_ok", nn.with_logical_partitioning(zeros_init, ("kv", None)),
          (d, n), cfg.weight_dtype,
      )
    elif lc.loom_ctx_key_mode == "per_head":
      self.W_ok = self.param(
          "W_ok", nn.with_logical_partitioning(zeros_init, ("q_heads", "kv", None)),
          (n, d, n), cfg.weight_dtype,
      )
    if lc.loom_ctx_key_mode != "none":
      self.W_cg = self.param(
          "W_cg", nn.with_logical_partitioning(zeros_init, ("q_heads", "kv")),
          (n, d), cfg.weight_dtype,
      )
      self.W_cg_bar = self.param(
          "W_cg_bar", nn.with_logical_partitioning(zeros_init, ("q_heads", "kv")),
          (n, d), cfg.weight_dtype,
      )

  def __call__(self, context: Array, x: Array, xr: Array, *, gate_logits=None, xu_raw=None) -> Array:
    cfg, lc = self.config, self.loom_cfg
    read_eps = float(lc.loom_read_key_eps)
    key_scale = float(lc.loom_read_key_scale)
    stat_init = float(lc.loom_static_read_gate_init)
    prec = jax.lax.Precision(cfg.matmul_precision)

    if lc.loom_ctx_mix_d_r > 0:
      h_u = nn.gelu(self.W_u1(x) if xu_raw is None else xu_raw)
    else:
      h_u = xr

    if lc.loom_ctx_mix_rank > 0:
      raw_dw = self.W_dw(h_u)                                                   # btm,m(2rn)->bt2rn
      w1_raw, w2 = raw_dw[:, :, 0], raw_dw[:, :, 1]                             # btrn, btrn
      w1 = rms_norm_unit(w1_raw, read_eps).astype(context.dtype)                # btri (n -> r)
      w2 = w2.astype(context.dtype)                                             # btrj (r -> n)
      stat_raw = self.W_rg_bar(x) if gate_logits is None else gate_logits[1]
      stat_logits = stat_raw + jnp.asarray(self.b_rg_bar, cfg.dtype)
      g_bar = ((1.1 / stat_init) * jax.nn.sigmoid(stat_logits))[..., None]      # btj1
      h_ctx = jnp.einsum("btri,btid->btrd", w1, context, precision=prec)
      mixed = jnp.einsum("btrj,btrd->btjd", w2, h_ctx, precision=prec)
      return (context * g_bar.astype(context.dtype) + mixed).astype(context.dtype)

    q_mix = self.W_u2(h_u)                                                      # btm,m(ji)->btji
    if gate_logits is None:
      dyn_raw, stat_raw = self.W_rg(x), self.W_rg_bar(x)                        # btD,Dj->btj
    else:
      dyn_raw, stat_raw = gate_logits
    if lc.loom_ctx_key_mode == "none":
      u_raw = q_mix
    else:
      o_hat = m_norm(context, read_eps)                                         # btid (whole-(n,d) RMSNorm)
      w_ok = jnp.asarray(self.W_ok, o_hat.dtype)
      if lc.loom_ctx_key_mode == "shared":
        k_ctx = jnp.einsum("btid,dr->btir", o_hat, w_ok, precision=prec)
      else:
        k_ctx = jnp.einsum("btid,idr->btir", o_hat, w_ok, precision=prec)
      u_raw = q_mix + jnp.einsum("btjr,btir->btji", q_mix, k_ctx, precision=prec)
      dyn_raw = dyn_raw + jnp.einsum("btjd,jd->btj", o_hat, jnp.asarray(self.W_cg, o_hat.dtype), precision=prec)
      stat_raw = stat_raw + jnp.einsum("btjd,jd->btj", o_hat, jnp.asarray(self.W_cg_bar, o_hat.dtype), precision=prec)

    dyn_logits = dyn_raw + jnp.asarray(self.b_rg, cfg.dtype)
    stat_logits = stat_raw + jnp.asarray(self.b_rg_bar, cfg.dtype)
    g = jax.nn.sigmoid(dyn_logits)[..., None]                                   # btj1
    g_bar = ((1.1 / stat_init) * jax.nn.sigmoid(stat_logits))[..., None]        # btj1
    u_dyn = (key_scale * g * rms_norm_unit(u_raw, read_eps)).astype(context.dtype)  # btji
    mixed = jnp.einsum("btji,btid->btjd", u_dyn, context, precision=prec)
    return (context * g_bar.astype(context.dtype) + mixed).astype(context.dtype)


class LoomEmbedWrite(nn.Module):
  """Initializes `M` `[b, t, k, d]` from token embeddings `x` via `MWrite` (Paper Eq. 10)."""

  config: Any
  loom_cfg: LoomConfig

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n, d, d_r = cfg.num_query_heads, cfg.head_dim, lc.loom_d_r
    loom_init = nn.initializers.normal(lc.loom_init_std)

    self.W_e = dense_proj((n, d), loom_init, ("embed", "q_heads", "kv"), cfg, name="W_e")
    self.W_w1 = dense_proj(d_r, loom_init, ("embed", None), cfg, name="W_w1")
    self.m_write = MWrite(config=cfg, loom_cfg=lc, up_lead_axis="embed", enable_erase=False, name="m_write")

  def __call__(self, x: Array) -> Array:
    cfg, lc = self.config, self.loom_cfg
    write_eps = float(lc.loom_write_eps if lc.loom_write_eps is not None else cfg.normalization_layer_epsilon)

    o = self.W_e(x)                                                           # btD,D(nd)->btnd
    o = (
        (o.astype(jnp.float32) / float(lc.loom_embed_write_divisor)).astype(cfg.dtype)
        if lc.loom_embed_write_divisor else rms_norm_unit(o, write_eps)
    )
    xw = nn.gelu(self.W_w1(x))                                                # btD,Dm->btm
    return self.m_write(o, x, xw)                                             # btnk,btnd->btkd


# ==============================================================================
# 3. LoomFormer Blocks (`LoomMHA`, `LoomDecoderLayer`, `LoomDecoder`)
# ==============================================================================


class PackedDMEEmbedding(nn.Module):
  """One physical table/gather; feature slices remain independent logical banks."""

  config: Any
  loom_cfg: LoomConfig

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    self.embedding = self.param(
        "embedding",
        nn.with_logical_partitioning(nn.initializers.normal(lc.loom_init_std), ("vocab", "embed")),
        (cfg.vocab_size, lc.loom_dme_groups * lc.loom_dme_slots * cfg.head_dim), cfg.weight_dtype,
    )

  def __call__(self, input_ids: Array) -> Array:
    cfg, lc = self.config, self.loom_cfg
    flat = jnp.take(jnp.asarray(self.embedding, cfg.dtype), input_ids, axis=0)
    flat = nn.with_logical_constraint(flat, ("activation_embed_and_logits_batch", "activation_length", "activation_embed"))
    return flat.reshape(input_ids.shape + (lc.loom_dme_groups, lc.loom_dme_slots, cfg.head_dim))


def _dme_ngram_multipliers(seed: int, segment_idx: int, ngram_size: int) -> np.ndarray:
  """Deterministic odd uint32 multipliers per (segment, ngram_size) for native 32-bit TPU hashing."""
  rng = np.random.default_rng(int(seed) + 10007 * int(segment_idx) + 997 * int(ngram_size))
  return (rng.integers(low=0, high=(1 << 30), size=(ngram_size,), dtype=np.uint32) * np.uint32(2)) + np.uint32(1)


def _resolve_repo_asset(rel_or_abs: str) -> str:
  if os.path.isabs(rel_or_abs) or os.path.exists(rel_or_abs):
    return rel_or_abs
  repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
  return os.path.join(repo_root, rel_or_abs)


def _dme_shifted_canon_ids(ids_u32: Array, shift: int, segment_ids, positions) -> Array:
  """Strictly causal, document-boundary-safe shifted canonical token IDs (0 at doc/seq start)."""
  b, t = ids_u32.shape
  if t <= shift:
    return jnp.zeros_like(ids_u32)
  prev = jnp.concatenate((jnp.zeros((b, shift), jnp.uint32), ids_u32[:, : t - shift]), axis=1)
  valid = jnp.concatenate((jnp.zeros((b, shift), jnp.bool_), jnp.ones((b, t - shift), jnp.bool_)), axis=1)
  if segment_ids is not None:
    prev_seg = jnp.concatenate((segment_ids[:, :shift], segment_ids[:, : t - shift]), axis=1)
    valid = valid & (segment_ids == prev_seg) & (segment_ids != 0)
  if positions is not None:
    valid = valid & (positions >= shift)
  return jnp.where(valid, prev, jnp.uint32(0))


class DeepMatrixEmbedding(nn.Module):
  """One segment's ROM lookup (Unigram and optional canonical Bigram+Trigram hash) and slot gating.

  Store [V, slots*d] with the existing embedding sharding axes; its logical
  matrix view is [V, slots, d]. This avoids sharding the odd head width75.
  The lookup is performed once outside the segment's layer scan.
  """

  config: Any
  loom_cfg: LoomConfig
  segment_idx: int = 0
  contextual: bool = False

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    uni_slots = lc.loom_dme_slots - lc.loom_dme_ngram_slots
    ng_slots = lc.loom_dme_ngram_slots
    if not lc.loom_dme_fuse_tables and uni_slots > 0:
      self.embedding = self.param(
          "embedding",
          nn.with_logical_partitioning(nn.initializers.normal(lc.loom_init_std), ("vocab", "embed")),
          (cfg.vocab_size, uni_slots * cfg.head_dim), cfg.weight_dtype,
      )
    if ng_slots > 0:
      tp_degree = max(
          1,
          getattr(cfg, "ici_tensor_parallelism", 1)
          * getattr(cfg, "ici_tensor_transpose_parallelism", 1)
          * getattr(cfg, "ici_tensor_sequence_parallelism", 1)
          * getattr(cfg, "ici_autoregressive_parallelism", 1),
      )
      base_v = lc.loom_dme_ngram_vocab_mult * cfg.vocab_size
      self._bi_prime = engram.find_nth_prime_after(base_v - 1, 2 * self.segment_idx)
      self._tri_prime = engram.find_nth_prime_after(base_v - 1, 2 * self.segment_idx + 1)
      bi_rows = ((self._bi_prime + tp_degree - 1) // tp_degree) * tp_degree
      tri_rows = ((self._tri_prime + tp_degree - 1) // tp_degree) * tp_degree
      seed = int(getattr(cfg, "init_weights_seed", 0))
      self._bi_mult = jnp.asarray(_dme_ngram_multipliers(seed, self.segment_idx, 2), dtype=jnp.uint32)
      self._tri_mult = jnp.asarray(_dme_ngram_multipliers(seed, self.segment_idx, 3), dtype=jnp.uint32)
      if lc.loom_dme_canonical_vocab_path:
        canon_np = np.load(_resolve_repo_asset(lc.loom_dme_canonical_vocab_path))
        if canon_np.shape != (cfg.vocab_size,):
          raise ValueError(f"Canonical vocab map shape {canon_np.shape} != ({cfg.vocab_size},)")
        self._canon_table = jnp.asarray(canon_np, dtype=jnp.uint32)
      else:
        self._canon_table = None
      self.bigram_embedding = self.param(
          "bigram_embedding",
          nn.with_logical_partitioning(nn.initializers.normal(lc.loom_init_std), ("vocab", "embed")),
          (bi_rows, ng_slots * cfg.head_dim), cfg.weight_dtype,
      )
      self.trigram_embedding = self.param(
          "trigram_embedding",
          nn.with_logical_partitioning(nn.initializers.normal(lc.loom_init_std), ("vocab", "embed")),
          (tri_rows, ng_slots * cfg.head_dim), cfg.weight_dtype,
      )
    if self.contextual:
      self.W_c = dense_proj(cfg.head_dim, nn.initializers.normal(lc.loom_init_std),
                            ("embed", None), cfg, name="W_c")
      self.b_w = self.param("b_w", nn.with_logical_partitioning(nn.initializers.zeros, (None,)),
                            (lc.loom_dme_slots,), cfg.weight_dtype)

  def __call__(self, input_ids: Array, x: Array, matrix=None,
               segment_ids=None, positions=None,
               canon_triplets=None) -> Array:
    cfg, lc = self.config, self.loom_cfg
    eps = float(cfg.normalization_layer_epsilon)
    uni_slots = lc.loom_dme_slots - lc.loom_dme_ngram_slots
    ng_slots = lc.loom_dme_ngram_slots
    if lc.loom_dme_fuse_tables:
      if matrix is None:
        raise ValueError("Packed DME bank requires its pre-looked-up feature slice")
    else:
      parts = []
      if uni_slots > 0:
        flat = jnp.take(jnp.asarray(self.embedding, cfg.dtype), input_ids, axis=0)
        flat = nn.with_logical_constraint(flat, ("activation_embed_and_logits_batch", "activation_length", "activation_embed"))
        parts.append(flat.reshape(input_ids.shape + (uni_slots, cfg.head_dim)))
      if ng_slots > 0:
        if canon_triplets is not None:
          c0, c1, c2 = canon_triplets
        else:
          c0 = self._canon_table[input_ids] if self._canon_table is not None else input_ids.astype(jnp.uint32)
          c1 = _dme_shifted_canon_ids(c0, 1, segment_ids, positions)
          c2 = _dme_shifted_canon_ids(c0, 2, segment_ids, positions)
        h_bi = (((c0 * self._bi_mult[0]) ^ (c1 * self._bi_mult[1])) % jnp.uint32(self._bi_prime)).astype(jnp.int32)
        h_tri = (((c0 * self._tri_mult[0]) ^ (c1 * self._tri_mult[1]) ^ (c2 * self._tri_mult[2]))
                 % jnp.uint32(self._tri_prime)).astype(jnp.int32)
        bi_flat = jnp.take(jnp.asarray(self.bigram_embedding, cfg.dtype), h_bi, axis=0)
        tri_flat = jnp.take(jnp.asarray(self.trigram_embedding, cfg.dtype), h_tri, axis=0)
        bi_flat = nn.with_logical_constraint(bi_flat, ("activation_embed_and_logits_batch", "activation_length", "activation_embed"))
        tri_flat = nn.with_logical_constraint(tri_flat, ("activation_embed_and_logits_batch", "activation_length", "activation_embed"))
        ng_sum = ((bi_flat.astype(jnp.float32) + tri_flat.astype(jnp.float32)) * (1.0 / math.sqrt(2.0))).astype(cfg.dtype)
        parts.append(ng_sum.reshape(input_ids.shape + (ng_slots, cfg.head_dim)))
      matrix = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-2)
    if self.contextual:
      query = rms_norm_unit(self.W_c(rms_norm_unit(x, eps)), eps)
      rows = rms_norm_unit(matrix, eps)
      logits = jnp.einsum("btkd,btd->btk", rows.astype(jnp.float32), query.astype(jnp.float32))
      logits = logits / math.sqrt(cfg.head_dim) + jnp.asarray(self.b_w, jnp.float32)
      matrix = matrix * jax.nn.sigmoid(logits).astype(matrix.dtype)[..., None]
    return m_norm(matrix, eps)


class LoomSharedXrDCProj(nn.Module):
  """Projects grouped DC2 `(pre_w1, pre_w2, post_w1, post_w2)` directly from Loom's `xr` bottleneck."""

  config: Any
  loom_cfg: LoomConfig
  up_lead_axis: Optional[str] = "embed"

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n, D = cfg.num_query_heads, cfg.emb_dim
    G, R, d_r = lc.loom_dc_num_groups, lc.loom_dc_rank, lc.loom_d_r
    M = n // G
    # Match step-0 cross-head perturbation std (~0.0034) of standalone `DynamicWeightProjection`
    w_std = 0.16 / ((M + R) * math.sqrt(d_r))
    self.W_dc = dense_proj(
        (G * 4 * R, M),
        nn.initializers.normal(w_std),
        (self.up_lead_axis, None, "kv"),
        cfg,
        in_features=d_r,
        use_bias=True,
        name="W_dc",
    )
    if lc.loom_dc_use_dd:
      dd_std = math.sqrt(2.0 / (D + M)) * 0.005
      self.dd = dense_proj(
          (G, 2 * M),
          nn.initializers.normal(dd_std),
          ("embed", None, "kv"),
          cfg,
          name="dd",
      )

  def unpack_raw(self, raw_w: Array, dd_raw: Optional[Array] = None):
    cfg, lc = self.config, self.loom_cfg
    G, R = lc.loom_dc_num_groups, lc.loom_dc_rank
    M = cfg.num_query_heads // G
    eps = float(cfg.normalization_layer_epsilon)
    raw_6d = raw_w.reshape(raw_w.shape[:2] + (G, 4, R, M))
    pre_w1_raw, post_w1_raw, pre_w2, post_w2 = [jnp.squeeze(t, axis=3) for t in jnp.split(raw_6d, 4, axis=3)]
    pre_w1 = rms_norm_unit(pre_w1_raw, eps)
    post_w1 = rms_norm_unit(post_w1_raw, eps)
    if not lc.loom_dc_use_dd:
      return (pre_w1, pre_w2, None), (post_w1, post_w2, None)
    dd_act = nn.tanh(dd_raw)
    pre_dd, post_dd = jnp.split(dd_act, 2, axis=-1)
    return (pre_w1, pre_w2, pre_dd), (post_w1, post_w2, post_dd)

  def __call__(self, x: Array, xr: Array):
    raw_w = self.W_dc(xr)
    dd_raw = self.dd(x) if self.loom_cfg.loom_dc_use_dd else None
    return self.unpack_raw(raw_w, dd_raw)


class LoomPreDCProj(nn.Module):
  """Projects `I_M`-anchored full `M x M` within-group pre-compose weights `w_pre [B, T, G, M, M]` from shared `xr`.

  Omits a separate diagonal `dd` (`W_rg_bar`): `MRead_Q` already gates the NoPE query subspace, and
  full `M x M` `u_dyn` includes its own diagonal entry `1 + u_dyn[h, h] in (0, 2)`.
  """

  config: Any
  loom_cfg: LoomConfig
  up_lead_axis: Optional[str] = "embed"

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n, d_r = cfg.num_query_heads, lc.loom_d_r
    G = lc.loom_dc_num_groups
    M = n // G
    loom_init = nn.initializers.normal(lc.loom_init_std)
    zeros_init = nn.initializers.zeros

    self.W_u2 = dense_proj(
        (G, M, M), loom_init, (self.up_lead_axis, None, None, None), cfg,
        in_features=d_r, use_bias=True, name="W_u2",
    )
    self.W_rg = dense_proj((G, M), zeros_init, ("embed", None, None), cfg, name="W_rg")
    self.b_rg = self.param(
        "b_rg", nn.with_logical_partitioning(nn.initializers.constant(logit(0.02)), (None, None)),
        (G, M), cfg.weight_dtype,
    )

  def __call__(self, x: Array, xr: Array, *, gate_logits=None) -> Array:
    cfg, lc = self.config, self.loom_cfg
    G = lc.loom_dc_num_groups
    M = cfg.num_query_heads // G
    read_eps = float(lc.loom_read_key_eps)
    off_scale = M ** -0.5

    u_raw = self.W_u2(xr)                                                       # btm,m(ghm)->btghm
    dyn_raw = self.W_rg(x) if gate_logits is None else gate_logits              # btD,D(gh)->btgh
    dyn_logits = (dyn_raw + jnp.asarray(self.b_rg, cfg.dtype)).astype(jnp.float32)
    g = jax.nn.sigmoid(dyn_logits)[..., None]                                   # btgh1
    u_dyn = off_scale * g * rms_norm_unit(u_raw, read_eps).astype(jnp.float32)  # btghm
    return u_dyn + jnp.eye(M, dtype=jnp.float32)[None, None, None]


class LoomMHA(nn.Module):
  """Loom Multi-Head Attention sub-layer on Llama backbone (Paper Section 3.2 Eqs. 5-8)."""

  config: Any
  loom_cfg: LoomConfig
  mesh: Any
  write_M: bool = True

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n, d = cfg.num_query_heads, cfg.head_dim
    d_r, r_dim = lc.loom_d_r, lc.loom_rope_dim
    loom_init = nn.initializers.normal(lc.loom_init_std)
    up_lead = None if replicate_rank_up(lc, n, cfg.num_decoder_layers, self.mesh, d_r) else "embed"

    self.m_shift = MShift(config=cfg, loom_cfg=lc, name="m_shift")
    self.W_r1 = dense_proj(d_r, loom_init, ("embed", None), cfg, name="W_r1")

    parent = self
    def vo_clone_init(_key, shape, dtype):
      src = nn.meta.unbox(parent.variables["params"]["read_o"]["W_r2"]["kernel"])
      return jnp.reshape(src, shape).astype(dtype)

    v_up_init = vo_clone_init if lc.loom_clone_vo_init else None
    self.read_q = MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="read_q")
    self.read_k = MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="read_k")
    self.read_o = MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="read_o")
    self.read_v = MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, is_value_arm=True,
                        up_init_override=v_up_init, name="read_v")
    self.c_qk = self.param("c_qk", nn.with_logical_partitioning(nn.initializers.ones, (None,)), (1,), cfg.weight_dtype)
    self.c_vo = self.param("c_vo", nn.with_logical_partitioning(nn.initializers.ones, (None,)), (1,), cfg.weight_dtype)

    if lc.loom_dme_enabled:
      e_cfg = dataclasses.replace(lc, loom_d_k=lc.loom_dme_slots)

      def dme_vo_clone_init(_key, shape, dtype):
        source = nn.meta.unbox(parent.variables["params"]["dme_read_o"]["W_r2"]["kernel"])
        return jnp.reshape(source, shape).astype(dtype)

      for arm in ("q", "k", "o", "v"):
        # All four q_bar_e start at zero, including V. Dynamic reads remain active.
        reader = MRead(config=cfg, loom_cfg=e_cfg, up_lead_axis=up_lead,
                       up_init_override=dme_vo_clone_init if arm == "v" and lc.loom_clone_vo_init else None,
                       name=f"dme_read_{arm}")
        setattr(self, f"dme_read_{arm}", reader)

    self.W_q = dense_proj((n, r_dim), loom_init, ("embed", "q_heads", "kv"), cfg, name="W_q")
    self.W_k = dense_proj((n, r_dim), loom_init, ("embed", "kv_heads", "kv_head_dim"), cfg, name="W_k")
    self.rotary_q = rotary_layer(cfg, r_dim, name="rotary_q")
    self.rotary_k = rotary_layer(cfg, r_dim, name="rotary_k")
    if lc.loom_wo_type == "dense":
      self.W_o = dense_proj(cfg.emb_dim, loom_init, ("heads", "kv", "embed"), cfg,
                            in_features=(n, d), axis=(-2, -1), name="W_o")
    else:
      self.W_o = KroneckerOutProj(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="W_o")
    if lc.loom_mha_head_gate:
      # As in Gated Attention, use an ordinary random linear projection, no
      # identity-preserving bias. Adopt Loom's .006 initializer, not Qwen's .02.
      self.W_head_gate = dense_proj(n, loom_init, ("embed", "q_heads"), cfg, name="W_head_gate")
    if lc.loom_ctx_head_mix != "none":
      ctx_d_u = lc.loom_ctx_mix_d_r or d_r
      ctx_up_lead = None if replicate_rank_up(lc, n, cfg.num_decoder_layers, self.mesh, ctx_d_u) else "embed"
      self.ctx_head_mix = ContextHeadMix(config=cfg, loom_cfg=lc, up_lead_axis=ctx_up_lead, name="ctx_head_mix")

    if lc.loom_attention != "splash":
      if lc.loom_dc_qk_norm:
        self.q_norm_scale = self.param(
            "q_norm_scale", nn.with_logical_partitioning(nn.initializers.ones, ("norm",)),
            (lc.qk_nope_dim(d) + r_dim,), cfg.weight_dtype,
        )
        self.k_norm_scale = self.param(
            "k_norm_scale", nn.with_logical_partitioning(nn.initializers.ones, ("norm",)),
            (lc.qk_nope_dim(d) + r_dim,), cfg.weight_dtype,
        )
      if lc.loom_attention in ("pre_dc_flash", "pre_dc_ref"):
        self.pre_dc = LoomPreDCProj(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="pre_dc")
      elif lc.loom_dc_share_xr:
        self.dc_proj = LoomSharedXrDCProj(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="dc_proj")
      else:
        G, R = lc.loom_dc_num_groups, lc.loom_dc_rank
        M = n // G
        dyn_w_hid = M * R * 2
        self.q_dyn_w_proj = dc.DynamicWeightProjection(
            config=cfg,
            n_splits=2,
            num_heads=n,
            num_groups=G,
            input_dim=cfg.emb_dim,
            dynamic_w_init=math.sqrt(1.0 / dyn_w_hid) * 2.0 / (M + R) * 0.01,
            dynamic_d_init=(math.sqrt(2.0 / (cfg.emb_dim + M)) * 0.005) if lc.loom_dc_use_dd else None,
            dynamic_squeeze_ratio=max(1, M // R),
            dynamic_rank=R,
            dynamic_w_hidden_dim=dyn_w_hid,
            deterministic=True,
            dynamic_dropout_rate=0.0,
            name="q_dyn_w_proj",
        )

    if self.write_M:
      self.W_w1 = dense_proj(d_r, loom_init, ("embed", None), cfg, name="W_w1")
      self.m_write = MWrite(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="m_write")

  def compute_dc_args(self, x: Array, xr: Array, *, pre_dc_gates=None):
    lc = self.loom_cfg
    if lc.loom_attention in ("pre_dc_flash", "pre_dc_ref"):
      return self.pre_dc(x, xr, gate_logits=pre_dc_gates)
    if lc.loom_dc_share_xr:
      return self.dc_proj(x, xr)
    if lc.loom_dc_use_dd:
      return self.q_dyn_w_proj(x)
    # Standalone `DynamicWeightProjection` without `dd` (`dynamic_d_init=None`)
    raise ValueError("loom_dc_share_xr=False requires loom_dc_use_dd=True in standalone DynamicWeightProjection")

  def attend(self, q: Array, k: Array, v: Array, segment_ids, window: int,
             seq_minor_default: bool, dc_args=None) -> Array:
    cfg, lc = self.config, self.loom_cfg
    if lc.loom_attention == "splash":
      return strict_causal_attention(q, k, v, segment_ids, cfg, lc, self.mesh, window, seq_minor_default)
    seg = None if lc.loom_splash_ignore_segments else segment_ids
    res_name = lc.loom_splash_residual_name or None
    if lc.loom_attention in ("pre_dc_flash", "pre_dc_ref"):
      if lc.loom_attention == "pre_dc_ref":
        dot_prec = lax.Precision.HIGHEST if getattr(cfg, "matmul_precision", "") == "highest" else None
        return dc_pallas._reference_pre_dc_attention(
            q, k, v, dc_args, seg_ids=seg, dot_prec=dot_prec, strictly_causal=True
        )
      return dc_pallas.pre_dc_flash_attention(
          q, k, v, dc_args,
          decoder_segment_ids=seg,
          config=cfg,
          mesh=self.mesh,
          strictly_causal=True,
          residual_checkpoint_name=res_name,
      )
    pre_args, post_args = dc_args
    if lc.loom_attention == "dc_ref":
      dot_prec = lax.Precision.HIGHEST if getattr(cfg, "matmul_precision", "") == "highest" else None
      return dc_pallas._reference_dc2_attention(
          q, k, v, pre_args, post_args, seg_ids=seg, dot_prec=dot_prec, strictly_causal=True,
      )
    return dc_pallas.dc2_flash_attention(
        q, k, v, pre_args, post_args,
        decoder_segment_ids=seg,
        config=cfg,
        mesh=self.mesh,
        strictly_causal=True,
        residual_checkpoint_name=res_name,
    )

  def dme_reads(self, matrix: Array, x: Array, xr: Array):
    """Independent ROM ports, using one packed contraction or the existing read kernel.

    RAM and ROM raw keys never share a normalization. Packing is only across
    ROM heads, after each head's slot-axis normalization. ROM never sees MShift
    or MWrite; the optional kernel consumes the already-normalized segment ROM.
    """
    cfg, lc = self.config, self.loom_cfg
    arms = ("q", "k", "v", "o")
    def scale_outputs(outputs):
      scales = (self.c_qk[0], self.c_qk[0], self.c_vo[0], self.c_vo[0])
      return tuple((value.astype(jnp.float32) * scale.astype(jnp.float32)).astype(cfg.dtype)
                   for value, scale in zip(outputs, scales))
    if lc.loom_dme_fuse_projections:
      if self.is_initializing():
        # Materialize exactly the reference parameter tree, with O before V
        # for initialization cloning. These unused projections are DCE'd.
        for arm in ("o", "v", "q", "k"):
          getattr(self, f"dme_read_{arm}").raw_ports(x, xr)
      params = self.variables["params"]
      def kernel(path):
        return jnp.asarray(nn.meta.unbox(loom_pallas._lookup_subtree(params, path)["kernel"]), cfg.dtype)

      def project_packed(inputs, paths):
        # Keep the packed output intact. The generic projection helper splits
        # every arm, forcing dme_reads to concatenate the same activations back
        # together and adding reverse-pass layout conversions.
        weights = tuple(kernel(path).reshape(inputs.shape[-1], -1) for path in paths)
        return jax.lax.dot_general(
            jnp.asarray(inputs, cfg.dtype), jnp.concatenate(weights, axis=1),
            (((inputs.ndim - 1,), (0,)), ((), ())),
            precision=jax.lax.Precision(cfg.matmul_precision),
        )

      gate_paths = tuple((f"dme_read_{a}", name) for name in ("W_rg", "W_rg_bar") for a in arms)
      up_paths = tuple((f"dme_read_{a}", "W_r2") for a in arms)
      if lc.loom_dme_legacy_projection_layout:
        gates = loom_pallas._fused_x_projections(x, params, gate_paths, cfg.dtype, cfg.matmul_precision)
        addresses = loom_pallas._fused_x_projections(xr, params, up_paths, cfg.dtype, cfg.matmul_precision)
        raw = jnp.concatenate(tuple(addresses[(f"dme_read_{a}", "W_r2")] for a in arms), axis=-2)
        dyn_logits = jnp.concatenate(tuple(
            gates[(f"dme_read_{a}", "W_rg")] + jnp.asarray(getattr(self, f"dme_read_{a}").b_rg, cfg.dtype)
            for a in arms), axis=-1)
        stat_logits = jnp.concatenate(tuple(
            gates[(f"dme_read_{a}", "W_rg_bar")] + jnp.asarray(getattr(self, f"dme_read_{a}").b_rg_bar, cfg.dtype)
            for a in arms), axis=-1)
      else:
        gates = project_packed(x, gate_paths)
        addresses = project_packed(xr, up_paths)
        bias = jnp.concatenate(tuple(jnp.asarray(nn.meta.unbox(
            loom_pallas._lookup_subtree(params, path)["bias"]), cfg.dtype).reshape(-1)
            for path in up_paths))
        raw = (addresses + bias).reshape(x.shape[:-1] + (4 * cfg.num_query_heads, lc.loom_dme_slots))
        gate_width = 4 * cfg.num_query_heads
        dyn_logits = gates[..., :gate_width] + jnp.concatenate(tuple(
            jnp.asarray(getattr(self, f"dme_read_{a}").b_rg, cfg.dtype) for a in arms))
        stat_logits = gates[..., gate_width:] + jnp.concatenate(tuple(
            jnp.asarray(getattr(self, f"dme_read_{a}").b_rg_bar, cfg.dtype) for a in arms))
      q_bar = jnp.concatenate(tuple(jnp.asarray(getattr(self, f"dme_read_{a}").q_bar, matrix.dtype)
                                     for a in arms), axis=-2)
      static_gate = (1.1 / lc.loom_static_read_gate_init) * jax.nn.sigmoid(stat_logits)
      if (lc.loom_dme_pallas_read and lc.loom_pallas and not self.is_initializing()
          and is_tpu_target(cfg, self.mesh)):
        n, d = cfg.num_query_heads, matrix.shape[-1]
        # Pallas block specs reject a zero-width standard arm. One constant
        # coordinate is discarded below; the attention Q/K width stays unchanged.
        zero_standard = jnp.zeros(x.shape[:-1] + (n, 1), cfg.dtype)
        logits = jnp.split(dyn_logits, 4, axis=-1)
        outputs = loom_pallas.read(
            matrix, q_bar,
            raw[..., :n, :], logits[0], raw[..., n:2*n, :], logits[1],
            raw[..., 2*n:, :], logits[3], logits[2], zero_standard, zero_standard,
            qk_cols=d, read_epsilon=lc.loom_read_key_eps, key_scale=lc.loom_read_key_scale,
            forward_tile=lc.loom_pallas_read_tile, reverse_tile=128,
            chunk=lc.loom_pallas_read_chunk, vmem_mib=lc.loom_pallas_vmem_mib,
            static_gates=tuple(jnp.split(static_gate, 4, axis=-1)),
            keys_cnt=jnp.transpose(raw, (0, 3, 2, 1)),
            shift=None, m_norm=None, q_scale=1.0, stride_skew="auto",
        )
        return scale_outputs((outputs[0][..., :d], outputs[1][..., :d], *outputs[2:4]))
      dynamic = lc.loom_read_key_scale * jax.nn.sigmoid(dyn_logits)[..., None] * rms_norm_unit(raw, lc.loom_read_key_eps)
      packed = (dynamic + q_bar * static_gate[..., None]).astype(cfg.dtype)
    else:
      keys = {}
      for arm in ("o", "v", "q", "k"):
        port = getattr(self, f"dme_read_{arm}")
        raw, logits, static_gate = port.raw_ports(x, xr)
        dynamic = lc.loom_read_key_scale * jax.nn.sigmoid(logits)[..., None] * rms_norm_unit(raw, lc.loom_read_key_eps)
        static = jnp.asarray(port.q_bar, matrix.dtype) * static_gate[..., None]
        keys[arm] = (dynamic + static).astype(cfg.dtype)
      packed = jnp.concatenate(tuple(keys[a] for a in arms), axis=-2)
    values = jnp.einsum("bthk,btkd->bthd", packed, matrix,
                        precision=jax.lax.Precision(cfg.matmul_precision))
    outputs = jnp.split(values, 4, axis=-2)
    return scale_outputs(outputs)

  def project_o(self, o: Array, x: Array, xr: Array, *, gate_logits=None) -> Array:
    if self.loom_cfg.loom_wo_type == "dense":
      return self.W_o(o)
    return self.W_o(o, x, xr, gate_logits=gate_logits)

  def post_attn_write_factors(self, o_write: Array, h_post: Array):
    cfg, lc = self.config, self.loom_cfg
    if lc.loom_pallas and is_tpu_target(cfg, self.mesh) and not self.is_initializing():
      params = self.variables["params"]
      paths = (("W_w1",), ("m_write", "W_wg")) + ((("m_write", "W_eg"),) if lc.loom_write_erase == "x" else ())
      raw = loom_pallas._fused_x_projections(
          h_post, params, paths, cfg.dtype, cfg.matmul_precision
      )
      xw = nn.gelu(raw[("W_w1",)])
      eg_raw = raw[("m_write", "W_eg")] if lc.loom_write_erase == "x" else None
      return self.m_write.factors(o_write, h_post, xw, wg_raw=raw[("m_write", "W_wg")], eg_raw=eg_raw)
    xw = nn.gelu(self.W_w1(h_post))
    return self.m_write.factors(o_write, h_post, xw)

  def __call__(self, x: Array, positions: Array, segment_ids, M_in: Array, window: int, E=None):
    cfg, lc = self.config, self.loom_cfg
    d = cfg.head_dim
    use_dc = lc.loom_attention != "splash"
    fuse_qknorm = bool(use_dc and lc.loom_dc_qk_norm and lc.loom_dc_fuse_qknorm)

    x = nn.with_logical_constraint(x, ("activation_batch", "activation_length", "activation_embed"))
    if lc.loom_pallas and is_tpu_target(cfg, self.mesh):
      valid = m_shift_valid_mask(x.shape, segment_ids, positions)
      return loom_pallas.mha_forward(
          self, x, positions, segment_ids, M_in, window,
          use_qk_norm=fuse_qknorm, logit_scale_dim=d, valid_shift_mask=valid, E=E,
      )

    # 1. Vertical reads from shifted & normalized matrix memory M (Paper Eqs. 5, 7)
    eps = float(cfg.normalization_layer_epsilon)
    M_tilde = m_norm(self.m_shift(M_in, x, segment_ids, positions), eps)
    xr = nn.gelu(self.W_r1(x))                                                # btD,Dm->btm
    q_tilde = self.read_q(M_tilde, x, xr, self.c_qk[0])                       # btnk,btkd->btnd
    k_tilde = self.read_k(M_tilde, x, xr, self.c_qk[0])                       # btnk,btkd->btnd
    o_m = self.read_o(M_tilde, x, xr, self.c_vo[0])                           # btnk,btkd->btnd (run before read_v for vo_clone_init)
    v = self.read_v(M_tilde, x, xr, self.c_vo[0])                             # btnk,btkd->btnd
    if lc.loom_dme_enabled:
      if E is None:
        raise ValueError("DME-enabled attention requires its segment ROM")
      dq, dk, dv, do = self.dme_reads(E, x, xr)
      q_tilde, k_tilde, v, o_m = q_tilde + dq, k_tilde + dk, v + dv, o_m + do

    # 2. Append vector-stream RoPE, or overwrite the trailing M-read coordinates.
    nope_dim = lc.qk_nope_dim(d)
    q_tilde, k_tilde = q_tilde[..., :nope_dim], k_tilde[..., :nope_dim]
    qr_raw, kr_raw = self.W_q(x), self.W_k(x)                                 # btD,D(nr)->btnr
    if fuse_qknorm:
      q = rms_norm_unit(jnp.concatenate((q_tilde, qr_raw), axis=-1), eps) * jnp.asarray(self.q_norm_scale, cfg.dtype)
      k = rms_norm_unit(jnp.concatenate((k_tilde, kr_raw), axis=-1), eps) * jnp.asarray(self.k_norm_scale, cfg.dtype)
      q = jnp.concatenate((q[..., :nope_dim], self.rotary_q(q[..., nope_dim:], positions)), axis=-1)
      k = jnp.concatenate((k[..., :nope_dim], self.rotary_k(k[..., nope_dim:], positions)), axis=-1)
    else:
      qr = self.rotary_q(qr_raw, positions)
      kr = self.rotary_k(kr_raw, positions)
      q = jnp.concatenate((q_tilde, qr), axis=-1)                             # btnp,btnr->btnh (h = nope_dim + r)
      k = jnp.concatenate((k_tilde, kr), axis=-1)                             # btnd,btnr->btnh
      if use_dc and lc.loom_dc_qk_norm:
        q = rms_norm_unit(q, eps) * jnp.asarray(self.q_norm_scale, cfg.dtype)
        k = rms_norm_unit(k, eps) * jnp.asarray(self.k_norm_scale, cfg.dtype)

    q = nn.with_logical_constraint(q, ("activation_kv_batch", "activation_length", "activation_kv_heads", "activation_kv_head_dim"))
    k = nn.with_logical_constraint(k, ("activation_kv_batch", "activation_length", "activation_kv_heads", "activation_kv_head_dim"))
    v = nn.with_logical_constraint(v, ("activation_kv_batch", "activation_length", "activation_kv_heads", "activation_kv_head_dim"))

    # 3. Strictly causal horizontal attention + local bypass o_m, then write back to M (Paper Eq. 8)
    dc_args = self.compute_dc_args(x, xr) if use_dc else None
    q_scaled = q / jnp.sqrt(jnp.asarray(d, cfg.dtype))
    context = self.attend(q_scaled, k, v, segment_ids, window, seq_minor_default=True, dc_args=dc_args)
    o_wo, o_write = resolve_attention_outputs(self, x, xr, context, o_m)
    dx = self.project_o(o_wo, x, xr)                                          # btnd->btD

    if not self.write_M:
      return dx, M_in, None
    if lc.loom_post_attn_write:
      return dx, M_in, o_write
    xw = nn.gelu(self.W_w1(x))                                                # btD,Dm->btm
    return dx, M_in, self.m_write.factors(o_write, x, xw)


class LoomDecoderLayer(nn.Module):
  """Single LoomFormer block `(x, M) <- (x, M) + LoomMHA + FFN` (Paper Eqs. 9, 11)."""

  config: Any
  mesh: Any
  quant: Any = None
  loom_cfg: LoomConfig = LoomConfig()
  write_M: bool = True
  is_last_layer: bool = False

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    loom_init = nn.initializers.normal(lc.loom_init_std)
    write_here = self.write_M and not self.is_last_layer

    self.ln_1 = rms_norm_layer(cfg, "ln_1")
    self.loom_mha = LoomMHA(config=cfg, loom_cfg=lc, mesh=self.mesh, write_M=write_here, name="loom_mha")
    self.ln_2 = rms_norm_layer(cfg, "ln_2")

    ffn_x_dim = lc.loom_last_ffn_x_dim if self.is_last_layer else cfg.mlp_dim
    self.ffn_x = linears.MlpBlock(
        config=cfg,
        intermediate_dim=ffn_x_dim,
        activations=("silu", "linear"),
        kernel_init=lambda k, s, dt, *_: loom_init(k, s, dt),
        intermediate_dropout_rate=cfg.dropout_rate,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        use_bias=False,
        quant=self.quant,
        situ_gate_limit=float(lc.loom_situ_beta1),
        situ_up_limit=float(lc.loom_situ_beta2),
        name="ffn_x",
    )

    if write_here:
      n, d_r = cfg.num_query_heads, lc.loom_d_r
      up_lead = None if replicate_rank_up(lc, n, cfg.num_decoder_layers, self.mesh, d_r) else "embed"
      if lc.loom_serial_ffn_m:
        self.ln_m = rms_norm_layer(cfg, "ln_m")
      if lc.loom_ffn_m_type == "linear":
        self.ffn_m = dense_proj(cfg.emb_dim, loom_init, ("embed", "mlp"), cfg, quant=self.quant, name="ffn_m")
      else:
        self.ffn_m = linears.MlpBlock(
            config=cfg,
            intermediate_dim=lc.loom_ffn_m_dim,
            activations=("silu", "linear"),
            kernel_init=lambda k, s, dt, *_: loom_init(k, s, dt),
            intermediate_dropout_rate=cfg.dropout_rate,
            dtype=cfg.dtype,
            weight_dtype=cfg.weight_dtype,
            use_bias=False,
            quant=self.quant,
            name="ffn_m",
        )
      self.ffn_W_w1 = dense_proj(d_r, loom_init, ("embed", None), cfg, quant=self.quant, name="ffn_W_w1")
      self.ffn_m_write = MWrite(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="ffn_m_write")

    self.dropout = nn.Dropout(rate=cfg.dropout_rate, broadcast_dims=(-2,))

  def __call__(self, carry, decoder_segment_ids, decoder_positions,
               deterministic: bool = False, bcast_E: Optional[Array] = None,
               model_mode: str = MODEL_MODE_TRAIN):
    del model_mode
    cfg, lc = self.config, self.loom_cfg
    write_here = self.write_M and not self.is_last_layer
    carry_has_e = lc.loom_dme_enabled and not lc.loom_dme_broadcast_rom
    if carry_has_e:
      x, M, E = carry
    else:
      x, M = carry
      E = bcast_E if lc.loom_dme_enabled else None
    was_flat = M.ndim == 3
    if was_flat:
      M = M.reshape(x.shape[:2] + (lc.loom_d_k, cfg.head_dim))

    x = nn.with_logical_constraint(x, ("activation_batch", "activation_norm_length", "activation_embed"))
    x = checkpoint_name(x, "decoder_layer_input")

    # 1. LoomMHA sub-layer
    h1 = nn.with_logical_constraint(self.ln_1(x), ("activation_batch", "activation_norm_length", "activation_embed"))
    dx, M, attn_write = self.loom_mha(h1, decoder_positions, decoder_segment_ids, M, cfg.max_target_length, E=E)
    x_mid = x + nn.with_logical_constraint(dx, ("activation_batch", "activation_norm_length", "activation_embed"))

    # 2. Dual-branch FFN (`ffn_x` -> vector stream `x`; `ffn_m` -> matrix stream `M`, Paper Eq. 9)
    h2 = nn.with_logical_constraint(self.ln_2(x_mid), ("activation_batch", "activation_norm_length", "activation_embed"))
    if write_here and lc.loom_post_attn_write:
      attn_write = self.loom_mha.post_attn_write_factors(attn_write, h2)
    df_x = self.ffn_x(h2, deterministic=deterministic)                        # btD->btD
    df_x = nn.with_logical_constraint(df_x, ("activation_batch", "activation_norm_length", "activation_embed"))

    x_out = x_mid + df_x
    if write_here:
      # All three memory write factors use the same normalized residual.
      hm = nn.with_logical_constraint(
          self.ln_m(x_out), ("activation_batch", "activation_norm_length", "activation_embed")
      ) if lc.loom_serial_ffn_m else h2
      n, d = cfg.num_query_heads, cfg.head_dim
      write_eps = float(lc.loom_write_eps if lc.loom_write_eps is not None else cfg.normalization_layer_epsilon)
      if lc.loom_ffn_m_type == "linear":
        o_ffn = self.ffn_m(hm)
      else:
        o_ffn = self.ffn_m(hm, deterministic=deterministic)
      o_ffn = o_ffn.reshape(hm.shape[:2] + (n, d))
      xw_f = nn.gelu(self.ffn_W_w1(hm))                                       # btD,Dm->btm

      erase_max = float(lc.loom_write_erase_max) if lc.loom_write_erase != "none" else None
      ffn_write = self.ffn_m_write.factors(o_ffn, hm, xw_f)
      if lc.loom_pallas and is_tpu_target(cfg, self.mesh):
        M = loom_pallas.write(
            M, [attn_write, ffn_write],
            epsilon=write_eps, content_divisors=(None, 1.0), erase_max=erase_max,
            forward_tile=128, reverse_tile=128, vmem_mib=lc.loom_pallas_vmem_mib,
        )
      elif erase_max is not None:
        M_f32 = apply_m_write_group(
            M.astype(jnp.float32), attn_write, write_eps, cfg.dtype,
            content_divisor=None, erase_max=erase_max,
        )
        M_f32 = apply_m_write_group(
            M_f32, ffn_write, write_eps, cfg.dtype,
            content_divisor=1.0, erase_max=erase_max,
        )
        M = M_f32.astype(cfg.dtype)
      else:
        o_attn, wg_a_logits, km_a_raw = attn_write
        km_a = rms_norm_unit(km_a_raw, write_eps) * jax.nn.sigmoid(wg_a_logits)[..., None]  # btnk,btn1->btnk
        dM_attn = jnp.einsum("btnk,btnd->btkd", km_a, rms_norm_unit(o_attn, write_eps))     # btnk,btnd->btkd
        dM_ffn = self.ffn_m_write(o_ffn, hm, xw_f)                                          # btnk,btnd->btkd
        M = (M + dM_attn + dM_ffn).astype(cfg.dtype)

    x_out = self.dropout(x_out, deterministic=deterministic)
    x_out = nn.with_logical_constraint(x_out, ("activation_batch", "activation_norm_length", "activation_embed"))
    if was_flat:
      M = nn.with_logical_constraint(
          M.reshape(x_out.shape[:2] + (lc.loom_d_k * cfg.head_dim,)),
          ("activation_batch", "activation_norm_length", None),
      )
    return ((x_out, M, E) if carry_has_e else (x_out, M)), None


class LoomDecoder(nn.Module):
  """Dual-stream `(x, M)` LoomFormer decoder stack compatible with MaxText's `Transformer` & `OutputHead`."""

  config: Any
  shared_embedding: nn.Module
  mesh: Any
  quant: Any = None
  deep_embedding: Any = None

  def setup(self):
    from layers import models as models_lib

    cfg = self.config
    lc = LoomConfig.from_config(cfg)
    lc.validate(cfg.num_query_heads, cfg.head_dim, cfg.emb_dim)
    self.loom_cfg = lc

    self.emb_dropout = nn.Dropout(rate=cfg.dropout_rate, broadcast_dims=(-2,))
    self.embed_write = LoomEmbedWrite(config=cfg, loom_cfg=lc, name="embed_write")

    policy = models_lib.get_remat_policy(cfg)
    RematLayer = (
        nn.remat(
            LoomDecoderLayer,
            prevent_cse=True,
            policy=policy,
            static_argnums=(3,),
            rngs={"params": True, "aqt": True, "dropout": True},
        )
        if cfg.remat_policy != "none"
        else LoomDecoderLayer
    )

    if lc.loom_dme_enabled:
      if cfg.num_decoder_layers % lc.loom_dme_groups:
        raise ValueError("DME groups must divide the number of decoder layers")
      segment_size = cfg.num_decoder_layers // lc.loom_dme_groups
      if lc.loom_dme_fuse_tables:
        self.dme_embedding = PackedDMEEmbedding(config=cfg, loom_cfg=lc, name="DMEEmbedding")
      self.dme_banks = tuple(
          DeepMatrixEmbedding(
              config=cfg, loom_cfg=lc, segment_idx=g,
              contextual=(g > 0) and lc.loom_dme_write_gate,
              name=f"DMEEmbed_{g}",
          )
          for g in range(lc.loom_dme_groups)
      )
      counts = tuple(segment_size - int(g == lc.loom_dme_groups - 1) for g in range(lc.loom_dme_groups))
      extra_bcast = int(lc.loom_dme_broadcast_rom)
      if cfg.scan_layers:
        self.dme_segments = tuple(
            scan_loom_layers(self, cfg, RematLayer, count, f"layers_dme_{g}", self.mesh, self.quant, lc,
                             extra_bcast=extra_bcast)
            if count else None for g, count in enumerate(counts)
        )
      else:
        self.dme_unscanned = tuple(tuple(
            RematLayer(config=cfg, mesh=self.mesh, name=f"dme_{g}_layer_{i}", quant=self.quant,
                       loom_cfg=lc, write_M=True, is_last_layer=False)
            for i in range(count)) for g, count in enumerate(counts))
      self.last_layer = RematLayer(
          config=cfg, mesh=self.mesh, name="last_layer", quant=self.quant,
          loom_cfg=lc, write_M=False, is_last_layer=True,
      )
    elif cfg.scan_layers and cfg.num_decoder_layers > 1:
      self.layers = scan_loom_layers(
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
      # Flatten `(d_k, d) -> d_k * d` across block boundaries so TPU `(8, 128)` tiling does not pad `d < 128` to 128.
      M = nn.with_logical_constraint(
          M.reshape(x.shape[:2] + (M.shape[2] * M.shape[3],)),
          ("activation_batch", "activation_norm_length", None),
      )
    carry = (x, M)

    del model_mode
    bcast = (decoder_segment_ids, decoder_positions, deterministic)
    if self.loom_cfg.loom_dme_enabled:
      lc = self.loom_cfg
      # One lookup outside every layer/remat/segment loop. Context gating still
      # happens only at each segment entry using its then-current residual.
      E_all = self.dme_embedding(decoder_input_tokens) if lc.loom_dme_fuse_tables else None
      bcast_rom = lc.loom_dme_broadcast_rom
      tier1 = not lc.loom_dme_legacy_tier0 and not self.is_initializing()
      canon_triplets = None
      if tier1 and lc.loom_dme_ngram_slots > 0 and not lc.loom_dme_fuse_tables:
        ct = self.dme_banks[0]._canon_table
        c0 = ct[decoder_input_tokens] if ct is not None else decoder_input_tokens.astype(jnp.uint32)
        canon_triplets = (
            c0,
            _dme_shifted_canon_ids(c0, 1, decoder_segment_ids, decoder_positions),
            _dme_shifted_canon_ids(c0, 2, decoder_segment_ids, decoder_positions),
        )
      for g, bank in enumerate(self.dme_banks):
        # Context and lookup are computed once at segment entry so collectives overlap across depth.
        E = bank(
            decoder_input_tokens, carry[0], None if E_all is None else E_all[:, :, g],
            segment_ids=decoder_segment_ids, positions=decoder_positions,
            canon_triplets=canon_triplets,
        )
        if bcast_rom:
          seg_args = (*bcast, E)
          if cfg.scan_layers:
            segment = self.dme_segments[g]
            if segment is not None:
              carry, _ = segment(carry, *seg_args)
          else:
            for layer in self.dme_unscanned[g]:
              carry, _ = layer(carry, *seg_args)
          if g == len(self.dme_banks) - 1:
            carry, _ = self.last_layer(carry, *seg_args)
        else:
          segment_carry = (carry[0], carry[1], E)
          if cfg.scan_layers:
            segment = self.dme_segments[g]
            if segment is not None:
              segment_carry, _ = segment(segment_carry, *bcast)
          else:
            for layer in self.dme_unscanned[g]:
              segment_carry, _ = layer(segment_carry, *bcast)
          if g == len(self.dme_banks) - 1:
            segment_carry, _ = self.last_layer(segment_carry, *bcast)
          carry = segment_carry[:2]
    elif cfg.scan_layers and cfg.num_decoder_layers > 1:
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
