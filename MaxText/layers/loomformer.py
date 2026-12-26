"""LoomFormer (Llama RMSNorm / SwiGLU backbone) merged back from Caiyun-AI/LoomFormer into MaxText.

Preserves the clean `setup()` + `__call__()` module hierarchy from the open-source repository
(`MShift`, `MRead`, `MWrite`, `LoomEmbedWrite`, `LoomMHA`, `LoomDecoderLayer`, `LoomDecoder`),
while plugging natively into MaxText's `Transformer`, `OutputHead`, `pyconfig`, and `exp.py` classes.
Repeated middle stacks may use gated boundaries or a `LoomParcaeLoop` over both streams.

Subscript notation used in `einsum` / shape comments:
  b = batch size, t = seq len, D = emb_dim (n * d), m = port bottleneck width d_r
  n = num_heads, d = head_dim, k = matrix slots d_k, r = RoPE dim (floor(d / 4))
  h = full Q/K head width (d + r). Per-token matrix memory M has shape [b, t, k, d] (btkd).
"""

from __future__ import annotations

from functools import partial
import dataclasses
import functools
import math
import os
from typing import Any, Optional

from flax import linen as nn, struct
import jax
from jax import lax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

import common_types
from layers import dc
from layers import dc_pallas
from layers import embeddings
from layers import engram
from layers import linears
from layers import loom_pallas
from layers import mudd
from layers import normalizations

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
  loom_x_dynamic_rw: bool = False
  loom_x_local_o: bool = False
  loom_x_control_heads: int = 0
  loom_ffn_serial_value: bool = False
  loom_ffn_serial_keys: bool = False
  loom_attn_drop_x_local: bool = False
  loom_attn_write_source: str = "control"
  loom_ffn_x_router: str = "linear_c"
  loom_ffn_post_read: bool = False
  loom_ffn_drop_local: bool = False
  loom_compressed_ports: bool = False
  loom_compressed_attn_only: bool = False
  loom_x_attn_norm: str = "auto"
  loom_x_global_rank: int = 0
  loom_x_fixed_identity: bool = False
  loom_x_attn_static_delta: bool = False
  loom_x_learned_scale: bool = False
  loom_x_scale_init: float = 0.001
  loom_serial_linear: bool = False
  loom_serial_ffn_m: bool = False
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
  loom_ffn_write_v_norm: bool = False
  loom_vector_mudd: bool = False
  loom_vector_mudd_per_pass: bool = False
  loom_qk_scale_dim: str = "head_dim"  # 'head_dim' | 'qk_dim'
  loom_clone_vo_init: bool = True
  loom_init_std: float = 0.006
  loom_loop_repeats: int = 1
  loom_loop_prelude: int = 0
  loom_loop_middle: int = 0
  loom_loop_untie_read: bool = False
  loom_loop_untie_write: bool = False
  loom_loop_rotate_ffn_x: bool = False
  loom_loop_ffn_x_rotate_third: bool = True
  loom_loop_ffn_x_block_shifts: tuple[int, ...] = ()
  loom_loop_boundary_gate: bool = False
  loom_loop_anchor_init: float = 0.15
  loom_loop_parcae: bool = False
  loom_loop_m_attnres: bool = False
  loom_loop_parcae_decay_init: float = math.sqrt(0.2)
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

  @property
  def pre_norm_attn_read(self) -> bool:
    return bool(self.loom_x_control_heads) if self.loom_x_attn_norm == "auto" else self.loom_x_attn_norm == "pre"

  def qk_nope_dim(self, head_dim: int) -> int:
    return head_dim - self.loom_rope_dim if self.rope_overwrite else head_dim

  def validate(self, num_heads: int, head_dim: int, emb_dim: int,
               num_decoder_layers: Optional[int] = None, scan_layers: bool = True) -> None:
    if self.loom_backbone not in ("llama", "pythia"):
      raise ValueError(f"loom_backbone must be 'llama' or 'pythia', got {self.loom_backbone!r}")
    if self.loom_vector_mudd and self.loom_backbone != "llama":
      raise ValueError("Loom vector MUDD requires the Llama backbone")
    if type(self.loom_vector_mudd_per_pass) is not bool:
      raise ValueError("loom_vector_mudd_per_pass must be bool")
    if self.loom_vector_mudd_per_pass and not self.loom_vector_mudd:
      raise ValueError("Per-pass Loom routers require vector MUDD")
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
    if type(self.loom_x_global_rank) is not int or self.loom_x_global_rank < 0:
      raise ValueError("loom_x_global_rank must be a nonnegative integer")
    if type(self.loom_x_control_heads) is not int or not 0 <= self.loom_x_control_heads <= num_heads:
      raise ValueError("loom_x_control_heads must be between zero and the number of X slots")
    if self.loom_x_attn_norm not in ("auto", "pre", "post"):
      raise ValueError("loom_x_attn_norm must be auto, pre or post")
    if self.loom_x_attn_norm != "auto" and not self.loom_x_learned_scale:
      raise ValueError("Explicit attention read normalization requires E7 ports")
    if self.loom_x_control_heads and (not self.loom_x_learned_scale or self.loom_attention != "splash"
                                      or self.loom_dme_enabled or self.loom_loop_repeats != 1):
      raise ValueError("Direct X controls require E7 ports, single-pass Splash and no DME")
    if self.loom_x_attn_static_delta and (not self.loom_x_learned_scale or self.loom_x_control_heads):
      raise ValueError("Static X identity offsets require square E7 main ports")
    if self.loom_x_learned_scale and not self.loom_x_fixed_identity:
      raise ValueError("Learned X address scales require fixed X identities")
    if (self.loom_ffn_serial_value or self.loom_ffn_post_read) and not self.loom_compressed_ports:
      raise ValueError("Serial value and post-read overrides require compressed FFN ports")
    if self.loom_ffn_serial_keys and not self.loom_compressed_ports:
      raise ValueError("The serial key override requires compressed ports")
    if self.loom_attn_write_source not in ("control", "input", "updated"):
      raise ValueError("Unknown attention memory write source")
    if (self.loom_attn_drop_x_local or self.loom_attn_write_source != "control") and not self.loom_compressed_ports:
      raise ValueError("Attention write ablations require E9 compressed ports")
    if self.loom_ffn_x_router not in ("linear_c", "rank_cc", "rank_ch", "rank_hh"):
      raise ValueError("Unknown FFN X router")
    if self.loom_ffn_x_router != "linear_c" and not self.loom_ffn_serial_keys:
      raise ValueError("Rank FFN X routers require independent serial M keys")
    if self.loom_ffn_drop_local and not (self.loom_compressed_attn_only and self.loom_x_learned_scale):
      raise ValueError("The rank-only FFN ablation requires E9b ports")
    if self.loom_compressed_attn_only and (
        self.loom_compressed_ports or not self.loom_x_global_rank or not self.loom_x_control_heads
        or not self.pre_norm_attn_read or not self.loom_serial_linear or not self.loom_ffn_write_v_norm):
      raise ValueError("Attention-only compression requires pre-norm direct controls and E7 serial VNorm FFN ports")
    if self.loom_compressed_ports and (not self.loom_x_control_heads or not self.pre_norm_attn_read
                                       or not self.loom_serial_linear or not self.loom_ffn_write_v_norm
                                       or self.loom_x_global_rank):
      raise ValueError("Compressed ports require pre-norm direct controls, linear VNorm writes and no rank router")
    if self.loom_x_fixed_identity and not (self.loom_x_global_rank or self.loom_compressed_ports):
      raise ValueError("Fixed X identities require global X ports")
    if (self.loom_x_global_rank or self.loom_compressed_ports) and (
        self.loom_x_dynamic_rw or self.loom_vector_mudd or self.loom_backbone != "llama"):
      raise ValueError("Global X ports require the Llama backbone without E3/E4 or vector MUDD routing")
    if self.loom_x_local_o and not self.loom_x_dynamic_rw:
      raise ValueError("X localO requires dynamic X routing")
    if self.loom_x_dynamic_rw and (self.loom_vector_mudd or self.loom_backbone != "llama"):
      raise ValueError("Dynamic X routing expects a single Llama Loom vector residual")
    if self.loom_serial_linear and not self.loom_serial_ffn_m:
      raise ValueError("Linear memory content requires the post-FFN residual")
    if self.loom_serial_ffn_m and self.loom_backbone != "llama":
      raise ValueError("Serial FFN_m requires the Llama LoomFormer backbone")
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
      if self.loom_loop_repeats > 1 or self.loom_vector_mudd:
        raise ValueError("DME segment execution requires a non-loop Loom stack without vector MUDD")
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
    if self.loom_attention not in ("splash", "dc_flash", "dc_ref"):
      raise ValueError(f"loom_attention must be 'splash', 'dc_flash', or 'dc_ref', got {self.loom_attention!r}")
    if self.loom_attention != "splash":
      if self.loom_dc_num_groups <= 0 or num_heads % self.loom_dc_num_groups != 0:
        raise ValueError(
            f"num_query_heads ({num_heads}) must be divisible by loom_dc_num_groups ({self.loom_dc_num_groups})"
        )
      if self.loom_dc_rank <= 0:
        raise ValueError(f"loom_dc_rank must be positive, got {self.loom_dc_rank}")
    for name in ("loom_loop_repeats", "loom_loop_prelude", "loom_loop_middle"):
      val = getattr(self, name)
      minimum = 1 if name == "loom_loop_repeats" else 0
      if type(val) is not int or val < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {val!r}")
    for name in ("loom_loop_untie_read", "loom_loop_untie_write", "loom_loop_boundary_gate",
                 "loom_loop_rotate_ffn_x", "loom_loop_ffn_x_rotate_third"):
      if not isinstance(getattr(self, name), bool):
        raise ValueError(f"{name} must be bool")
    if self.loom_loop_rotate_ffn_x and self.loom_loop_repeats != 3:
      raise ValueError("Loom vector FFN rotation requires exactly three loop passes")
    shifts = self.loom_loop_ffn_x_block_shifts
    if shifts and (self.loom_loop_rotate_ffn_x or self.loom_loop_repeats < 2
                   or len(shifts) != self.loom_loop_repeats or any(type(k) is not int for k in shifts)):
      raise ValueError("Loom FFN block shifts require one integer per loop pass and fixed FFN kernel roles")
    if not 0.0 < self.loom_loop_anchor_init < 1.0:
      raise ValueError("loom_loop_anchor_init must be in (0, 1)")
    if not isinstance(self.loom_loop_parcae, bool):
      raise ValueError("loom_loop_parcae must be bool")
    decay = self.loom_loop_parcae_decay_init
    if not isinstance(decay, (int, float)) or not math.isfinite(decay) or not 0.0 < decay < 1.0:
      raise ValueError("loom_loop_parcae_decay_init must be finite and in (0, 1)")
    if self.loom_loop_parcae:
      if self.loom_loop_repeats <= 1:
        raise ValueError("Loom Parcae requires multiple loop passes")
      if self.loom_loop_boundary_gate or self.loom_vector_mudd:
        raise ValueError("Loom Parcae is incompatible with loop boundary gates and vector MUDD")
    if type(self.loom_loop_m_attnres) is not bool:
      raise ValueError("loom_loop_m_attnres must be bool")
    if self.loom_loop_m_attnres:
      if self.loom_loop_repeats <= 1:
        raise ValueError("Loom matrix AttnRes requires multiple loop passes")
      if self.loom_loop_boundary_gate or self.loom_loop_parcae:
        raise ValueError("Loom matrix AttnRes is incompatible with other loop boundaries")
    if self.loom_loop_repeats > 1:
      if self.loom_backbone != "llama" or not scan_layers:
        raise ValueError("Repeated Loom layers require the Llama backbone and scan_layers=True")
      if not self.loom_loop_middle or (
          num_decoder_layers is not None
          and self.loom_loop_prelude + self.loom_loop_middle >= num_decoder_layers
      ):
        raise ValueError("The Loom loop requires a nonempty middle and room for the last layer")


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


def pass_param(module, name, initializer, axes, shape, num_passes):
  """Allocate an unsharded pass axis before Linen inserts the layer scan axis."""
  if num_passes > 1:
    axes = (None, *axes)
    shape = (num_passes, *shape)
  return module.param(name, nn.with_logical_partitioning(initializer, axes),
                      shape, module.config.weight_dtype)


def select_pass(value, num_passes, pass_idx):
  return value[pass_idx] if num_passes > 1 else value


class LoomPassRankUp(nn.Module):
  """Independent rank-up kernels and biases, selected before the dot product."""

  config: Any
  features: tuple[int, int]
  axes: tuple[Optional[str], ...]
  kernel_init: Any
  num_passes: int

  @nn.compact
  def __call__(self, x, pass_idx):
    kernel = pass_param(self, "kernel", self.kernel_init, self.axes,
                        (x.shape[-1], *self.features), self.num_passes)
    bias = pass_param(self, "bias", nn.initializers.zeros, self.axes[1:], self.features, self.num_passes)
    dtype = self.config.dtype
    return jnp.einsum(
        "...r,rhk->...hk", x.astype(dtype), kernel[pass_idx].astype(dtype),
        precision=lax.Precision(self.config.matmul_precision),
    ) + bias[pass_idx].astype(dtype)


def rank_up_projection(cfg, lc, up_lead_axis, initializer, num_passes, name):
  features = (cfg.num_query_heads, lc.loom_d_k)
  axes = (up_lead_axis, "q_heads", "kv")
  if num_passes > 1:
    return LoomPassRankUp(cfg, features, axes, initializer, num_passes, name=name)
  return dense_proj(features, initializer, axes, cfg, use_bias=True, name=name)


class LoomPassRMSNorm(nn.Module):
  config: Any
  num_passes: int

  @nn.compact
  def __call__(self, x, pass_idx):
    scale = pass_param(self, "scale", nn.initializers.ones, ("norm",), (x.shape[-1],), self.num_passes)
    return (rms_norm_unit(x.astype(jnp.float32), self.config.normalization_layer_epsilon)
            * scale[pass_idx]).astype(self.config.dtype)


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
                     num_passes: int = 1, extra_bcast: int = 0):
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
      in_axes=(nn.broadcast,) * (3 + int(num_passes > 1) + extra_bcast),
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
      **({"num_passes": num_passes} if num_passes > 1 else {}),
  )


# ==============================================================================
# 2. Matrix-Memory Primitives (`MShift`, `MRead`, `MWrite`, `LoomEmbedWrite`)
# ==============================================================================


class MShift(nn.Module):
  """Token-shift mixing `z * M[t-1] + (1 - z) * M[t]` per slot `k` (Paper Eq. 7)."""

  config: Any
  loom_cfg: LoomConfig
  num_passes: int = 1

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    d_k = lc.loom_d_k
    shift_axes = (None, "embed") if lc.loom_x_control_heads else ("embed", "kv")
    self.W_sg = dense_proj(d_k, nn.initializers.zeros, shift_axes, cfg, name="W_sg")
    self.b_sg = pass_param(self, "b_sg", nn.initializers.constant(logit(lc.loom_m_shift_init)),
                           ("kv",), (d_k,), self.num_passes)

  def logits(self, x: Array, pass_idx: int = 0) -> Array:
    bias = select_pass(self.b_sg, self.num_passes, pass_idx)
    return self.W_sg(x).astype(jnp.float32) + bias.astype(jnp.float32)  # btD,Dk->btk

  def __call__(self, M: Array, x: Array, segment_ids=None, positions=None, pass_idx: int = 0) -> Array:
    M_prev = jnp.concatenate((M[:, :1], M[:, :-1]), axis=1)
    z = jax.nn.sigmoid(self.logits(x, pass_idx)).astype(M.dtype)[..., None]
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
  num_passes: int = 1

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n, d_k = cfg.num_query_heads, lc.loom_d_k
    loom_init = nn.initializers.normal(lc.loom_init_std)
    zeros_init = nn.initializers.zeros
    up_init = self.up_init_override if self.up_init_override is not None else loom_init

    read_open = float(lc.loom_read_gate_init)
    stat_bias = math.log(lc.loom_static_read_gate_init / (1.1 - lc.loom_static_read_gate_init))
    qbar_init = nn.initializers.normal(d_k ** -0.5) if self.is_value_arm else zeros_init

    self.W_r2 = rank_up_projection(cfg, lc, self.up_lead_axis, up_init, self.num_passes, "W_r2")
    gate_axes = (None, "embed") if lc.loom_x_control_heads else ("embed", "q_heads")
    self.W_rg = dense_proj(n, zeros_init, gate_axes, cfg, name="W_rg")
    self.b_rg = pass_param(self, "b_rg", nn.initializers.constant(logit(read_open)),
                           ("q_heads",), (n,), self.num_passes)
    self.q_bar = pass_param(self, "q_bar", qbar_init, ("q_heads", "kv"), (n, d_k), self.num_passes)
    self.W_rg_bar = dense_proj(n, zeros_init, gate_axes, cfg, name="W_rg_bar")
    self.b_rg_bar = pass_param(self, "b_rg_bar", nn.initializers.constant(stat_bias),
                               ("q_heads",), (n,), self.num_passes)

  def raw_ports(self, x: Array, xr: Array, pass_idx: int = 0) -> tuple[Array, Array, Array]:
    """Raw `(qm_raw, dyn_gate_logits, stat_gate)` for fused TPU Pallas `read`."""
    cfg, lc = self.config, self.loom_cfg
    stat_init = float(lc.loom_static_read_gate_init)
    qm_raw = self.W_r2(xr, pass_idx) if self.num_passes > 1 else self.W_r2(xr)
    dyn_logits = self.W_rg(x) + jnp.asarray(select_pass(self.b_rg, self.num_passes, pass_idx), cfg.dtype)
    stat_logits = self.W_rg_bar(x) + jnp.asarray(select_pass(self.b_rg_bar, self.num_passes, pass_idx), cfg.dtype)
    stat_gate = (1.1 / stat_init) * jax.nn.sigmoid(stat_logits)
    return qm_raw, dyn_logits, stat_gate

  def __call__(self, M: Array, x: Array, xr: Array, scale: Array, pass_idx: int = 0) -> Array:
    cfg, lc = self.config, self.loom_cfg
    read_eps = float(lc.loom_read_key_eps)
    key_scale = float(lc.loom_read_key_scale)

    qm_raw, dyn_logits, g_bar = self.raw_ports(x, xr, pass_idx)
    g = jax.nn.sigmoid(dyn_logits)[..., None]                                 # btn->btn1
    qm_dyn = key_scale * g * rms_norm_unit(qm_raw, read_eps)                  # btn1,btnk->btnk
    q_bar = select_pass(self.q_bar, self.num_passes, pass_idx)
    qm_stat = jnp.asarray(q_bar, M.dtype) * g_bar[..., None]                   # nk,btn1->btnk
    u = jnp.einsum("btnk,btkd->btnd", qm_dyn, M) + jnp.einsum("btnk,btkd->btnd", qm_stat, M)
    return (u.astype(jnp.float32) * scale.astype(jnp.float32)).astype(cfg.dtype)


class MWrite(nn.Module):
  """Vertical outer-product write into per-token matrix memory `M` (Paper Eq. 6)."""

  config: Any
  loom_cfg: LoomConfig
  up_lead_axis: Optional[str] = "embed"
  num_passes: int = 1
  gate_axes: tuple[Optional[str], Optional[str]] = ("embed", "q_heads")

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n = cfg.num_query_heads
    loom_init = nn.initializers.normal(lc.loom_init_std)

    self.W_w2 = rank_up_projection(cfg, lc, self.up_lead_axis, loom_init, self.num_passes, "W_w2")
    self.W_wg = dense_proj(n, loom_init, self.gate_axes, cfg, name="W_wg")
    self.b_wg = pass_param(self, "b_wg", nn.initializers.constant(logit(lc.loom_write_gate_init)),
                           ("q_heads",), (n,), self.num_passes)

  def project(self, xw: Array, pass_idx: int) -> Array:
    return self.W_w2(xw, pass_idx) if self.num_passes > 1 else self.W_w2(xw)

  def gate_bias(self, pass_idx: int) -> Array:
    return jnp.asarray(select_pass(self.b_wg, self.num_passes, pass_idx), self.config.dtype)

  def factors(self, o: Array, x: Array, xw: Array, pass_idx: int = 0) -> tuple[Array, Array, Array]:
    """Raw `(o, wg_logits, km_raw)` write factors (used directly by fused TPU Pallas `write`)."""
    km_raw = self.project(xw, pass_idx)
    wg_logits = self.W_wg(x) + self.gate_bias(pass_idx)
    return o, wg_logits, km_raw

  def __call__(self, o: Array, x: Array, xw: Array, pass_idx: int = 0) -> Array:
    cfg, lc = self.config, self.loom_cfg
    write_eps = float(lc.loom_write_eps if lc.loom_write_eps is not None else cfg.normalization_layer_epsilon)
    o, wg_logits, km_raw = self.factors(o, x, xw, pass_idx)
    km = rms_norm_unit(km_raw, write_eps) * jax.nn.sigmoid(wg_logits)[..., None]  # btnk,btn1->btnk
    dM = jnp.einsum("btnk,btnd->btkd", km, o)                                 # btnk,btnd->btkd
    return dM.astype(cfg.dtype)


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
    self.m_write = MWrite(config=cfg, loom_cfg=lc, up_lead_axis="embed", name="m_write")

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


class LoomMHA(nn.Module):
  """Loom Multi-Head Attention sub-layer on Llama backbone (Paper Section 3.2 Eqs. 5-8)."""

  config: Any
  loom_cfg: LoomConfig
  mesh: Any
  write_M: bool = True
  num_passes: int = 1

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n, d = cfg.num_query_heads, cfg.head_dim
    d_r, r_dim = lc.loom_d_r, lc.loom_rope_dim
    loom_init = nn.initializers.normal(lc.loom_init_std)
    up_lead = None if replicate_rank_up(lc, n, cfg.num_decoder_layers, self.mesh, d_r) else "embed"

    # C has 4 * 75 channels on Medium. Use FSDP on the 16 output heads instead.
    gate_axes = (None, "embed") if lc.loom_x_control_heads else ("embed", "q_heads")
    k_axes = gate_axes if lc.loom_x_control_heads else ("embed", "kv_heads")
    if lc.loom_x_control_heads:
      up_lead = None
    self.read_passes = self.num_passes if lc.loom_loop_untie_read else 1
    self.m_shift = MShift(config=cfg, loom_cfg=lc, num_passes=self.read_passes, name="m_shift")
    if not lc.loom_x_control_heads:
      self.W_r1 = dense_proj(d_r, loom_init, ("embed", None), cfg, name="W_r1")

    parent = self
    def vo_clone_init(_key, shape, dtype):
      src = nn.meta.unbox(parent.variables["params"]["read_o"]["W_r2"]["kernel"])
      return jnp.reshape(src, shape).astype(dtype)

    v_up_init = vo_clone_init if lc.loom_clone_vo_init else None
    self.read_q = MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, num_passes=self.read_passes, name="read_q")
    self.read_k = MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, num_passes=self.read_passes, name="read_k")
    self.read_o = MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, num_passes=self.read_passes, name="read_o")
    self.read_v = MRead(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, is_value_arm=True,
                        up_init_override=v_up_init, num_passes=self.read_passes, name="read_v")
    self.c_qk = pass_param(self, "c_qk", nn.initializers.ones, (None,), (1,), self.read_passes)
    self.c_vo = pass_param(self, "c_vo", nn.initializers.ones, (None,), (1,), self.read_passes)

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

    self.W_q = dense_proj((n, r_dim), loom_init, (*gate_axes, "kv"), cfg, name="W_q")
    self.W_k = dense_proj((n, r_dim), loom_init, (*k_axes, "kv_head_dim"), cfg, name="W_k")
    self.rotary_q = rotary_layer(cfg, r_dim, name="rotary_q")
    self.rotary_k = rotary_layer(cfg, r_dim, name="rotary_k")
    self.W_o = dense_proj(cfg.emb_dim, loom_init, ("heads", "kv", "embed"), cfg,
                          in_features=(n, d), axis=(-2, -1), name="W_o")
    if lc.loom_mha_head_gate:
      # As in Gated Attention, use an ordinary random linear projection, no
      # identity-preserving bias. Adopt Loom's .006 initializer, not Qwen's .02.
      self.W_head_gate = dense_proj(n, loom_init, ("embed", "q_heads"), cfg, name="W_head_gate")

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
      if lc.loom_dc_share_xr:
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

    if self.write_M and lc.loom_attn_write_source == "control":
      if not lc.loom_x_control_heads:
        self.W_w1 = dense_proj(d_r, loom_init, ("embed", None), cfg, name="W_w1")
      write_passes = self.num_passes if lc.loom_loop_untie_write else 1
      self.m_write = MWrite(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, num_passes=write_passes, gate_axes=gate_axes, name="m_write")

  def compute_dc_args(self, x: Array, xr: Array):
    lc = self.loom_cfg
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
    pre_args, post_args = dc_args
    seg = None if lc.loom_splash_ignore_segments else segment_ids
    res_name = lc.loom_splash_residual_name or None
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

  def __call__(self, x: Array, positions: Array, segment_ids, M_in: Array, window: int, pass_idx: int = 0, E=None):
    cfg, lc = self.config, self.loom_cfg
    d = cfg.head_dim
    use_dc = lc.loom_attention != "splash"
    fuse_qknorm = bool(use_dc and lc.loom_dc_qk_norm and lc.loom_dc_fuse_qknorm)

    x = nn.with_logical_constraint(x, ("activation_batch", "activation_length", "activation_embed"))
    if lc.loom_pallas and is_tpu_target(cfg, self.mesh):
      valid = m_shift_valid_mask(x.shape, segment_ids, positions)
      return loom_pallas.mha_forward(
          self, x, positions, segment_ids, M_in, window,
          use_qk_norm=fuse_qknorm, logit_scale_dim=d, valid_shift_mask=valid, pass_idx=pass_idx, E=E,
      )

    # 1. Vertical reads from shifted & normalized matrix memory M (Paper Eqs. 5, 7)
    eps = float(cfg.normalization_layer_epsilon)
    M_tilde = m_norm(self.m_shift(M_in, x, segment_ids, positions, pass_idx), eps)
    xr = x if lc.loom_x_control_heads else nn.gelu(self.W_r1(x))
    c_qk = select_pass(self.c_qk, self.read_passes, pass_idx)[0]
    c_vo = select_pass(self.c_vo, self.read_passes, pass_idx)[0]
    q_tilde = self.read_q(M_tilde, x, xr, c_qk, pass_idx)
    k_tilde = self.read_k(M_tilde, x, xr, c_qk, pass_idx)
    o_m = self.read_o(M_tilde, x, xr, c_vo, pass_idx)  # Initialize read_o before read_v for vo_clone_init.
    v = self.read_v(M_tilde, x, xr, c_vo, pass_idx)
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
    o = mix_attention_outputs(self, x, context, o_m)                          # btnd
    o = nn.with_logical_constraint(o, ("activation_batch", "activation_length", "activation_heads", "activation_kv"))
    dx = self.W_o(o)                                                          # btnd,(nd)D->btD

    if not self.write_M:
      return dx, M_in, None
    if lc.loom_attn_write_source != "control":
      # Defer addressing until the decoder has formed the attention residual.
      return dx, M_in, o
    xw = x if lc.loom_x_control_heads else nn.gelu(self.W_w1(x))
    return dx, M_in, self.m_write.factors(o, x, xw, pass_idx)


class LoomVectorMudd(nn.Module):
  """Route one vector history to attention and to the shared FFN/residual stream."""

  config: Any
  mesh: Any
  quant: Any
  history_slots: int
  exact_history: bool = False
  learned_prenorm: bool = False

  @nn.compact
  def __call__(self, x, history):
    cfg = self.config
    if self.exact_history and len(history) != self.history_slots:
      raise ValueError(f"Loom vector MUDD expected {self.history_slots} history slots, got {len(history)}")
    weights = mudd.Mlp(
        cfg, self.mesh, self.quant, self.history_slots, C=2, force_router=True,
        hidden_expand_override=1, learned_prenorm=self.learned_prenorm, name="router",
    )(x)
    if not self.exact_history:
      weights = weights[..., :len(history)]
    weights = jnp.moveaxis(weights, -2, 0)[..., None]
    mixed = mudd.wsum(weights, history)
    return tuple(
        x + normalizations.get_rmsnorm(
            name, cfg, scale_init=nn.initializers.constant(0.001), direct_scale=True,
        )(mixed[route])
        for route, name in enumerate(("attn_postnorm", "ffn_residual_postnorm"))
    )


class LoomFFNKernel(nn.Module):
  """Store one original FFN kernel in its existing parameter scope and orientation."""

  shape: tuple[int, int]
  axes: tuple[str, str]
  init_std: float
  weight_dtype: Any

  @nn.compact
  def __call__(self):
    return self.param(
        "kernel", nn.with_logical_partitioning(nn.initializers.normal(self.init_std), self.axes),
        self.shape, self.weight_dtype,
    )


@struct.dataclass
class LoomStaticPass:
  """Carry a compile-time pass index through the scanned layer."""

  index: int = struct.field(pytree_node=False)


def loom_ffn_local_block_roll(hidden, shift, *, mesh):
  """Roll complete 128-channel blocks within each existing FFN feature shard."""
  spec = nn.logical_to_mesh_axes(("activation_batch", "activation_length", "activation_mlp"))
  batch, length, feature = spec
  feature_axes = (feature,) if isinstance(feature, str) else feature or ()
  shards = math.prod(mesh.shape[axis] for axis in feature_axes)
  local_width, remainder = divmod(hidden.shape[-1], shards)
  if remainder:
    raise ValueError("Loom FFN feature width must be divisible by its feature shard count")
  num_blocks = local_width // 128
  offset = shift % num_blocks if num_blocks else 0
  if offset == 0:
    return hidden

  hidden = lax.with_sharding_constraint(hidden, NamedSharding(mesh, spec))
  local = hidden.reshape(*hidden.shape[:-1], shards, local_width)
  local = lax.with_sharding_constraint(local, NamedSharding(mesh, P(batch, length, feature, None)))
  full_width = num_blocks * 128
  blocks = local[..., :full_width].reshape(*local.shape[:-1], num_blocks, 128)
  blocks = lax.with_sharding_constraint(blocks, NamedSharding(mesh, P(batch, length, feature, None, None)))
  rolled = jnp.concatenate((blocks[..., -offset:, :], blocks[..., :-offset, :]), axis=-2)
  rolled = rolled.reshape(*local.shape[:-1], full_width)
  result = jnp.concatenate((rolled, local[..., full_width:]), axis=-1).reshape(hidden.shape)
  return lax.with_sharding_constraint(result, NamedSharding(mesh, spec))


class LoomRotatingFFN(nn.Module):
  """Assign the same three SwiGLU kernels to different roles in each middle pass."""

  config: Any
  intermediate_dim: int
  init_std: float
  rotate_third_pass: bool = True

  @nn.compact
  def __call__(self, inputs, pass_idx, deterministic=False):
    cfg = self.config
    d, width = inputs.shape[-1], self.intermediate_dim
    gate = LoomFFNKernel((d, width), ("embed", "mlp"), self.init_std, cfg.weight_dtype, name="wi_0")()
    value = LoomFFNKernel((d, width), ("embed", "mlp"), self.init_std, cfg.weight_dtype, name="wi_1")()
    output = LoomFFNKernel((width, d), ("mlp", "embed"), self.init_std, cfg.weight_dtype, name="wo")()
    # Selection happens after the scan has supplied one physical layer's matrices.
    if pass_idx == 1:
      value, output = output.T, value.T
    elif pass_idx == 2 and self.rotate_third_pass:
      gate, output = output.T, gate.T
    inputs = inputs.astype(cfg.dtype)

    def project(x, kernel):
      return jnp.matmul(x, kernel.astype(cfg.dtype), precision=cfg.matmul_precision)

    gate_logits = checkpoint_name(project(inputs, gate), "mlpwi_0")
    values = checkpoint_name(project(inputs, value), "mlpwi_1")
    if cfg.activations_in_float32:
      gate_logits, values = gate_logits.astype(jnp.float32), values.astype(jnp.float32)
    hidden = (jax.nn.silu(gate_logits) * values).astype(cfg.dtype)
    hidden = nn.Dropout(rate=cfg.dropout_rate, broadcast_dims=(-2,))(hidden, deterministic=deterministic)
    hidden = nn.with_logical_constraint(hidden, ("activation_batch", "activation_length", "activation_mlp"))
    return project(hidden, output)


class LoomCompressedPorts(nn.Module):
  """E9 reads a token-local control vector, then generates all remaining addresses from it."""

  config: Any
  loom_cfg: LoomConfig
  is_ffn: bool = False
  write_M: bool = True

  @nn.compact
  def __call__(self, x):
    cfg, lc = self.config, self.loom_cfg
    n, d, m = cfg.num_query_heads, cfg.head_dim, lc.loom_x_control_heads
    prefix = x.shape[:-1]

    def param(name, shape, init, axes=None):
      init = nn.with_logical_partitioning(init, axes or (None,) * len(shape))
      return self.param(name, init, shape, cfg.weight_dtype).astype(x.dtype)

    def packed(name, inputs, width, biases, axes):
      # One matmul, with zero gate columns so the biases give exact initial gate probabilities.
      def init(key, shape, dtype):
        return nn.initializers.normal(lc.loom_init_std)(key, shape, dtype).at[:, width:].set(0)
      def bias_init(key, shape, dtype):
        del key, shape
        return jnp.asarray(biases, dtype)
      size = len(biases)
      kernel = param(name, (inputs.shape[-1], width + size), init, axes)
      values, logits = jnp.split(inputs @ kernel, (width,), axis=-1)
      return values, logits + param(name + "_bias", (size,), bias_init)

    def scale(name):
      return param(name, (n,), nn.initializers.constant(lc.loom_x_scale_init))

    def orthogonal(key, shape, dtype):
      return nn.initializers.orthogonal()(key, shape, jnp.float32).astype(dtype)

    def identity(key, shape, dtype):
      return jnp.eye(m*d, dtype=dtype).reshape(shape)

    def unit(raw):
      return rms_norm_unit(raw.reshape(*prefix, -1, n), lc.loom_read_key_eps)

    h = rms_norm_unit(x, cfg.normalization_layer_epsilon)
    slots = h.reshape(*prefix, n, d)
    mode = lc.loom_ffn_x_router if self.is_ffn else "linear_c"
    if mode != "rank_hh":
      raw, logits = packed("read", h, m*n, [0.] * m, ("embed", None))
      gc = jax.nn.sigmoid(logits)[..., None]
      sc = scale("control_scale")
      qc = param("control_static", (m, n), orthogonal) + gc * (unit(raw) * sc)
      # Store [input channel, output head] together: 1200 x 75 shards over 8, unlike 300 x 300.
      mix = param("mix", (m*d*m, d), identity, ("embed", None)).reshape(m*d, m*d)
      c = (qc @ slots).reshape(*prefix, m*d) @ mix

    # Shard the output axis since 300 control channels do not divide evenly across 8 devices.
    write_bias = logit(lc.loom_write_gate_init)
    sk = scale("k_scale")
    if self.is_ffn:
      if mode == "linear_c":
        width = 2*n*n + (n*lc.loom_d_k if self.write_M else 0)
        biases = [0.] * (2*n) + ([write_bias] * n if self.write_M else [])
        raw, logits = packed("router", c, width, biases, (None, "embed"))
        q, k, km = jnp.split(raw, (n*n, 2*n*n), axis=-1)
        lq, lk, lm = jnp.split(logits, (n, 2*n), axis=-1)
        factors = (lm, km.reshape(*prefix, n, lc.loom_d_k)) if self.write_M else None
      else:
        # The first suffix selects the X address input, the second the gate input.
        address = h if mode == "rank_hh" else c
        gate = c if mode == "rank_cc" else h
        init = nn.initializers.normal(lc.loom_init_std)
        rank = 32
        down = param("down", (address.shape[-1], 2 * rank), init, (None, "embed"))
        rq, rk = jnp.split(nn.gelu(address @ down), 2, axis=-1)
        q = rq @ param("up_q", (rank, n*n), init, ("embed", None))
        k = rk @ param("up_k", (rank, n*n), init, ("embed", None))
        weights = param("gates", (gate.shape[-1], 2*n), nn.initializers.zeros, (None, "embed"))
        logits = gate @ weights + param("gate_bias", (2*n,), nn.initializers.zeros)
        lq, lk = jnp.split(logits, 2, axis=-1)
        factors = None
      gq, gk = jax.nn.sigmoid(lq)[..., None], jax.nn.sigmoid(lk)[..., None]
      sq = scale("q_scale")
      eye = jnp.eye(n, dtype=x.dtype)
      qx = eye + gq * (unit(q) * sq)
      kx = eye + gk * (unit(k) * sk)
      values = x.reshape(slots.shape) if lc.loom_ffn_post_read else slots
      result = (qx @ values).reshape(x.shape), (kx, factors)
    elif lc.loom_attn_drop_x_local:
      raw, logits = packed("router", c, n*n, [0.] * n, (None, "embed"))
      gk = jax.nn.sigmoid(logits)[..., None]
      result = c, (gk * (unit(raw) * sk), None)
      gq, sq = gc, sc
    else:
      stat = lc.loom_static_read_gate_init
      biases = [v for v in (0., logit(lc.loom_read_gate_init), logit(stat / 1.1), write_bias) for _ in range(n)]
      raw, logits = packed("router", c, 3*n*n, biases, (None, "embed"))
      k, ql, kl = jnp.split(unit(raw), 3, axis=-2)
      gk, gl, gs, gw = jnp.split(jax.nn.sigmoid(logits)[..., None], 4, axis=-2)
      local = param("local_static", (n, n), nn.initializers.normal(n ** -0.5))
      qlocal = (1.1 / stat) * gs * local + lc.loom_read_key_scale * gl * ql
      # x_fixed_identity_update adds I and applies the local write multiplier.
      keys = jnp.concatenate((gk * (k * sk), gw * kl), axis=-2)
      result = c, (keys, qlocal @ slots)
      gq, sq = gc, sc
    if self.is_mutable_collection("intermediates"):
      def gain(g, s):
        return jnp.sqrt(jnp.mean(jnp.square(g.astype(jnp.float32))) * jnp.mean(jnp.square(s.astype(jnp.float32))))
      self.sow("intermediates", "gain_rms", jnp.stack((gain(gq, sq), gain(gk, sk))))
      if self.is_ffn and mode != "rank_hh":
        self.sow("intermediates", "control_gain", gain(gc, sc))
    return result


class LoomXGlobalPorts(nn.Module):
  """Pack the main/local X ports. Only E8 attention replaces the main identity read."""

  config: Any
  loom_cfg: LoomConfig
  control_heads: int = 0
  is_ffn: bool = False

  @nn.compact
  def __call__(self, x):
    cfg, lc = self.config, self.loom_cfg
    n, d, rank = cfg.num_query_heads, cfg.head_dim, lc.loom_x_global_rank
    init = nn.initializers.normal(lc.loom_init_std)

    def param(name, shape, initializer=init):
      # Match MRead/MWrite FSDP for both the full-width and rank-input projections.
      axes = ("embed", None) if name in ("down", "read", "write", "gates") else (None,) * len(shape)
      return self.param(name, nn.with_logical_partitioning(initializer, axes), shape, cfg.weight_dtype).astype(x.dtype)

    # Pack independent projections. Within each address projection the main rows come first.
    h = rms_norm_unit(x, cfg.normalization_layer_epsilon)
    hr, hw = jnp.split(nn.gelu(h @ param("down", (n * d, 2 * rank))), 2, axis=-1)
    if self.is_ffn and lc.loom_ffn_drop_local:
      # Retain the E7 main ports, with no unused local projections or gate columns.
      shape = (*x.shape[:-1], n, n)
      q = (hr @ param("read", (rank, n*n))).reshape(shape)
      k = (hw @ param("write", (rank, n*n))).reshape(shape)
      logits = h @ param("gates", (n*d, 2*n), nn.initializers.zeros)
      gates = jax.nn.sigmoid(logits + param("bias", (2*n,), nn.initializers.zeros))
      rq, wk = jnp.split(gates[..., None], 2, axis=-2)
      qs = param("q_scale", (n,), nn.initializers.constant(lc.loom_x_scale_init))
      ks = param("k_scale", (n,), nn.initializers.constant(lc.loom_x_scale_init))
      eye = jnp.eye(n, dtype=x.dtype)
      qx = eye + rq * (rms_norm_unit(q, lc.loom_read_key_eps) * qs)
      kx = eye + wk * (rms_norm_unit(k, lc.loom_read_key_eps) * ks)
      if self.is_mutable_collection("intermediates"):
        def power(t):
          return jnp.mean(jnp.square(t.astype(jnp.float32)))
        self.sow("intermediates", "gain_rms", jnp.sqrt(jnp.stack((power(rq)*power(qs), power(wk)*power(ks)))))
      return (qx @ x.reshape(*x.shape[:-1], n, d)).reshape(x.shape), (kx, None)
    m = self.control_heads or n
    q = (hr @ param("read", (rank, (m + n) * n))).reshape(*x.shape[:-1], m + n, n)
    k = (hw @ param("write", (rank, 2 * n * n))).reshape(*x.shape[:-1], 2 * n, n)
    # E6b has no static gate on the main read. Keep the local static gate.
    n_static = n if lc.loom_x_fixed_identity else 2 * n
    n_gates = m + 3 * n + n_static
    logits = h @ param("gates", (n * d, n_gates), nn.initializers.zeros)
    stat = lc.loom_static_read_gate_init
    biases = (logit(lc.loom_read_gate_init), logit(stat / 1.1), logit(lc.loom_write_gate_init))

    def bias_init(key, shape, dtype):
      del key, shape
      if lc.loom_x_learned_scale:
        # Packed main Q, local Q, static local, main K, local K.
        return jnp.concatenate([jnp.zeros((m,), dtype), jnp.repeat(jnp.asarray(
            [biases[0], biases[1], 0., biases[2]], dtype=dtype), n)])
      return jnp.concatenate([jnp.full((width,), b, dtype) for b, width in zip(biases, (2*n, n_static, 2*n))])

    gates = jax.nn.sigmoid(logits + param("bias", (n_gates,), bias_init))
    rg, sg, wg = jnp.split(gates[..., None], (m+n, m+n + n_static), axis=-2)
    if lc.loom_x_fixed_identity:
      if self.control_heads:
        def orthogonal_rows(key, shape, dtype):
          return nn.initializers.orthogonal()(key, shape, jnp.float32).astype(dtype)
        base = param("control_static", (m, n), orthogonal_rows)
      else:
        base = jnp.eye(n, dtype=x.dtype)
      local = param("local_static", (n, n), nn.initializers.normal(n ** -0.5))
      local_addr = (1.1 / stat) * sg * local
      addr = jnp.concatenate((jnp.broadcast_to(base, (*x.shape[:-1], m, n)), local_addr), axis=-2)
    else:
      eye = param("main_static", (n, n), lambda key, shape, dtype: jnp.eye(n, dtype=dtype))
      local = param("local_static", (n, n), nn.initializers.normal(n ** -0.5))
      addr = (1.1 / stat) * sg * jnp.concatenate((eye, local), axis=0)
    q = rms_norm_unit(q, lc.loom_read_key_eps)
    k = rms_norm_unit(k, lc.loom_read_key_eps)
    if lc.loom_x_learned_scale:
      # Scale address columns independently. Gates select rows per token.
      qs = param("q_scale", (n,), nn.initializers.constant(lc.loom_x_scale_init))
      ks = param("k_scale", (n,), nn.initializers.constant(lc.loom_x_scale_init))
      rq, rl = jnp.split(rg, (m,), axis=-2)
      wk, wl = jnp.split(wg, 2, axis=-2)
      qm, ql = jnp.split(q, (m,), axis=-2)
      km, kl = jnp.split(k, 2, axis=-2)
      q_main, k_main = rq * (qm * qs), wk * (km * ks)
      if lc.loom_x_attn_static_delta and not self.is_ffn:
        # Add outside the gates. The read identity is in addr and the write identity in x_fixed_identity_update.
        q_main = q_main + param("q_static_delta", (n, n), nn.initializers.zeros)
        k_main = k_main + param("k_static_delta", (n, n), nn.initializers.zeros)
      addr = addr + jnp.concatenate((q_main, lc.loom_read_key_scale * rl * ql), axis=-2)
      keys = jnp.concatenate((k_main, wl * kl), axis=-2)
      if self.is_mutable_collection("intermediates"):
        # RMS of the outer product without materializing [B,T,n,n].
        def power(t):
          return jnp.mean(jnp.square(t.astype(jnp.float32)))
        self.sow("intermediates", "gain_rms", jnp.sqrt(jnp.stack((power(rq)*power(qs), power(wk)*power(ks)))))
    else:
      addr = addr + lc.loom_read_key_scale * rg * q
      keys = wg * k
      if lc.loom_x_fixed_identity:
        main, local_keys = jnp.split(keys, 2, axis=-2)
        keys = jnp.concatenate((.25 * main, local_keys), axis=-2)
    values = h if not self.is_ffn and lc.pre_norm_attn_read else x
    main_v, local_v = jnp.split(addr @ values.reshape(*x.shape[:-1], n, d), (m,), axis=-2)
    return main_v.reshape(*x.shape[:-1], m * d), (keys, local_v)


def x_fixed_identity_update(ports, value):
  """Full fixed-identity update with prescaled main keys, with a single packed main/local write."""
  keys, local_v = ports
  if local_v is None:
    return x_write_correction(jnp.eye(keys.shape[-1], dtype=keys.dtype) + keys, value)
  main, local = jnp.split(keys, 2, axis=-2)
  main = jnp.eye(main.shape[-1], dtype=main.dtype) + main
  addresses = jnp.concatenate((main, 0.05 * local), axis=-2)
  values = jnp.concatenate((value.reshape(local_v.shape), rms_norm_unit(local_v, 1e-6)), axis=-2)
  return (jnp.swapaxes(addresses, -1, -2) @ values).reshape(value.shape)


def x_global_correction(ports, value):
  """Normalize only the two routed writes. The direct residual update keeps its scale."""
  keys, local_v = ports
  values = jnp.concatenate((value.reshape(local_v.shape), local_v), axis=-2)
  delta = jnp.swapaxes(keys, -1, -2) @ rms_norm_unit(values, 1e-6)
  return 0.05 * delta.reshape(value.shape)


class LoomXAddress(nn.Module):
  """Generate independent query and write corrections from the same pre-sublayer X."""

  config: Any

  @nn.compact
  def __call__(self, x):
    cfg = self.config
    n, d = cfg.num_query_heads, cfg.head_dim
    # Pack Wq and Wk along the output axis. Share across slots only.
    w = self.param("kernel", nn.with_logical_partitioning(nn.initializers.zeros, (None, None)),
                   (d, 2 * n), cfg.weight_dtype)
    slots = x.reshape(*x.shape[:-1], n, d)
    # One parameter-free RMS over all n*d entries per token, before reshaping.
    unit = rms_norm_unit(x, cfg.normalization_layer_epsilon).reshape(slots.shape)
    dq, dk = jnp.split(unit @ w.astype(unit.dtype), 2, axis=-1)
    return x + (dq @ slots).reshape(x.shape), dk


class LoomXLocalO(nn.Module):
  """Read from pre-sublayer X, normalize each retrieved value, then scatter back to X."""

  config: Any
  loom_cfg: LoomConfig

  @nn.compact
  def __call__(self, x):
    cfg, lc = self.config, self.loom_cfg
    n, d = cfg.num_query_heads, cfg.head_dim
    slots = x.reshape(*x.shape[:-1], n, d)
    unit = rms_norm_unit(x, cfg.normalization_layer_epsilon).reshape(slots.shape)
    read = self.param("read", nn.with_logical_partitioning(nn.initializers.normal(lc.loom_init_std), (None, None)),
                      (d, n), cfg.weight_dtype)
    # Pack one gate per retrieved value with the write address. At init only the write address learns.
    write = self.param("write_gate", nn.with_logical_partitioning(nn.initializers.zeros, (None, None)),
                       (d, n + 1), cfg.weight_dtype)
    raw = unit @ jnp.concatenate((read, write), axis=-1).astype(unit.dtype)
    r, k, gate = jnp.split(raw, (n, 2 * n), axis=-1)
    r = rms_norm_unit(r, lc.loom_read_key_eps)
    strength = lc.loom_read_key_scale * jax.nn.sigmoid(gate + logit(lc.loom_read_gate_init))
    k = strength * rms_norm_unit(k, lc.loom_read_key_eps)
    value = rms_norm_unit(r @ slots, cfg.normalization_layer_epsilon)
    return (jnp.swapaxes(k, -2, -1) @ value).reshape(x.shape)


def x_write_correction(dk, value):
  """Delta K transposed acts on the projected update, never on the residual."""
  v = value.reshape(*value.shape[:-1], dk.shape[-1], -1)
  return (jnp.swapaxes(dk, -2, -1) @ v).reshape(value.shape)


class LoomDecoderLayer(nn.Module):
  """Single LoomFormer block `(x, M) <- (x, M) + LoomMHA + FFN` (Paper Eqs. 9, 11)."""

  config: Any
  mesh: Any
  quant: Any = None
  loom_cfg: LoomConfig = LoomConfig()
  write_M: bool = True
  is_last_layer: bool = False
  num_passes: int = 1
  history_slots: int | tuple[int, ...] = 0

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    loom_init = nn.initializers.normal(lc.loom_init_std)
    write_here = self.write_M and not self.is_last_layer

    if lc.loom_compressed_ports or lc.loom_compressed_attn_only:
      self.x_global_attn = LoomCompressedPorts(cfg, lc, name="x_global_attn")
    elif lc.loom_x_global_rank:
      self.x_global_attn = LoomXGlobalPorts(cfg, lc, control_heads=lc.loom_x_control_heads, name="x_global_attn")

    if lc.loom_compressed_ports:
      self.x_global_ffn = LoomCompressedPorts(cfg, lc, is_ffn=True, write_M=write_here and not lc.loom_ffn_serial_keys,
                                              name="x_global_ffn")
    elif lc.loom_x_global_rank:
      self.x_global_ffn = LoomXGlobalPorts(cfg, lc, is_ffn=True, name="x_global_ffn")
    elif lc.loom_x_dynamic_rw:
      self.x_address_attn = LoomXAddress(cfg, name="x_address_attn")
      self.x_address_ffn = LoomXAddress(cfg, name="x_address_ffn")
    if lc.loom_x_local_o:
      self.x_local_attn = LoomXLocalO(cfg, lc, name="x_local_attn")
      self.x_local_ffn = LoomXLocalO(cfg, lc, name="x_local_ffn")
    self.untie_norms = self.num_passes > 1 and lc.loom_loop_untie_read
    self.ln_1 = (
        LoomPassRMSNorm(cfg, self.num_passes, name="ln_1") if self.untie_norms else rms_norm_layer(cfg, "ln_1")
    )
    self.loom_mha = LoomMHA(
        config=cfg, loom_cfg=lc, mesh=self.mesh, write_M=write_here, num_passes=self.num_passes, name="loom_mha",
    )
    self.ln_2 = (
        LoomPassRMSNorm(cfg, self.num_passes, name="ln_2") if self.untie_norms else rms_norm_layer(cfg, "ln_2")
    )

    ffn_x_dim = lc.loom_last_ffn_x_dim if self.is_last_layer else cfg.mlp_dim
    self.rotate_ffn_x = lc.loom_loop_rotate_ffn_x and self.num_passes > 1
    if self.rotate_ffn_x:
      if (self.quant is not None or cfg.fused_mlp or cfg.mlp_compute_multiple or cfg.mgate_dim >= 2
          or "xmlp" in cfg.deep_embed_type or lc.loom_situ_beta1 or lc.loom_situ_beta2):
        raise ValueError("Loom vector FFN rotation requires a plain unfused SwiGLU")
      self.ffn_x = LoomRotatingFFN(
          cfg, ffn_x_dim, lc.loom_init_std, rotate_third_pass=lc.loom_loop_ffn_x_rotate_third, name="ffn_x"
      )
    else:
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
      if lc.loom_attn_write_source != "control":
        self.attn_ln_m = rms_norm_layer(cfg, "attn_ln_m")
        self.attn_W_w1 = dense_proj(d_r, loom_init, ("embed", None), cfg, quant=self.quant, name="attn_W_w1")
        self.attn_m_write = MWrite(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, name="attn_m_write")
      if lc.loom_serial_ffn_m and (not lc.loom_compressed_ports or lc.loom_ffn_serial_value or lc.loom_ffn_serial_keys):
        self.ln_m = rms_norm_layer(cfg, "ln_m")
      if lc.loom_serial_linear:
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
      if not lc.loom_compressed_ports or lc.loom_ffn_serial_keys:
        self.ffn_W_w1 = dense_proj(d_r, loom_init, ("embed", None), cfg, quant=self.quant, name="ffn_W_w1")
        write_passes = self.num_passes if lc.loom_loop_untie_write else 1
        self.ffn_m_write = MWrite(
            config=cfg, loom_cfg=lc, up_lead_axis=up_lead, num_passes=write_passes, name="ffn_m_write",
        )

    self.dropout = nn.Dropout(rate=cfg.dropout_rate, broadcast_dims=(-2,))
    if isinstance(self.history_slots, tuple):
      self.vector_mudd_passes = tuple(
          LoomVectorMudd(
              cfg, self.mesh, self.quant, slots, exact_history=True, learned_prenorm=self.num_passes > 1,
              name=f"vector_mudd_pass_{pass_idx}" if self.num_passes > 1 else "vector_mudd",
          )
          for pass_idx, slots in enumerate(self.history_slots)
      )
    elif self.history_slots:
      self.vector_mudd = LoomVectorMudd(cfg, self.mesh, self.quant, self.history_slots, name="vector_mudd")

  def __call__(self, carry, decoder_segment_ids, decoder_positions,
               deterministic: bool = False, pass_idx: int | LoomStaticPass = 0,
               bcast_E: Optional[Array] = None, model_mode: str = MODEL_MODE_TRAIN):
    del model_mode
    cfg, lc = self.config, self.loom_cfg
    if isinstance(pass_idx, LoomStaticPass):
      pass_idx = pass_idx.index
    write_here = self.write_M and not self.is_last_layer
    carry_has_e = lc.loom_dme_enabled and not lc.loom_dme_broadcast_rom
    if carry_has_e:
      x, M, E = carry
    else:
      x, M = carry[:2]
      E = bcast_E if lc.loom_dme_enabled else None
    was_flat = M.ndim == 3
    if was_flat:
      M = M.reshape(x.shape[:2] + (lc.loom_d_k, cfg.head_dim))

    x = nn.with_logical_constraint(x, ("activation_batch", "activation_norm_length", "activation_embed"))
    x = checkpoint_name(x, "decoder_layer_input")

    # 1. LoomMHA sub-layer
    if isinstance(self.history_slots, tuple):
      x_attn, x_base = self.vector_mudd_passes[pass_idx](x, carry[2])
    elif self.history_slots:
      x_attn, x_base = self.vector_mudd(x, carry[2])
    else:
      x_attn, x_base = x, x
    if lc.loom_x_global_rank or lc.loom_compressed_ports:
      x_attn, attn_ports = self.x_global_attn(x_attn)
    elif lc.loom_x_dynamic_rw:
      x_attn, dk_attn = self.x_address_attn(x_attn)
    # Normalize the attention read exactly once. The residual and FFN keep raw X.
    if lc.pre_norm_attn_read:
      h1 = x_attn
    else:
      h1 = self.ln_1(x_attn, pass_idx) if self.untie_norms else self.ln_1(x_attn)
    h1 = nn.with_logical_constraint(h1, ("activation_batch", "activation_norm_length", "activation_embed"))
    dx, M, attn_write = self.loom_mha(h1, decoder_positions, decoder_segment_ids, M, cfg.max_target_length, pass_idx, E=E)
    dx = nn.with_logical_constraint(dx, ("activation_batch", "activation_norm_length", "activation_embed"))
    x_mid = x_base + (x_fixed_identity_update(attn_ports, dx) if lc.loom_x_fixed_identity else dx)

    if write_here and lc.loom_attn_write_source != "control":
      # The pre-O-projection content is unchanged. Only the key and gate depend on this state.
      source = x_mid if lc.loom_attn_write_source == "updated" else x_base
      ha = self.attn_ln_m(source)
      attn_write = self.attn_m_write.factors(attn_write, ha, nn.gelu(self.attn_W_w1(ha)), pass_idx)

    # 2. Dual-branch FFN (`ffn_x` -> vector stream `x`; `ffn_m` -> matrix stream `M`, Paper Eq. 9)
    if lc.loom_x_global_rank or lc.loom_compressed_ports:
      if not lc.loom_x_fixed_identity:
        x_mid = x_mid + x_global_correction(attn_ports, dx)
      x_ffn, ffn_ports = self.x_global_ffn(x_mid)
    elif lc.loom_x_dynamic_rw:
      x_mid = x_mid + x_write_correction(dk_attn, dx)
      if lc.loom_x_local_o:
        x_mid = x_mid + self.x_local_attn(x_base)
      x_ffn, dk_ffn = self.x_address_ffn(x_mid)
    else:
      x_ffn = x_mid
    if lc.loom_compressed_ports and not lc.loom_ffn_post_read:
      h2 = x_ffn
    else:
      h2 = self.ln_2(x_ffn, pass_idx) if self.untie_norms else self.ln_2(x_ffn)
    h2 = nn.with_logical_constraint(h2, ("activation_batch", "activation_norm_length", "activation_embed"))
    if self.rotate_ffn_x:
      df_x = self.ffn_x(h2, pass_idx, deterministic=deterministic)
    elif self.num_passes > 1 and lc.loom_loop_ffn_x_block_shifts:
      shift = lc.loom_loop_ffn_x_block_shifts[pass_idx]
      roll = functools.partial(loom_ffn_local_block_roll, shift=shift, mesh=self.mesh) if shift else None
      df_x = self.ffn_x(h2, deterministic=deterministic, output_input_transform=roll)
    else:
      df_x = self.ffn_x(h2, deterministic=deterministic)                      # btD->btD
    df_x = nn.with_logical_constraint(df_x, ("activation_batch", "activation_norm_length", "activation_embed"))

    if lc.loom_compressed_ports or lc.loom_ffn_drop_local:
      kx, memory_keys = ffn_ports
      x_out = x_mid + x_write_correction(kx, df_x)
    else:
      x_out = x_mid + (x_fixed_identity_update(ffn_ports, df_x) if lc.loom_x_fixed_identity else df_x)
    if lc.loom_x_global_rank and not lc.loom_x_fixed_identity:
      x_out = x_out + x_global_correction(ffn_ports, df_x)
    elif lc.loom_x_dynamic_rw:
      x_out = x_out + x_write_correction(dk_ffn, df_x)
      if lc.loom_x_local_o:
        x_out = x_out + self.x_local_ffn(x_mid)
    if write_here:
      n, d = cfg.num_query_heads, cfg.head_dim
      write_eps = float(lc.loom_write_eps if lc.loom_write_eps is not None else cfg.normalization_layer_epsilon)
      use_c_keys = lc.loom_compressed_ports and not lc.loom_ffn_serial_keys
      if lc.loom_serial_ffn_m and (not use_c_keys or lc.loom_ffn_serial_value):
        hm = nn.with_logical_constraint(
            self.ln_m(x_out), ("activation_batch", "activation_norm_length", "activation_embed")
        )
      else:
        hm = h2
      # E9c keeps the raw pre-Kx SwiGLU increment for V even when K and gate use ln_m(X_out).
      value_input = df_x if lc.loom_compressed_ports and not lc.loom_ffn_serial_value else hm
      content = self.ffn_m(value_input) if lc.loom_serial_linear else self.ffn_m(value_input, deterministic=deterministic)
      o_ffn = content.reshape(hm.shape[:2] + (n, d))
      if lc.loom_compressed_ports and self.is_mutable_collection("intermediates"):
        power = jnp.mean(jnp.square(o_ffn[:, ::128].astype(jnp.float32)), axis=-1)
        self.sow("intermediates", "vm_rms", jnp.sqrt(jnp.mean(power / (power + write_eps))))
      if not use_c_keys:
        xw_f = nn.gelu(self.ffn_W_w1(hm))

      if lc.loom_pallas and is_tpu_target(cfg, self.mesh):
        ffn_divisor = None if lc.loom_ffn_write_v_norm else 1.0
        factors = (o_ffn, *memory_keys) if use_c_keys else self.ffn_m_write.factors(o_ffn, hm, xw_f, pass_idx)
        M = loom_pallas.write(
            M, [attn_write, factors],
            epsilon=write_eps, content_divisors=(None, ffn_divisor),
            forward_tile=128, reverse_tile=128, vmem_mib=lc.loom_pallas_vmem_mib,
        )
      else:
        o_attn, wg_a_logits, km_a_raw = attn_write
        km_a = rms_norm_unit(km_a_raw, write_eps) * jax.nn.sigmoid(wg_a_logits)[..., None]  # btnk,btn1->btnk
        dM_attn = jnp.einsum("btnk,btnd->btkd", km_a, rms_norm_unit(o_attn, write_eps))     # btnk,btnd->btkd
        if lc.loom_ffn_write_v_norm:
          o_ffn = rms_norm_unit(o_ffn, write_eps)
        if use_c_keys:
          logits, raw = memory_keys
          km = rms_norm_unit(raw, write_eps) * jax.nn.sigmoid(logits)[..., None]
          dM_ffn = jnp.einsum("btnk,btnd->btkd", km, o_ffn)
        else:
          dM_ffn = self.ffn_m_write(o_ffn, hm, xw_f, pass_idx)
        M = (M + dM_attn + dM_ffn).astype(cfg.dtype)

    x_out = self.dropout(x_out, deterministic=deterministic)
    x_out = nn.with_logical_constraint(x_out, ("activation_batch", "activation_norm_length", "activation_embed"))
    if was_flat:
      M = nn.with_logical_constraint(
          M.reshape(x_out.shape[:2] + (lc.loom_d_k * cfg.head_dim,)),
          ("activation_batch", "activation_norm_length", None),
      )
    if self.history_slots:
      return (x_out, M, carry[2] + (x_out,)), None
    return ((x_out, M, E) if carry_has_e else (x_out, M)), None


class LoomLoopBoundary(nn.Module):
  """Mix the completed middle pass with the prelude state before the next pass."""

  config: Any
  loom_cfg: LoomConfig

  @nn.compact
  def __call__(self, carry, anchor):
    cfg, lc = self.config, self.loom_cfg
    x, M = carry
    x_pre, M_pre = anchor
    zeros = nn.initializers.zeros
    gate_init = nn.initializers.constant(logit(lc.loom_loop_anchor_init))
    n, d, k = cfg.num_query_heads, cfg.head_dim, lc.loom_d_k
    h = rms_norm_unit(x, cfg.normalization_layer_epsilon)
    x_logits = dense_proj(n, zeros, ("embed", "q_heads"), cfg, name="gate_x")(h)
    m_logits = dense_proj(k, zeros, ("embed", "kv"), cfg, name="gate_m")(h)
    b_x = self.param("b_x_bias", nn.with_logical_partitioning(gate_init, ("q_heads",)), (n,), cfg.weight_dtype)
    b_m = self.param("b_m_bias", nn.with_logical_partitioning(gate_init, ("kv",)), (k,), cfg.weight_dtype)
    e_loop = self.param("e_loop_bias", nn.with_logical_partitioning(zeros, ("embed",)),
                        (cfg.emb_dim,), cfg.weight_dtype)
    z_x = jax.nn.sigmoid(x_logits.astype(jnp.float32) + b_x.astype(jnp.float32)).astype(x.dtype)[..., None]
    z_m = jax.nn.sigmoid(m_logits.astype(jnp.float32) + b_m.astype(jnp.float32)).astype(M.dtype)[..., None]
    x_heads = x.reshape(*x.shape[:2], n, d)
    x_mix = z_x * x_pre.reshape(x_heads.shape) + (1 - z_x) * x_heads
    M_slots = M.reshape(*x.shape[:2], k, d)
    M_mix = z_m * M_pre.reshape(M_slots.shape) + (1 - z_m) * M_slots
    return x_mix.reshape(x.shape) + e_loop.astype(x.dtype), M_mix.reshape(M.shape)


class LoomMSlotAttnRes(nn.Module):
  """Attend per matrix slot to the prelude anchor and the previous pass's writes."""

  config: Any
  loom_cfg: LoomConfig

  @nn.compact
  def __call__(self, M_pre, dM_loop):
    cfg = self.config
    slot_shape = (self.loom_cfg.loom_d_k, cfg.head_dim)
    matrix_shape = (*M_pre.shape[:2], *slot_shape)
    sources = tuple(value.reshape(matrix_shape).astype(jnp.float32) for value in (M_pre, dM_loop))
    query = self.param(
        "query", nn.with_logical_partitioning(nn.initializers.zeros, ("kv", None)),
        slot_shape, cfg.weight_dtype,
    ).astype(jnp.float32)
    key_scale = self.param(
        "key_scale", nn.with_logical_partitioning(nn.initializers.ones, ("kv", None)),
        slot_shape, cfg.weight_dtype,
    ).astype(jnp.float32)
    # Only the keys are normalized. Mix the original values at their native scale.
    scores = [jnp.einsum("btkd,kd->btk", rms_norm_unit(value, 1e-6) * key_scale, query) for value in sources]
    weights = jax.nn.softmax(jnp.stack(scores, axis=-1), axis=-1)
    mixed = weights[..., 0, None] * sources[0] + weights[..., 1, None] * sources[1]
    mixed = mixed.astype(M_pre.dtype).reshape(M_pre.shape)
    if M_pre.ndim == 3:
      mixed = nn.with_logical_constraint(mixed, ("activation_batch", "activation_norm_length", None))
    return mixed


class LoomParcaeLoop(nn.Module):
  """Normalize the prelude anchors, inject them each pass, and read out both streams."""

  config: Any
  loom_cfg: LoomConfig

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    D, k = cfg.emb_dim, lc.loom_d_k
    dt = -math.log(lc.loom_loop_parcae_decay_init)
    dt_init = nn.initializers.constant(dt + math.log(-math.expm1(-dt)))
    zeros = nn.initializers.zeros

    def eye_init(key, shape, dtype=jnp.float32):
      del key
      return jnp.eye(*shape, dtype=dtype)

    def param(name, init, shape, axes):
      return self.param(name, nn.with_logical_partitioning(init, axes), shape, cfg.weight_dtype)

    self.ln_pre_x = rms_norm_layer(cfg, "ln_pre_x")
    self.ln_pre_m_scale = param("ln_pre_m_scale", nn.initializers.ones, (k,), ("kv",))
    self.A_log_x = param("A_log_x", zeros, (D,), ("norm",))
    self.dt_bias_x = param("dt_bias_x", dt_init, (D,), ("norm",))
    self.B_x = param("B_x", eye_init, (D, D), ("embed", "mlp"))
    self.C_x = param("C_x", eye_init, (D, D), ("embed", "mlp"))
    self.A_log_m = param("A_log_m", zeros, (k,), ("kv",))
    self.dt_bias_m = param("dt_bias_m", dt_init, (k,), ("kv",))
    self.B_m = param("B_m", eye_init, (k, k), ("kv", None))
    self.C_m = param("C_m", eye_init, (k, k), ("kv", None))
    self.precision = lax.Precision(cfg.matmul_precision)

  def _matrix_view(self, M):
    return M.reshape(*M.shape[:2], self.loom_cfg.loom_d_k, self.config.head_dim)

  def _constrain_carry(self, x, M, was_flat):
    x = nn.with_logical_constraint(x, ("activation_batch", "activation_norm_length", "activation_embed"))
    if was_flat:
      M = nn.with_logical_constraint(
          M.reshape(*M.shape[:2], -1), ("activation_batch", "activation_norm_length", None),
      )
    return x, M

  def prepare(self, carry_pre):
    cfg = self.config
    x_pre, M_pre = carry_pre
    was_flat = M_pre.ndim == 3
    e_x = self.ln_pre_x(x_pre)
    E_M = rms_norm_unit(self._matrix_view(M_pre).astype(jnp.float32), cfg.normalization_layer_epsilon)
    E_M = (E_M * self.ln_pre_m_scale.astype(jnp.float32)[:, None]).astype(cfg.dtype)

    def discretize(dt_bias, A_log):
      dt = jax.nn.softplus(dt_bias.astype(jnp.float32))
      return dt, jnp.exp(-dt * jnp.exp(A_log.astype(jnp.float32)))

    dt_x, decay_x = discretize(self.dt_bias_x, self.A_log_x)
    dt_m, decay_m = discretize(self.dt_bias_m, self.A_log_m)
    u_x = jnp.einsum("btd,df->btf", e_x, self.B_x.astype(cfg.dtype), precision=self.precision)
    U_M = jnp.einsum("btjd,jk->btkd", E_M, self.B_m.astype(cfg.dtype), precision=self.precision)
    carry = self._constrain_carry(jnp.zeros_like(x_pre), jnp.zeros_like(M_pre), was_flat)
    return carry, (decay_x, u_x * dt_x.astype(cfg.dtype), decay_m, U_M * dt_m[:, None].astype(cfg.dtype), was_flat)

  def inject(self, carry, prepared):
    x, M = carry
    decay_x, u_x, decay_m, U_M, was_flat = prepared
    dtype = self.config.dtype
    x = (x.astype(jnp.float32) * decay_x).astype(dtype) + u_x
    M = (self._matrix_view(M).astype(jnp.float32) * decay_m[:, None]).astype(dtype) + U_M
    return self._constrain_carry(x, M, was_flat)

  def readout(self, carry):
    x, M = carry
    dtype = self.config.dtype
    was_flat = M.ndim == 3
    x = jnp.einsum("btd,df->btf", x.astype(dtype), self.C_x.astype(dtype), precision=self.precision)
    M = jnp.einsum("btjd,jk->btkd", self._matrix_view(M).astype(dtype), self.C_m.astype(dtype),
                   precision=self.precision)
    return self._constrain_carry(x, M, was_flat)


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
    lc.validate(cfg.num_query_heads, cfg.head_dim, cfg.emb_dim, cfg.num_decoder_layers, cfg.scan_layers)
    self.loom_cfg = lc

    self.emb_dropout = nn.Dropout(rate=cfg.dropout_rate, broadcast_dims=(-2,))
    self.embed_write = LoomEmbedWrite(config=cfg, loom_cfg=lc, name="embed_write")
    if lc.loom_loop_m_attnres:
      self.m_loop_boundaries = tuple(
          LoomMSlotAttnRes(cfg, lc, name=f"m_loop_res_{r}") for r in range(lc.loom_loop_repeats - 1)
      )
      self.m_coda_boundary = LoomMSlotAttnRes(cfg, lc, name="m_coda_res")

    policy = models_lib.get_remat_policy(cfg)

    def remat_layer(static_argnums):
      if cfg.remat_policy == "none":
        return LoomDecoderLayer
      return nn.remat(
          LoomDecoderLayer,
          prevent_cse=True,
          policy=policy,
          static_argnums=static_argnums,
          rngs={"params": True, "aqt": True, "dropout": True},
      )

    RematLayer = remat_layer((3,))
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
      extra_bcast = 2 if lc.loom_dme_broadcast_rom else 0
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
    elif lc.loom_vector_mudd:
      if not cfg.mudd_postnorm:
        raise ValueError("Loom vector MUDD requires mudd_postnorm=True")
      repeats = lc.loom_loop_repeats
      prelude = lc.loom_loop_prelude if repeats > 1 else 0
      middle = lc.loom_loop_middle if repeats > 1 else 0
      coda = cfg.num_decoder_layers - prelude - middle - 1
      history_slots = cfg.num_decoder_layers + (repeats - 1) * middle

      def make_layers(prefix, count, first_slot, passes=1):
        Layer = remat_layer((3, 4)) if passes > 1 else RematLayer
        return tuple(
            Layer(config=cfg, mesh=self.mesh, quant=self.quant, loom_cfg=lc, name=f"{prefix}_{i}",
                  num_passes=passes,
                  history_slots=tuple(first_slot + i + r * count for r in range(passes))
                  if lc.loom_vector_mudd_per_pass else history_slots)
            for i in range(count)
        )

      # With an explicit tuple of earlier outputs, remat receives references to
      # those outputs instead of a dense history snapshot at every scan step.
      self.prelude_layers = make_layers("prelude_layer", prelude, 1)
      self.middle_layers = make_layers("middle_layer", middle, 1 + prelude, repeats)
      self.coda_layers = make_layers("coda_layer", coda, 1 + prelude + repeats * middle)
      self.loop_boundaries = tuple(
          LoomLoopBoundary(cfg, lc, name=f"loop_boundary_{r}") for r in range(repeats - 1)
      ) if lc.loom_loop_boundary_gate else ()
      self.last_layer = RematLayer(
          config=cfg, mesh=self.mesh, quant=self.quant, loom_cfg=lc, name="last_layer",
          write_M=False, is_last_layer=True,
          history_slots=(history_slots,) if lc.loom_vector_mudd_per_pass else history_slots,
      )
    elif cfg.scan_layers and cfg.num_decoder_layers > 1:
      if lc.loom_loop_repeats == 1:
        self.layers = scan_loom_layers(
            self, cfg, RematLayer, cfg.num_decoder_layers - 1, "layers", self.mesh, self.quant, lc,
        )
      else:
        prelude, middle = lc.loom_loop_prelude, lc.loom_loop_middle
        coda = cfg.num_decoder_layers - prelude - middle - 1
        self.prelude_layers = scan_loom_layers(
            self, cfg, RematLayer, prelude, "prelude_layers", self.mesh, self.quant, lc,
        ) if prelude else None
        self.middle_layers = scan_loom_layers(
            self, cfg, remat_layer((3, 4)), middle, "middle_layers", self.mesh, self.quant, lc,
            num_passes=lc.loom_loop_repeats,
        )
        self.coda_layers = scan_loom_layers(
            self, cfg, RematLayer, coda, "coda_layers", self.mesh, self.quant, lc,
        ) if coda else None
        self.loop_boundaries = [
            LoomLoopBoundary(cfg, lc, name=f"loop_boundary_{r}") for r in range(lc.loom_loop_repeats - 1)
        ] if lc.loom_loop_boundary_gate else []
        self.parcae_loop = LoomParcaeLoop(cfg, lc, name="parcae_loop") if lc.loom_loop_parcae else None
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

  def _run_m_attnres_loop(self, carry, run_pass):
    M_pre = M_in = carry[1]
    for pass_idx, boundary in enumerate((*self.m_loop_boundaries, self.m_coda_boundary)):
      carry = run_pass(carry, pass_idx)
      M_out = carry[1]
      delta = (M_out.astype(jnp.float32) - M_in.astype(jnp.float32)).astype(M_out.dtype)
      M_in = boundary(M_pre, delta)
      carry = (carry[0], M_in, *carry[2:])
    return carry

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
    static_pass = (self.loom_cfg.loom_loop_rotate_ffn_x or self.loom_cfg.loom_loop_ffn_x_block_shifts
                   or self.loom_cfg.loom_vector_mudd_per_pass)
    get_pass = LoomStaticPass if static_pass else int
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
          seg_args = (*bcast, 0, E)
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
    elif self.loom_cfg.loom_vector_mudd:
      carry = (x, M, (x,))
      for layer in self.prelude_layers:
        carry, _ = layer(carry, *bcast)

      def run_pass(carry, pass_idx):
        for layer in self.middle_layers:
          carry, _ = layer(carry, *bcast, get_pass(pass_idx))
        return carry

      if self.loom_cfg.loom_loop_m_attnres:
        carry = self._run_m_attnres_loop(carry, run_pass)
      else:
        anchor = carry[:2]
        for pass_idx in range(self.loom_cfg.loom_loop_repeats):
          if pass_idx and self.loop_boundaries:
            x, M = self.loop_boundaries[pass_idx - 1](carry[:2], anchor)
            carry = (x, M, carry[2][:-1] + (x,))
          carry = run_pass(carry, pass_idx)
      for layer in self.coda_layers:
        carry, _ = layer(carry, *bcast)
      carry, _ = self.last_layer(carry, *bcast)
    elif cfg.scan_layers and cfg.num_decoder_layers > 1:
      if self.loom_cfg.loom_loop_repeats == 1:
        carry, _ = self.layers(carry, *bcast)
      else:
        if self.prelude_layers is not None:
          carry, _ = self.prelude_layers(carry, *bcast)
        if self.parcae_loop is not None:
          carry, prepared = self.parcae_loop.prepare(carry)
          for pass_idx in range(self.loom_cfg.loom_loop_repeats):
            carry = self.parcae_loop.inject(carry, prepared)
            carry, _ = self.middle_layers(carry, *bcast, get_pass(pass_idx))
          carry = self.parcae_loop.readout(carry)
        elif self.loom_cfg.loom_loop_m_attnres:
          carry = self._run_m_attnres_loop(
              carry, lambda c, p: self.middle_layers(c, *bcast, get_pass(p))[0],
          )
        else:
          anchor = carry
          for pass_idx in range(self.loom_cfg.loom_loop_repeats):
            if pass_idx and self.loop_boundaries:
              carry = self.loop_boundaries[pass_idx - 1](carry, anchor)
            carry, _ = self.middle_layers(carry, *bcast, get_pass(pass_idx))
        if self.coda_layers is not None:
          carry, _ = self.coda_layers(carry, *bcast)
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
