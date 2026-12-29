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

import dataclasses
import functools
import math
from typing import Any, Optional

from flax import linen as nn, struct
import jax
from jax import lax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

import common_types
from layers import dc
from layers import dc_pallas
from layers import embeddings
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
  loom_mha_head_gate: bool = False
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
  loom_m_shift_enabled: bool = True
  loom_read_key_scale: float = 0.1
  loom_read_key_eps: float = 1e-4
  loom_write_eps: Optional[float] = None
  loom_embed_write_divisor: Optional[float] = None
  loom_ffn_write_v_norm: bool = False
  loom_vector_mudd: bool = False
  loom_qk_scale_dim: str = "head_dim"  # 'head_dim' | 'qk_dim'
  loom_clone_vo_init: bool = True
  loom_init_std: float = 0.006
  loom_loop_repeats: int = 1
  loom_loop_prelude: int = 0
  loom_loop_middle: int = 0
  loom_loop_untie_read: bool = False
  loom_loop_untie_write: bool = False
  loom_loop_untie_gate_kernels: bool = False
  loom_loop_untie_rank_down_kernels: bool = False
  loom_loop_share_rank_up_kernels: bool = False
  loom_loop_rotate_ffn_x: bool = False
  loom_loop_ffn_x_rotate_third: bool = True
  loom_loop_ffn_x_block_shifts: tuple[int, ...] = ()
  loom_loop_boundary_gate: bool = False
  loom_loop_anchor_init: float = 0.15
  loom_loop_parcae: bool = False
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

  def qk_nope_dim(self, head_dim: int) -> int:
    return head_dim - self.loom_rope_dim if self.rope_overwrite else head_dim

  def validate(self, num_heads: int, head_dim: int, emb_dim: int,
               num_decoder_layers: Optional[int] = None, scan_layers: bool = True) -> None:
    if self.loom_backbone not in ("llama", "pythia"):
      raise ValueError(f"loom_backbone must be 'llama' or 'pythia', got {self.loom_backbone!r}")
    if self.loom_vector_mudd and self.loom_backbone != "llama":
      raise ValueError("Loom vector MUDD requires the Llama backbone")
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
    if not isinstance(self.loom_mha_head_gate, bool):
      raise ValueError(f"loom_mha_head_gate must be bool, got {self.loom_mha_head_gate!r}")
    if not isinstance(self.loom_m_shift_enabled, bool):
      raise ValueError(f"loom_m_shift_enabled must be bool, got {self.loom_m_shift_enabled!r}")
    if not self.loom_m_shift_enabled and self.loom_backbone != "llama":
      raise ValueError("Disabling Loom MShift requires the Llama backbone")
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
                 "loom_loop_rotate_ffn_x", "loom_loop_ffn_x_rotate_third", "loom_loop_untie_gate_kernels",
                 "loom_loop_share_rank_up_kernels", "loom_loop_untie_rank_down_kernels"):
      if not isinstance(getattr(self, name), bool):
        raise ValueError(f"{name} must be bool")
    if self.loom_loop_untie_gate_kernels and not (
        self.loom_loop_repeats > 1 and self.loom_loop_untie_read and self.loom_loop_untie_write
    ):
      raise ValueError("Per-pass Loom gate kernels require repeated layers and untied reads and writes")
    if self.loom_loop_share_rank_up_kernels and not (
        self.loom_loop_repeats > 1 and self.loom_loop_untie_read and self.loom_loop_untie_write
    ):
      raise ValueError("Shared rank-up kernels require repeated layers with per-pass read and write biases")
    if self.loom_loop_untie_rank_down_kernels and not (
        self.loom_loop_repeats > 1 and self.loom_loop_untie_read and self.loom_loop_untie_write
    ):
      raise ValueError("Per-pass rank-down kernels require repeated layers and untied reads and writes")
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


def m_norm(M: Array, eps: float) -> Array:
  """Whole-matrix RMSNorm over `(-2, -1) = (k, d)` of `M` `[b, t, k, d]` (Paper Eq. 7)."""
  f = M.astype(jnp.float32)
  return (f * lax.rsqrt(jnp.mean(jnp.square(f), axis=(-2, -1), keepdims=True) + eps)).astype(M.dtype)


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


class LoomPassLinear(nn.Module):
  """Store independent per-pass matrices with identical initial values."""

  config: Any
  features: int
  axes: tuple[Optional[str], Optional[str]]
  kernel_init: Any
  num_passes: int

  @nn.compact
  def __call__(self, x, pass_idx):
    def broadcast_init(key, shape, dtype):
      return jnp.broadcast_to(self.kernel_init(key, shape[1:], dtype), shape)

    kernel = pass_param(self, "kernel", broadcast_init, self.axes,
                        (x.shape[-1], self.features), self.num_passes)
    dtype = self.config.dtype
    return jnp.matmul(x.astype(dtype), kernel[pass_idx].astype(dtype),
                      precision=lax.Precision(self.config.matmul_precision))


def pass_linear_projection(cfg, num_passes, features, init, axes, name, *, quant=None):
  if num_passes > 1:
    if quant is not None:
      raise ValueError("Per-pass Loom linear projections require unquantized kernels")
    return LoomPassLinear(cfg, features, axes, init, num_passes, name=name)
  return dense_proj(features, init, axes, cfg, quant=quant, name=name)


def gate_projection(cfg, lc, num_passes, features, init, axes, name):
  passes = num_passes if lc.loom_loop_untie_gate_kernels else 1
  return pass_linear_projection(cfg, passes, features, init, axes, name)


def apply_pass_projection(projection, x, pass_idx):
  return projection(x, pass_idx) if isinstance(projection, LoomPassLinear) else projection(x)


class LoomPassRankUp(nn.Module):
  """Rank-up projection with per-pass bias and optional kernel sharing."""

  config: Any
  features: tuple[int, int]
  axes: tuple[Optional[str], ...]
  kernel_init: Any
  num_passes: int
  share_kernel: bool = False

  @nn.compact
  def __call__(self, x, pass_idx):
    kernel_passes = 1 if self.share_kernel else self.num_passes
    kernel = pass_param(self, "kernel", self.kernel_init, self.axes,
                        (x.shape[-1], *self.features), kernel_passes)
    bias = pass_param(self, "bias", nn.initializers.zeros, self.axes[1:], self.features, self.num_passes)
    dtype = self.config.dtype
    return jnp.einsum(
        "...r,rhk->...hk", x.astype(dtype), select_pass(kernel, kernel_passes, pass_idx).astype(dtype),
        precision=lax.Precision(self.config.matmul_precision),
    ) + bias[pass_idx].astype(dtype)


def rank_up_projection(cfg, lc, up_lead_axis, initializer, num_passes, name):
  features = (cfg.num_query_heads, lc.loom_d_k)
  axes = (up_lead_axis, "q_heads", "kv")
  if num_passes > 1:
    return LoomPassRankUp(cfg, features, axes, initializer, num_passes,
                          share_kernel=lc.loom_loop_share_rank_up_kernels, name=name)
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
                     name: str, mesh: Any, quant: Any, loom_cfg: LoomConfig, num_passes: int = 1):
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
      in_axes=(nn.broadcast,) * (4 if num_passes > 1 else 3),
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
    self.W_sg = gate_projection(cfg, lc, self.num_passes, d_k, nn.initializers.zeros, ("embed", "kv"), "W_sg")
    self.b_sg = pass_param(self, "b_sg", nn.initializers.constant(logit(lc.loom_m_shift_init)),
                           ("kv",), (d_k,), self.num_passes)

  def logits(self, x: Array, pass_idx: int = 0) -> Array:
    bias = select_pass(self.b_sg, self.num_passes, pass_idx)
    return apply_pass_projection(self.W_sg, x, pass_idx).astype(jnp.float32) + bias.astype(jnp.float32)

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
    self.W_rg = gate_projection(cfg, lc, self.num_passes, n, zeros_init, ("embed", "q_heads"), "W_rg")
    self.b_rg = pass_param(self, "b_rg", nn.initializers.constant(logit(read_open)),
                           ("q_heads",), (n,), self.num_passes)
    self.q_bar = pass_param(self, "q_bar", qbar_init, ("q_heads", "kv"), (n, d_k), self.num_passes)
    self.W_rg_bar = gate_projection(cfg, lc, self.num_passes, n, zeros_init, ("embed", "q_heads"), "W_rg_bar")
    self.b_rg_bar = pass_param(self, "b_rg_bar", nn.initializers.constant(stat_bias),
                               ("q_heads",), (n,), self.num_passes)

  def raw_ports(self, x: Array, xr: Array, pass_idx: int = 0) -> tuple[Array, Array, Array]:
    """Raw `(qm_raw, dyn_gate_logits, stat_gate)` for fused TPU Pallas `read`."""
    cfg, lc = self.config, self.loom_cfg
    stat_init = float(lc.loom_static_read_gate_init)
    qm_raw = self.W_r2(xr, pass_idx) if self.num_passes > 1 else self.W_r2(xr)
    dyn_logits = apply_pass_projection(self.W_rg, x, pass_idx)
    dyn_logits += jnp.asarray(select_pass(self.b_rg, self.num_passes, pass_idx), cfg.dtype)
    stat_logits = apply_pass_projection(self.W_rg_bar, x, pass_idx)
    stat_logits += jnp.asarray(select_pass(self.b_rg_bar, self.num_passes, pass_idx), cfg.dtype)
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

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    n = cfg.num_query_heads
    loom_init = nn.initializers.normal(lc.loom_init_std)

    self.W_w2 = rank_up_projection(cfg, lc, self.up_lead_axis, loom_init, self.num_passes, "W_w2")
    self.W_wg = gate_projection(cfg, lc, self.num_passes, n, loom_init, ("embed", "q_heads"), "W_wg")
    self.b_wg = pass_param(self, "b_wg", nn.initializers.constant(logit(lc.loom_write_gate_init)),
                           ("q_heads",), (n,), self.num_passes)

  def project(self, xw: Array, pass_idx: int) -> Array:
    return self.W_w2(xw, pass_idx) if self.num_passes > 1 else self.W_w2(xw)

  def gate_bias(self, pass_idx: int) -> Array:
    return jnp.asarray(select_pass(self.b_wg, self.num_passes, pass_idx), self.config.dtype)

  def factors(self, o: Array, x: Array, xw: Array, pass_idx: int = 0) -> tuple[Array, Array, Array]:
    """Raw `(o, wg_logits, km_raw)` write factors (used directly by fused TPU Pallas `write`)."""
    km_raw = self.project(xw, pass_idx)
    wg_logits = apply_pass_projection(self.W_wg, x, pass_idx) + self.gate_bias(pass_idx)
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

    self.read_passes = self.num_passes if lc.loom_loop_untie_read else 1
    self.rank_down_passes = self.num_passes if lc.loom_loop_untie_rank_down_kernels else 1
    self.m_shift = (
        MShift(config=cfg, loom_cfg=lc, num_passes=self.read_passes, name="m_shift")
        if lc.loom_m_shift_enabled else None
    )
    self.W_r1 = pass_linear_projection(cfg, self.rank_down_passes, d_r, loom_init, ("embed", None), "W_r1")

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

    self.W_q = dense_proj((n, r_dim), loom_init, ("embed", "q_heads", "kv"), cfg, name="W_q")
    self.W_k = dense_proj((n, r_dim), loom_init, ("embed", "kv_heads", "kv_head_dim"), cfg, name="W_k")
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

    if self.write_M:
      self.W_w1 = pass_linear_projection(cfg, self.rank_down_passes, d_r, loom_init, ("embed", None), "W_w1")
      write_passes = self.num_passes if lc.loom_loop_untie_write else 1
      self.m_write = MWrite(config=cfg, loom_cfg=lc, up_lead_axis=up_lead, num_passes=write_passes, name="m_write")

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

  def __call__(self, x: Array, positions: Array, segment_ids, M_in: Array, window: int, pass_idx: int = 0):
    cfg, lc = self.config, self.loom_cfg
    d = cfg.head_dim
    use_dc = lc.loom_attention != "splash"
    fuse_qknorm = bool(use_dc and lc.loom_dc_qk_norm and lc.loom_dc_fuse_qknorm)

    x = nn.with_logical_constraint(x, ("activation_batch", "activation_length", "activation_embed"))
    if lc.loom_pallas and is_tpu_target(cfg, self.mesh):
      valid = m_shift_valid_mask(x.shape, segment_ids, positions) if self.m_shift is not None else None
      return loom_pallas.mha_forward(
          self, x, positions, segment_ids, M_in, window,
          use_qk_norm=fuse_qknorm, logit_scale_dim=d, valid_shift_mask=valid, pass_idx=pass_idx,
      )

    # 1. Vertical reads from shifted & normalized matrix memory M (Paper Eqs. 5, 7)
    eps = float(cfg.normalization_layer_epsilon)
    matrix = self.m_shift(M_in, x, segment_ids, positions, pass_idx) if self.m_shift is not None else M_in
    M_tilde = m_norm(matrix, eps)
    xr = nn.gelu(apply_pass_projection(self.W_r1, x, pass_idx))                # btD,Dm->btm
    c_qk = select_pass(self.c_qk, self.read_passes, pass_idx)[0]
    c_vo = select_pass(self.c_vo, self.read_passes, pass_idx)[0]
    q_tilde = self.read_q(M_tilde, x, xr, c_qk, pass_idx)
    k_tilde = self.read_k(M_tilde, x, xr, c_qk, pass_idx)
    o_m = self.read_o(M_tilde, x, xr, c_vo, pass_idx)  # Initialize read_o before read_v for vo_clone_init.
    v = self.read_v(M_tilde, x, xr, c_vo, pass_idx)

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
    xw = nn.gelu(apply_pass_projection(self.W_w1, x, pass_idx))                # btD,Dm->btm
    return dx, M_in, self.m_write.factors(o, x, xw, pass_idx)


class LoomVectorMudd(nn.Module):
  """Route one vector history to attention and to the shared FFN/residual stream."""

  config: Any
  mesh: Any
  quant: Any
  history_slots: int

  @nn.compact
  def __call__(self, x, history):
    cfg = self.config
    weights = mudd.Mlp(
        cfg, self.mesh, self.quant, self.history_slots, C=2, force_router=True,
        hidden_expand_override=1, name="router",
    )(x)
    # Use only the populated slots without materializing a stacked history.
    weights = jnp.moveaxis(weights[..., :len(history)], -2, 0)[..., None]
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


class LoomDecoderLayer(nn.Module):
  """Single LoomFormer block `(x, M) <- (x, M) + LoomMHA + FFN` (Paper Eqs. 9, 11)."""

  config: Any
  mesh: Any
  quant: Any = None
  loom_cfg: LoomConfig = LoomConfig()
  write_M: bool = True
  is_last_layer: bool = False
  num_passes: int = 1
  history_slots: int = 0

  def setup(self):
    cfg, lc = self.config, self.loom_cfg
    loom_init = nn.initializers.normal(lc.loom_init_std)
    write_here = self.write_M and not self.is_last_layer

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
      rank_down_passes = self.num_passes if lc.loom_loop_untie_rank_down_kernels else 1
      self.ffn_W_w1 = pass_linear_projection(
          cfg, rank_down_passes, d_r, loom_init, ("embed", None), "ffn_W_w1", quant=self.quant,
      )
      write_passes = self.num_passes if lc.loom_loop_untie_write else 1
      self.ffn_m_write = MWrite(
          config=cfg, loom_cfg=lc, up_lead_axis=up_lead, num_passes=write_passes, name="ffn_m_write",
      )

    self.dropout = nn.Dropout(rate=cfg.dropout_rate, broadcast_dims=(-2,))
    if self.history_slots:
      self.vector_mudd = LoomVectorMudd(cfg, self.mesh, self.quant, self.history_slots, name="vector_mudd")

  def __call__(self, carry, decoder_segment_ids, decoder_positions,
               deterministic: bool = False, pass_idx: int | LoomStaticPass = 0):
    cfg, lc = self.config, self.loom_cfg
    if isinstance(pass_idx, LoomStaticPass):
      pass_idx = pass_idx.index
    write_here = self.write_M and not self.is_last_layer
    x, M = carry[:2]
    was_flat = M.ndim == 3
    if was_flat:
      M = M.reshape(x.shape[:2] + (lc.loom_d_k, cfg.head_dim))

    x = nn.with_logical_constraint(x, ("activation_batch", "activation_norm_length", "activation_embed"))
    x = checkpoint_name(x, "decoder_layer_input")

    # 1. LoomMHA sub-layer
    x_attn, x_base = self.vector_mudd(x, carry[2]) if self.history_slots else (x, x)
    h1 = self.ln_1(x_attn, pass_idx) if self.untie_norms else self.ln_1(x_attn)
    h1 = nn.with_logical_constraint(h1, ("activation_batch", "activation_norm_length", "activation_embed"))
    dx, M, attn_write = self.loom_mha(h1, decoder_positions, decoder_segment_ids, M, cfg.max_target_length, pass_idx)
    x_mid = x_base + nn.with_logical_constraint(dx, ("activation_batch", "activation_norm_length", "activation_embed"))

    # 2. Dual-branch FFN (`ffn_x` -> vector stream `x`; `ffn_m` -> matrix stream `M`, Paper Eq. 9)
    h2 = self.ln_2(x_mid, pass_idx) if self.untie_norms else self.ln_2(x_mid)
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

    if write_here:
      n, d = cfg.num_query_heads, cfg.head_dim
      write_eps = float(lc.loom_write_eps if lc.loom_write_eps is not None else cfg.normalization_layer_epsilon)
      o_ffn = self.ffn_m(h2, deterministic=deterministic).reshape(h2.shape[:2] + (n, d))  # bt(nd)->btnd
      xw_f = nn.gelu(apply_pass_projection(self.ffn_W_w1, h2, pass_idx))      # btD,Dm->btm

      if lc.loom_pallas and is_tpu_target(cfg, self.mesh):
        ffn_divisor = None if lc.loom_ffn_write_v_norm else 1.0
        M = loom_pallas.write(
            M, [attn_write, self.ffn_m_write.factors(o_ffn, h2, xw_f, pass_idx)],
            epsilon=write_eps, content_divisors=(None, ffn_divisor),
            forward_tile=128, reverse_tile=128, vmem_mib=lc.loom_pallas_vmem_mib,
        )
      else:
        o_attn, wg_a_logits, km_a_raw = attn_write
        km_a = rms_norm_unit(km_a_raw, write_eps) * jax.nn.sigmoid(wg_a_logits)[..., None]  # btnk,btn1->btnk
        dM_attn = jnp.einsum("btnk,btnd->btkd", km_a, rms_norm_unit(o_attn, write_eps))     # btnk,btnd->btkd
        if lc.loom_ffn_write_v_norm:
          o_ffn = rms_norm_unit(o_ffn, write_eps)
        dM_ffn = self.ffn_m_write(o_ffn, h2, xw_f, pass_idx)
        M = (M + dM_attn + dM_ffn).astype(cfg.dtype)

    x_out = self.dropout(x_mid + df_x, deterministic=deterministic)
    x_out = nn.with_logical_constraint(x_out, ("activation_batch", "activation_norm_length", "activation_embed"))
    if was_flat:
      M = nn.with_logical_constraint(
          M.reshape(x_out.shape[:2] + (lc.loom_d_k * cfg.head_dim,)),
          ("activation_batch", "activation_norm_length", None),
      )
    if self.history_slots:
      return (x_out, M, carry[2] + (x_out,)), None
    return (x_out, M), None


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
    if lc.loom_vector_mudd:
      if not cfg.mudd_postnorm:
        raise ValueError("Loom vector MUDD requires mudd_postnorm=True")
      repeats = lc.loom_loop_repeats
      prelude = lc.loom_loop_prelude if repeats > 1 else 0
      middle = lc.loom_loop_middle if repeats > 1 else 0
      coda = cfg.num_decoder_layers - prelude - middle - 1
      history_slots = cfg.num_decoder_layers + (repeats - 1) * middle

      def make_layers(prefix, count, passes=1):
        Layer = remat_layer((3, 4)) if passes > 1 else RematLayer
        return tuple(
            Layer(config=cfg, mesh=self.mesh, quant=self.quant, loom_cfg=lc, name=f"{prefix}_{i}",
                  num_passes=passes, history_slots=history_slots)
            for i in range(count)
        )

      # With an explicit tuple of earlier outputs, remat receives references to
      # those outputs instead of a dense history snapshot at every scan step.
      self.prelude_layers = make_layers("prelude_layer", prelude)
      self.middle_layers = make_layers("middle_layer", middle, repeats)
      self.coda_layers = make_layers("coda_layer", coda)
      self.loop_boundaries = tuple(
          LoomLoopBoundary(cfg, lc, name=f"loop_boundary_{r}") for r in range(repeats - 1)
      ) if lc.loom_loop_boundary_gate else ()
      self.last_layer = RematLayer(
          config=cfg, mesh=self.mesh, quant=self.quant, loom_cfg=lc, name="last_layer",
          write_M=False, is_last_layer=True, history_slots=history_slots,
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
    static_pass = self.loom_cfg.loom_loop_rotate_ffn_x or self.loom_cfg.loom_loop_ffn_x_block_shifts
    get_pass = LoomStaticPass if static_pass else int
    if self.loom_cfg.loom_vector_mudd:
      carry = (x, M, (x,))
      for layer in self.prelude_layers:
        carry, _ = layer(carry, *bcast)
      anchor = carry[:2]
      for pass_idx in range(self.loom_cfg.loom_loop_repeats):
        if pass_idx and self.loop_boundaries:
          x, M = self.loop_boundaries[pass_idx - 1](carry[:2], anchor)
          carry = (x, M, carry[2][:-1] + (x,))
        for layer in self.middle_layers:
          carry, _ = layer(carry, *bcast, get_pass(pass_idx))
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
