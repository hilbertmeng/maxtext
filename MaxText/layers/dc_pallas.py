"""Unified Two-Pass Global Flash-DCMHA Pallas kernel for (grouped) query-wise DC2.

Supports arbitrary head grouping `G = dc_num_groups` (`M = H // G` heads per group), arbitrary
within-group dynamic composition rank `R = dc_dynamic_rank` (including ungrouped `G=1, M=16, R=2`
and grouped `G=4, M=4, R=1`), standard (`k <= q`) or strictly causal (`k < q`, row `q = 0` and
segment-initial tokens returning exact zeros for LoomFormer), and heterogeneous/unaligned head widths
`(D_qk, D_v)` (e.g. `D_qk = 93, D_v = 75` in LoomFormerMedium via transparent 8-sublane zero-padding):

  For group g in [0, G), query q, key k (0 <= k <= q or 0 <= k < q), within-group head h in [0, M):
    S[g, m, k, q]       = <K[k, g, m, :D_qk], Q[q, g, m, :D_qk]>
    S_tilde[g, h, k, q] = (1 + pre_dd[q, g, h]) * S[g, h, k, q]
                          + sum_{r=0}^{R-1} pre_w2[q, g, r, h] * sum_{m=0}^{M-1} pre_w1[q, g, r, m] * S[g, m, k, q]
    P[g, m, k, q]       = softmax_{valid k}(S_tilde[g, m, k, q])   (0 when no valid k exists for q)
    P_tilde[g, h, k, q] = (1 + post_dd[q, g, h]) * P[g, h, k, q]
                          + sum_{r=0}^{R-1} post_w2[q, g, r, h] * sum_{m=0}^{M-1} post_w1[q, g, r, m] * P[g, m, k, q]
    Out[q, g, h, :D_v]  = sum_{valid k} P_tilde[g, h, k, q] * V[k, g, h, :D_v]

Hardware & algebraic optimizations on TPU (v5p / v6e):
  1. Group-parallel 4D Pallas grid `(B, G, N_q, ...)`: when `G=4`, each Pallas instance holds only
     `M=4` heads in VMEM (4x smaller score tiles), unlocking 1024x1024 (`compute=512`) blocks matching
     `SplashTunedBlocks1024` and halving backward partial-dQ HBM traffic (`N_kv: 8 -> 4`).
  2. Within-group `(M*D_qk)` / `(M*D_v)` MXU channel factorization + single-kernel fused 2-pass forward;
     only 8-sublane alignment (`D_qk % 8 == 0, D_v % 8 == 0`) is required, handled automatically via
     mathematically exact zero-padding and output slicing.
  3. Exact O(T) backward Delta identity via saved `O_bar`:
       Delta[g, m, q] = <O_bar[g, m, :, q], dO_bar[g, m, :, q]>
                        + sum_{r=0}^{R-1} post_w1[g, r, m, q] * dw1_post[g, r, m, q],
     eliminating the M-head `V^T @ dO` matmul and 80% of VPU reductions from Backward Pass 1.
  4. Optional residual checkpointing (`residual_checkpoint_name` / `bam_splash_residual_name`) preserves
     `(O_bar, G_r, LSE)` across layer rematerialization, matching SplashAttention's contract.
"""

from __future__ import annotations

import functools
from typing import Any, Optional

from flax import linen as nn
import jax
from jax import ad_checkpoint
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.shard_map import shard_map
import jax.numpy as jnp
import numpy as np

F32 = jnp.float32
DEFAULT_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.dtype("float32")).max)


def _pad8(n: int) -> int:
  return ((n + 7) // 8) * 8


def pack_dc2_pre_weights(
    qw1: jax.Array,
    qw2: jax.Array,
    qdd: Optional[jax.Array] = None,
) -> jax.Array:
  """Packs `(qw1 [B,T,G,R,M], qw2 [B,T,G,R,M], optional 1+qdd [B,T,G,M])` into `[B, G, W_PAD, T]` FP32."""
  b, t, g, r, m = qw1.shape
  w1 = qw1.astype(F32).transpose(0, 2, 3, 4, 1).reshape(b, g, r * m, t)
  w2 = qw2.astype(F32).transpose(0, 2, 3, 4, 1).reshape(b, g, r * m, t)
  parts = [w1, w2]
  if qdd is not None:
    d1 = (1.0 + qdd.astype(F32)).transpose(0, 2, 3, 1)  # [B, G, M, T]
    parts.append(d1)
  cat = jnp.concatenate(parts, axis=2)                  # [B, G, (2R (+1))*M, T]
  pad = _pad8(cat.shape[2]) - cat.shape[2]
  return jnp.pad(cat, ((0, 0), (0, 0), (0, pad), (0, 0))) if pad else cat


def pack_dc2_w1post(post_qw1: jax.Array) -> jax.Array:
  """Packs post_qw1 [B,T,G,R,M] into [B, G, W1_PAD, T] FP32."""
  b, t, g, r, m = post_qw1.shape
  w1 = post_qw1.astype(F32).transpose(0, 2, 3, 4, 1).reshape(b, g, r * m, t)
  pad = _pad8(w1.shape[2]) - w1.shape[2]
  return jnp.pad(w1, ((0, 0), (0, 0), (0, pad), (0, 0))) if pad else w1


def _reference_dc2_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    pre_args: tuple[jax.Array, jax.Array, Optional[jax.Array]],
    post_args: tuple[jax.Array, jax.Array, Optional[jax.Array]],
    seg_ids: Optional[jax.Array] = None,
    dot_prec: Any = None,
    strictly_causal: bool = False,
) -> jax.Array:
  """Exact chunked pure-JAX reference for arbitrary `(G, R, D_qk, D_v)`, `use_dd`, and `strictly_causal`."""
  b, t, h, d_qk = q.shape
  d_v = v.shape[-1]
  g = pre_args[0].shape[2]
  m = h // g
  qg = q.reshape(b, t, g, m, d_qk).astype(F32)
  kg = k.reshape(b, t, g, m, d_qk).astype(F32)
  vg = v.reshape(b, t, g, m, d_v)

  def _apply_chp(x: jax.Array, args_slice: tuple[jax.Array, jax.Array, Optional[jax.Array]]) -> jax.Array:
    w1, w2, dd = args_slice[0].astype(F32), args_slice[1].astype(F32), args_slice[2]
    hid = jnp.einsum("bgmcs,bcgim->bgics", x, w1, precision=dot_prec, preferred_element_type=F32)
    out = jnp.einsum("bgics,bcgim->bgmcs", hid, w2, precision=dot_prec, preferred_element_type=F32)
    if dd is None:
      return x + out
    return x * (1.0 + dd.astype(F32).transpose(0, 2, 3, 1)[:, :, :, :, None]) + out

  cs = min(256, t)
  outs = []
  for q0 in range(0, t, cs):
    q1 = min(q0 + cs, t)
    s_end = (q1 - 1) if strictly_causal else q1
    if s_end <= 0:
      outs.append(jnp.zeros((b, q1 - q0, g, m, d_v), dtype=v.dtype))
      continue
    s_chunk = jnp.einsum("bcgmd,bsgmd->bgmcs", qg[:, q0:q1], kg[:, :s_end], precision=dot_prec, preferred_element_type=F32)
    pre_slice = tuple(None if a is None else a[:, q0:q1] for a in pre_args)
    post_slice = tuple(None if a is None else a[:, q0:q1] for a in post_args)
    s_tilde = _apply_chp(s_chunk, pre_slice)

    q_idx = jnp.arange(q0, q1)[:, None]
    k_idx = jnp.arange(0, s_end)[None, :]
    causal_ok = (k_idx < q_idx) if strictly_causal else (k_idx <= q_idx)
    valid = causal_ok[None, None, None, :, :]
    if seg_ids is not None:
      seg_match = (seg_ids[:, q0:q1, None] == seg_ids[:, None, :s_end])[:, None, None, :, :]
      valid = valid & seg_match

    p = jax.nn.softmax(jnp.where(valid, s_tilde, DEFAULT_MASK_VALUE), axis=-1)
    p = jnp.where(valid, p, 0.0)
    p_tilde = jnp.where(valid, _apply_chp(p, post_slice), 0.0).astype(v.dtype)
    o_chunk = jnp.einsum("bgmcs,bsgmd->bcgmd", p_tilde, vg[:, :s_end], precision=dot_prec, preferred_element_type=F32)
    outs.append(o_chunk.astype(v.dtype))

  return jnp.concatenate(outs, axis=1).reshape(b, t, h, d_v).astype(v.dtype)


@functools.lru_cache(maxsize=32)
def _fused_fwd_schedule(seq_len: int, b_q: int, b_kv: int, num_sub: int):
  nq, nkv = seq_len // b_q, seq_len // b_kv
  width = 2 * nkv
  k_idx = np.zeros((nq, width), dtype=np.int32)
  v_idx = np.zeros((nq, width), dtype=np.int32)
  mode = np.zeros((nq, width), dtype=np.int32)
  for i in range(nq):
    q_start, q_end = i * b_q, (i + 1) * b_q - 1
    cnt = min(nkv, q_end // b_kv + 1)
    if cnt == 1 and num_sub == 1:
      k_idx[i, :] = 0
      v_idx[i, :] = 0
      mode[i, 0] = 5
    else:
      for j in range(cnt):
        k_end = (j + 1) * b_kv - 1
        k_idx[i, j] = j
        v_idx[i, j] = 0
        mode[i, j] = 2 if k_end <= q_start else 1
        k_idx[i, cnt + j] = j
        v_idx[i, cnt + j] = j
        mode[i, cnt + j] = 4 if k_end <= q_start else 3
      for s in range(2 * cnt, width):
        k_idx[i, s] = cnt - 1
        v_idx[i, s] = cnt - 1
        mode[i, s] = 0
  return k_idx, v_idx, mode


@functools.lru_cache(maxsize=32)
def _q_major_schedule(seq_len: int, b_q: int, b_kv: int):
  nq, nkv = seq_len // b_q, seq_len // b_kv
  kv_idx = np.zeros((nq, nkv), dtype=np.int32)
  run_mask = np.zeros((nq, nkv), dtype=np.int32)
  for i in range(nq):
    q_start, q_end = i * b_q, (i + 1) * b_q - 1
    last_valid = min(nkv - 1, q_end // b_kv)
    for j in range(nkv):
      k_end = (j + 1) * b_kv - 1
      if j * b_kv <= q_end:
        kv_idx[i, j] = j
        run_mask[i, j] = 2 if k_end <= q_start else 1
      else:
        kv_idx[i, j] = last_valid
        run_mask[i, j] = 0
  return kv_idx, run_mask


@functools.lru_cache(maxsize=32)
def _kv_major_schedule(seq_len: int, b_q: int, b_kv: int):
  nq, nkv = seq_len // b_q, seq_len // b_kv
  q_idx = np.zeros((nkv, nq), dtype=np.int32)
  run_mask = np.zeros((nkv, nq), dtype=np.int32)
  for j in range(nkv):
    k_start, k_end = j * b_kv, (j + 1) * b_kv - 1
    first_valid = k_start // b_q
    for i in range(nq):
      q_start, q_end = i * b_q, (i + 1) * b_q - 1
      if q_end >= k_start:
        q_idx[j, i] = i
        run_mask[j, i] = 2 if k_end <= q_start else 1
      else:
        q_idx[j, i] = first_valid
        run_mask[j, i] = 0
  return q_idx, run_mask


def _sub_valid(
    mode: jax.Array,
    q_offset: jax.Array,
    k_offset: jax.Array,
    bq: int,
    ckv: int,
    q_seg: Optional[jax.Array] = None,
    k_seg: Optional[jax.Array] = None,
    strictly_causal: bool = False,
) -> jax.Array:
  should_not_mask = mode != 1
  q_pos = q_offset + lax.broadcasted_iota(jnp.int32, (ckv, bq), 1)
  k_pos = k_offset + lax.broadcasted_iota(jnp.int32, (ckv, bq), 0)
  causal_ok = (q_pos > k_pos) if strictly_causal else (q_pos >= k_pos)
  valid = causal_ok | should_not_mask
  if q_seg is not None and k_seg is not None:
    valid = valid & (q_seg == k_seg)
  return valid


@functools.lru_cache(maxsize=32)
def _make_tpu_dc2_kernels(
    num_groups: int,
    group_heads: int,
    rank: int,
    qk_dim: int,
    v_dim: int,
    bq: int,
    bkv: int,
    ckv: int,
    bwd_bq: int,
    bwd_bkv: int,
    bwd_ckv: int,
    vmem_mib: int,
    use_segment_ids: bool,
    strictly_causal: bool = False,
    use_dd: bool = True,
    dot_prec: Any = None,
    interpret: bool = False,
):
  """Builds unified group-parallel Pallas callables for arbitrary `(G, M, R, D_qk, D_v, use_dd)`."""
  G, M, R = num_groups, group_heads, rank
  D_qk, D_v = qk_dim, v_dim
  MD_qk, MD_v = M * D_qk, M * D_v
  if D_qk % 8 != 0 or D_v % 8 != 0:
    raise ValueError(f"dc_pallas requires sublane-aligned D_qk ({D_qk}) % 8 == 0 and D_v ({D_v}) % 8 == 0.")
  if bq % 128 != 0 or ckv % 128 != 0 or bwd_bq % 128 != 0 or bwd_ckv % 128 != 0:
    raise ValueError("dc_pallas block sizes must be multiples of 128.")
  if bkv % ckv != 0 or bwd_bkv % bwd_ckv != 0:
    raise ValueError("block_kv must be a multiple of block_kv_compute.")

  M_PAD = _pad8(M)
  W_ACT = (2 * R + (1 if use_dd else 0)) * M
  W_PAD = _pad8(W_ACT)
  W1_ACT = R * M
  W1_PAD = _pad8(W1_ACT)
  num_fwd_sub = bkv // ckv
  num_bwd_sub = bwd_bkv // bwd_ckv
  cparams = pltpu.CompilerParams(
      dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
      vmem_limit_bytes=int(vmem_mib) * 1024 * 1024,
  )

  def _dot(lhs, rhs, dims):
    return lax.dot_general(lhs, rhs, dims, precision=dot_prec, preferred_element_type=F32)

  def _pad_m(x):
    return jnp.pad(x, ((0, M_PAD - M), (0, 0))) if M_PAD > M else x

  def _scores(k_sub, qhat, qw_all, wpre):
    """k_sub:[M,D_qk,ckv], qhat:[M,D_qk,bq], qw_all:[R,MD_qk,bq], wpre:[W_PAD,bq] -> s_tilde, hs_list, k_flat."""
    k_flat = k_sub.reshape(MD_qk, k_sub.shape[-1])
    s_tilde = _dot(k_sub, qhat, (((1,), (1,)), ((0,), (0,))))
    hs = []
    for r in range(R):
      hr = _dot(k_flat, qw_all[r], (((0,), (0,)), ((), ())))
      hs.append(hr)
      w2_r = wpre[(R + r) * M : (R + r + 1) * M]
      s_tilde = s_tilde + w2_r[:, None, :] * hr[None, :, :]
    return s_tilde, hs, k_flat

  def _load_seg_pair(q_seg_ref, k_seg_ref, sub, step_ckv, target_bq):
    if not use_segment_ids:
      return None, None
    q_s = q_seg_ref[:1, :]
    k_slice = k_seg_ref[pl.ds(sub * step_ckv, step_ckv), :]
    rep = target_bq // 128
    k_s = jnp.tile(k_slice, (1, rep)) if interpret else pltpu.repeat(k_slice, rep, axis=1)
    return q_s, k_s

  def _prepare_seg_arrays(seg_ids, b_dim, t_dim):
    if not use_segment_ids:
      return None, None
    q_seg = lax.broadcast_in_dim(seg_ids, (b_dim, 8, t_dim), (0, 2))
    k_seg = lax.broadcast_in_dim(seg_ids, (b_dim, t_dim, 128), (0, 1))
    return q_seg, k_seg

  # 1. Unified Single-Kernel Fused Two-Pass Forward (grid: B, G, nq, 2*nkv)
  def _fwd_fused_obar_kernel(
      k_idx_ref, v_idx_ref, mode_ref,
      q_ref, k_ref, v_ref, wpre_ref, w1post_ref, q_seg_ref, k_seg_ref,
      obar_ref, gr_ref, lse_ref,
      m_s_ref, l_s_ref, obar_s_ref, gr_s_ref, qw_s_ref, *opt_qhat_refs,
  ):
    qhat_s_ref = opt_qhat_refs[0] if use_dd else None
    q_idx, step_idx = pl.program_id(2), pl.program_id(3)
    width = mode_ref.shape[1]

    @pl.when(step_idx == 0)
    def _init():
      m_s_ref[...] = jnp.full_like(m_s_ref, DEFAULT_MASK_VALUE)
      l_s_ref[...] = jnp.zeros_like(l_s_ref)
      obar_s_ref[...] = jnp.zeros_like(obar_s_ref)
      gr_s_ref[...] = jnp.zeros_like(gr_s_ref)
      qf = q_ref[...].astype(F32)
      wpre = wpre_ref[...]
      if use_dd:
        qhat_s_ref[...] = (qf * wpre[2 * R * M : (2 * R + 1) * M][:, None, :]).astype(q_ref.dtype)
      qw_list = [
          (qf * wpre[r * M : (r + 1) * M][:, None, :]).reshape(MD_qk, bq).astype(q_ref.dtype)
          for r in range(R)
      ]
      qw_s_ref[...] = jnp.stack(qw_list, axis=0)

    md = mode_ref[q_idx, step_idx]
    kv_idx = k_idx_ref[q_idx, step_idx]

    @pl.when((md == 1) | (md == 2))
    def _pass1():
      wpre = wpre_ref[...]
      qhat = qhat_s_ref[...] if use_dd else q_ref[...]
      qw_all = qw_s_ref[...]

      def sub_p1(sub, _):
        k_sub = k_ref[:, :, pl.ds(sub * ckv, ckv)]
        s_tilde, _, _ = _scores(k_sub, qhat, qw_all, wpre)
        q_s, k_s = _load_seg_pair(q_seg_ref, k_seg_ref, sub, ckv, bq)
        valid = _sub_valid(md, q_idx * bq, kv_idx * bkv + sub * ckv, bq, ckv, q_s, k_s, strictly_causal)
        s_tilde = jnp.where(valid[None, :, :], s_tilde, DEFAULT_MASK_VALUE)
        m_prev = m_s_ref[...][:M, :]
        m_next = jnp.maximum(m_prev, jnp.max(s_tilde, axis=1))
        l_next = jnp.exp(m_prev - m_next) * l_s_ref[...][:M, :] + jnp.sum(
            jnp.exp(s_tilde - m_next[:, None, :]), axis=1
        )
        m_s_ref[...], l_s_ref[...] = _pad_m(m_next), _pad_m(l_next)

      if num_fwd_sub == 1:
        sub_p1(0, None)
      else:
        lax.fori_loop(0, num_fwd_sub, sub_p1, None)

    @pl.when(md >= 3)
    def _pass2():
      wpre, w1post = wpre_ref[...], w1post_ref[...]
      qhat = qhat_s_ref[...] if use_dd else q_ref[...]
      qw_all = qw_s_ref[...]
      mask_mode = jnp.where((md == 3) | (md == 5), 1, 2)

      def sub_p2(sub, _):
        sl = pl.ds(sub * ckv, ckv)
        k_sub, v_sub = k_ref[:, :, sl], v_ref[:, :, sl]
        v_flat = v_sub.reshape(MD_v, ckv)
        s_tilde, _, _ = _scores(k_sub, qhat, qw_all, wpre)
        q_s, k_s = _load_seg_pair(q_seg_ref, k_seg_ref, sub, ckv, bq)
        valid = _sub_valid(mask_mode, q_idx * bq, kv_idx * bkv + sub * ckv, bq, ckv, q_s, k_s, strictly_causal)
        s_masked = jnp.where(valid[None, :, :], s_tilde, DEFAULT_MASK_VALUE)
        if num_fwd_sub == 1:
          m_loc = jnp.max(s_masked, axis=1)
          l_loc = jnp.sum(jnp.exp(s_masked - m_loc[:, None, :]), axis=1)
          m_use = jnp.where(md == 5, m_loc, m_s_ref[...][:M, :])
          l_use = jnp.where(md == 5, l_loc, l_s_ref[...][:M, :])
          m_s_ref[...], l_s_ref[...] = _pad_m(m_use), _pad_m(l_use)
          lse = m_use + jnp.log(l_use)
        else:
          lse = m_s_ref[...][:M, :] + jnp.log(l_s_ref[...][:M, :])
        p = jnp.where(valid[None, :, :], jnp.exp(s_masked - lse[:, None, :]), 0.0)
        obar_s_ref[...] = obar_s_ref[...] + _dot(v_sub, p.astype(v_sub.dtype), (((2,), (1,)), ((0,), (0,))))
        gr_outs = []
        for r in range(R):
          gr = jnp.sum(p * w1post[r * M : (r + 1) * M][:, None, :], axis=0)
          gr_outs.append(_dot(v_flat, gr.astype(v_sub.dtype), (((1,), (0,)), ((), ()))))
        gr_s_ref[...] = gr_s_ref[...] + jnp.stack(gr_outs, axis=0)

      if num_fwd_sub == 1:
        sub_p2(0, None)
      else:
        lax.fori_loop(0, num_fwd_sub, sub_p2, None)

    @pl.when(step_idx == width - 1)
    def _done():
      obar_ref[...] = obar_s_ref[...].astype(obar_ref.dtype)
      gr_ref[...] = gr_s_ref[...].astype(gr_ref.dtype)
      lse_ref[...] = _pad_m(m_s_ref[...][:M, :] + jnp.log(l_s_ref[...][:M, :]))

  def fwd_local(qg, kg, vg, wpre, w1post, seg_ids):
    B, _, _, _, T = qg.shape
    nq, nkv = T // bq, T // bkv
    k_idx_np, v_idx_np, mode_np = _fused_fwd_schedule(T, bq, bkv, num_fwd_sub)
    k_idx_arr, v_idx_arr, mode_arr = jnp.asarray(k_idx_np), jnp.asarray(v_idx_np), jnp.asarray(mode_np)
    q_seg, k_seg = _prepare_seg_arrays(seg_ids, B, T)

    q_spec = pl.BlockSpec((None, None, M, D_qk, bq), lambda b, g, i, s, *_: (b, g, 0, 0, i))
    k_spec = pl.BlockSpec((None, None, M, D_qk, bkv), lambda b, g, i, s, kr, vr, mr: (b, g, 0, 0, kr[i, s]))
    v_spec = pl.BlockSpec((None, None, M, D_v, bkv), lambda b, g, i, s, kr, vr, mr: (b, g, 0, 0, vr[i, s]))
    obar_spec = pl.BlockSpec((None, None, M, D_v, bq), lambda b, g, i, s, *_: (b, g, 0, 0, i))
    w_spec = pl.BlockSpec((None, None, W_PAD, bq), lambda b, g, i, s, *_: (b, g, 0, i))
    w1_spec = pl.BlockSpec((None, None, W1_PAD, bq), lambda b, g, i, s, *_: (b, g, 0, i))
    gr_spec = pl.BlockSpec((None, None, R, MD_v, bq), lambda b, g, i, s, *_: (b, g, 0, 0, i))
    lse_spec = pl.BlockSpec((None, None, M_PAD, bq), lambda b, g, i, s, *_: (b, g, 0, i))
    q_seg_spec = pl.BlockSpec((None, 8, bq), lambda b, g, i, s, *_: (b, 0, i)) if use_segment_ids else None
    k_seg_spec = (
        pl.BlockSpec((None, bkv, 128), lambda b, g, i, s, kr, vr, mr: (b, kr[i, s], 0))
        if use_segment_ids
        else None
    )

    return pl.pallas_call(
        _fwd_fused_obar_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[q_spec, k_spec, v_spec, w_spec, w1_spec, q_seg_spec, k_seg_spec],
            out_specs=[obar_spec, gr_spec, lse_spec],
            scratch_shapes=[
                pltpu.VMEM((M_PAD, bq), F32),
                pltpu.VMEM((M_PAD, bq), F32),
                pltpu.VMEM((M, D_v, bq), F32),
                pltpu.VMEM((R, MD_v, bq), F32),
                pltpu.VMEM((R, MD_qk, bq), qg.dtype),
            ] + ([pltpu.VMEM((M, D_qk, bq), qg.dtype)] if use_dd else []),
            grid=(B, G, nq, 2 * nkv),
        ),
        out_shape=[
            jax.ShapeDtypeStruct((B, G, M, D_v, T), vg.dtype),
            jax.ShapeDtypeStruct((B, G, R, MD_v, T), vg.dtype),
            jax.ShapeDtypeStruct((B, G, M_PAD, T), F32),
        ],
        compiler_params=cparams,
        interpret=interpret,
        name="dc2_flash_fwd_fused",
    )(k_idx_arr, v_idx_arr, mode_arr, qg, kg, vg, wpre, w1post, q_seg, k_seg)

  # 2. Unified Ultra-Lean Backward Pass 1: computes ONLY dw1post (grid: B, G, nq, nkv)
  def _bwd_lean_dw1_kernel(
      kv_idx_ref, run_mask_ref,
      q_ref, k_ref, v_ref, dgr_ref, wpre_ref, lse_ref, q_seg_ref, k_seg_ref,
      dw1_ref, dw1_s_ref, qw_s_ref, *opt_qhat_refs,
  ):
    qhat_s_ref = opt_qhat_refs[0] if use_dd else None
    q_idx, step_idx = pl.program_id(2), pl.program_id(3)
    nkv = run_mask_ref.shape[1]

    @pl.when(step_idx == 0)
    def _init():
      dw1_s_ref[...] = jnp.zeros_like(dw1_s_ref)
      qf = q_ref[...].astype(F32)
      wpre = wpre_ref[...]
      if use_dd:
        qhat_s_ref[...] = (qf * wpre[2 * R * M : (2 * R + 1) * M][:, None, :]).astype(q_ref.dtype)
      qw_list = [
          (qf * wpre[r * M : (r + 1) * M][:, None, :]).reshape(MD_qk, bwd_bq).astype(q_ref.dtype)
          for r in range(R)
      ]
      qw_s_ref[...] = jnp.stack(qw_list, axis=0)

    mode = run_mask_ref[q_idx, step_idx]
    kv_idx = kv_idx_ref[q_idx, step_idx]

    @pl.when(mode > 0)
    def _body():
      wpre, lse, dgr = wpre_ref[...], lse_ref[...][:M, :], dgr_ref[...]
      qhat = qhat_s_ref[...] if use_dd else q_ref[...]
      qw_all = qw_s_ref[...]

      def sub_step(sub, _):
        sl = pl.ds(sub * bwd_ckv, bwd_ckv)
        k_sub, v_sub = k_ref[:, :, sl], v_ref[:, :, sl]
        v_flat = v_sub.reshape(MD_v, bwd_ckv)
        s_tilde, _, _ = _scores(k_sub, qhat, qw_all, wpre)
        q_s, k_s = _load_seg_pair(q_seg_ref, k_seg_ref, sub, bwd_ckv, bwd_bq)
        valid = _sub_valid(mode, q_idx * bwd_bq, kv_idx * bwd_bkv + sub * bwd_ckv, bwd_bq, bwd_ckv, q_s, k_s, strictly_causal)
        s_masked = jnp.where(valid[None, :, :], s_tilde, DEFAULT_MASK_VALUE)
        p = jnp.where(valid[None, :, :], jnp.exp(s_masked - lse[:, None, :]), 0.0)
        dw1_parts = []
        for r in range(R):
          dgr_k = jnp.where(valid, _dot(v_flat, dgr[r], (((0,), (0,)), ((), ()))), 0.0)
          dw1_parts.append(jnp.sum(dgr_k[None, :, :] * p, axis=1))
        dw1_cat = jnp.concatenate(dw1_parts, axis=0)
        if W1_PAD > W1_ACT:
          dw1_cat = jnp.pad(dw1_cat, ((0, W1_PAD - W1_ACT), (0, 0)))
        dw1_s_ref[...] = dw1_s_ref[...] + dw1_cat

      if num_bwd_sub == 1:
        sub_step(0, None)
      else:
        lax.fori_loop(0, num_bwd_sub, sub_step, None)

    @pl.when(step_idx == nkv - 1)
    def _done():
      dw1_ref[...] = dw1_s_ref[...]

  # 3. Unified Fused KV-Major Backward Pass 2 (grid: B, G, nkv, nq)
  def _bwd_fused_kv_kernel(
      q_idx_ref, run_mask_ref,
      q_ref, k_ref, v_ref, dobar_ref, dgr_ref, wpre_ref, w1post_ref, lse_ref, delta_ref, q_seg_ref, k_seg_ref,
      dq_part_ref, dwpre_part_ref, dk_ref, dv_ref,
      dk_s_ref, dv_s_ref, dq_s_ref,
  ):
    kv_idx, step_idx = pl.program_id(2), pl.program_id(3)
    nq = run_mask_ref.shape[1]

    @pl.when(step_idx == 0)
    def _init():
      dk_s_ref[...] = jnp.zeros_like(dk_s_ref)
      dv_s_ref[...] = jnp.zeros_like(dv_s_ref)

    mode = run_mask_ref[kv_idx, step_idx]
    q_idx = q_idx_ref[kv_idx, step_idx]

    @pl.when(mode == 0)
    def _zero():
      dq_part_ref[...] = jnp.zeros_like(dq_part_ref)
      dwpre_part_ref[...] = jnp.zeros_like(dwpre_part_ref)

    @pl.when(mode > 0)
    def _body():
      q, dobar, dgr = q_ref[...], dobar_ref[...], dgr_ref[...]
      qf = q.astype(F32)
      wpre, w1post = wpre_ref[...], w1post_ref[...]
      lse, delta = lse_ref[...][:M, :], delta_ref[...][:M, :]
      qhat = (qf * wpre[2 * R * M : (2 * R + 1) * M][:, None, :]).astype(q.dtype) if use_dd else q
      qw_all = [
          (qf * wpre[r * M : (r + 1) * M][:, None, :]).reshape(MD_qk, bwd_bq).astype(q.dtype)
          for r in range(R)
      ]

      dq_s_ref[...] = jnp.zeros_like(dq_s_ref)
      dwpre_part_ref[...] = jnp.zeros_like(dwpre_part_ref)

      def sub_step(sub, _):
        sl = pl.ds(sub * bwd_ckv, bwd_ckv)
        k_sub, v_sub = k_ref[:, :, sl], v_ref[:, :, sl]
        v_flat = v_sub.reshape(MD_v, bwd_ckv)
        s_tilde, hs, k_flat = _scores(k_sub, qhat, qw_all, wpre)
        q_s, k_s = _load_seg_pair(q_seg_ref, k_seg_ref, sub, bwd_ckv, bwd_bq)
        valid = _sub_valid(mode, q_idx * bwd_bq, kv_idx * bwd_bkv + sub * bwd_ckv, bwd_bq, bwd_ckv, q_s, k_s, strictly_causal)
        s_masked = jnp.where(valid[None, :, :], s_tilde, DEFAULT_MASK_VALUE)
        p = jnp.where(valid[None, :, :], jnp.exp(s_masked - lse[:, None, :]), 0.0)

        dv_step = _dot(dobar, p.astype(dobar.dtype), (((2,), (2,)), ((0,), (0,))))
        for r in range(R):
          gr = jnp.sum(p * w1post[r * M : (r + 1) * M][:, None, :], axis=0)
          dv_step = dv_step + _dot(dgr[r], gr.astype(dgr.dtype), (((1,), (1,)), ((), ()))).reshape(M, D_v, bwd_ckv)
        dv_s_ref[:, :, sl] = dv_s_ref[:, :, sl] + dv_step

        dp = jnp.where(valid[None, :, :], _dot(v_sub, dobar, (((1,), (1,)), ((0,), (0,)))), 0.0)
        for r in range(R):
          dgr_k = jnp.where(valid, _dot(v_flat, dgr[r], (((0,), (0,)), ((), ()))), 0.0)
          dp = dp + w1post[r * M : (r + 1) * M][:, None, :] * dgr_k[None, :, :]
        ds_tilde = p * (dp - delta[:, None, :])

        dk_step = _dot(qhat, ds_tilde.astype(qhat.dtype), (((2,), (2,)), ((0,), (0,))))
        dqhat_sub = _dot(k_sub, ds_tilde.astype(k_sub.dtype), (((2,), (1,)), ((0,), (0,))))
        dq_sub = dqhat_sub * wpre[2 * R * M : (2 * R + 1) * M][:, None, :] if use_dd else dqhat_sub
        dw1_list, dw2_list = [], []
        for r in range(R):
          dw2_list.append(jnp.sum(ds_tilde * hs[r][None, :, :], axis=1))
          dhr = jnp.sum(ds_tilde * wpre[(R + r) * M : (R + r + 1) * M][:, None, :], axis=0)
          dk_step = dk_step + _dot(qw_all[r], dhr.astype(qhat.dtype), (((1,), (1,)), ((), ()))).reshape(M, D_qk, bwd_ckv)
          dqwr = _dot(k_flat, dhr.astype(k_sub.dtype), (((1,), (0,)), ((), ()))).reshape(M, D_qk, bwd_bq)
          dw1_list.append(jnp.sum(dqwr * qf, axis=1))
          dq_sub = dq_sub + dqwr * wpre[r * M : (r + 1) * M][:, None, :]

        dk_s_ref[:, :, sl] = dk_s_ref[:, :, sl] + dk_step
        dq_s_ref[...] = dq_s_ref[...] + dq_sub
        if use_dd:
          ddd = jnp.sum(dqhat_sub * qf, axis=1)
          dwp = jnp.concatenate(dw1_list + dw2_list + [ddd], axis=0)
        else:
          dwp = jnp.concatenate(dw1_list + dw2_list, axis=0)
        if W_PAD > W_ACT:
          dwp = jnp.pad(dwp, ((0, W_PAD - W_ACT), (0, 0)))
        dwpre_part_ref[...] = dwpre_part_ref[...] + dwp

      if num_bwd_sub == 1:
        sub_step(0, None)
      else:
        lax.fori_loop(0, num_bwd_sub, sub_step, None)
      dq_part_ref[...] = dq_s_ref[...].astype(dq_part_ref.dtype)

    @pl.when(step_idx == nq - 1)
    def _done():
      dk_ref[...] = dk_s_ref[...].astype(dk_ref.dtype)
      dv_ref[...] = dv_s_ref[...].astype(dv_ref.dtype)

  def bwd_local(qg, kg, vg, wpre, w1post, obar_g, lse, seg_ids, dobar_g, dgr_g):
    B, _, _, _, T = qg.shape
    nq, nkv = T // bwd_bq, T // bwd_bkv
    kv_idx_np, q_run_mask_np = _q_major_schedule(T, bwd_bq, bwd_bkv)
    q_idx_np, kv_run_mask_np = _kv_major_schedule(T, bwd_bq, bwd_bkv)
    kv_idx_arr, q_run_mask = jnp.asarray(kv_idx_np), jnp.asarray(q_run_mask_np)
    q_idx_arr, kv_run_mask = jnp.asarray(q_idx_np), jnp.asarray(kv_run_mask_np)
    q_seg, k_seg = _prepare_seg_arrays(seg_ids, B, T)

    q_spec = pl.BlockSpec((None, None, M, D_qk, bwd_bq), lambda b, g, i, j, *_: (b, g, 0, 0, i))
    k_spec = pl.BlockSpec((None, None, M, D_qk, bwd_bkv), lambda b, g, i, j, kv_ref, _: (b, g, 0, 0, kv_ref[i, j]))
    v_spec_bwd = pl.BlockSpec((None, None, M, D_v, bwd_bkv), lambda b, g, i, j, kv_ref, _: (b, g, 0, 0, kv_ref[i, j]))
    w_spec = pl.BlockSpec((None, None, W_PAD, bwd_bq), lambda b, g, i, j, *_: (b, g, 0, i))
    w1_spec = pl.BlockSpec((None, None, W1_PAD, bwd_bq), lambda b, g, i, j, *_: (b, g, 0, i))
    gr_spec = pl.BlockSpec((None, None, R, MD_v, bwd_bq), lambda b, g, i, j, *_: (b, g, 0, 0, i))
    lse_spec = pl.BlockSpec((None, None, M_PAD, bwd_bq), lambda b, g, i, j, *_: (b, g, 0, i))
    q_seg_spec = pl.BlockSpec((None, 8, bwd_bq), lambda b, g, i, j, *_: (b, 0, i)) if use_segment_ids else None
    k_seg_spec = (
        pl.BlockSpec((None, bwd_bkv, 128), lambda b, g, i, j, kv_ref, _: (b, kv_ref[i, j], 0))
        if use_segment_ids
        else None
    )

    dw1post = pl.pallas_call(
        _bwd_lean_dw1_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[q_spec, k_spec, v_spec_bwd, gr_spec, w_spec, lse_spec, q_seg_spec, k_seg_spec],
            out_specs=w1_spec,
            scratch_shapes=[
                pltpu.VMEM((W1_PAD, bwd_bq), F32),
                pltpu.VMEM((R, MD_qk, bwd_bq), qg.dtype),
            ] + ([pltpu.VMEM((M, D_qk, bwd_bq), qg.dtype)] if use_dd else []),
            grid=(B, G, nq, nkv),
        ),
        out_shape=jax.ShapeDtypeStruct((B, G, W1_PAD, T), F32),
        compiler_params=cparams,
        interpret=interpret,
        name="dc2_flash_bwd_dw1",
    )(kv_idx_arr, q_run_mask, qg, kg, vg, dgr_g, wpre, lse, q_seg, k_seg)

    delta_act = jnp.sum(obar_g.astype(F32) * dobar_g.astype(F32), axis=3)
    for r in range(R):
      delta_act = delta_act + w1post[:, :, r * M : (r + 1) * M, :] * dw1post[:, :, r * M : (r + 1) * M, :]
    delta = jnp.pad(delta_act, ((0, 0), (0, 0), (0, M_PAD - M), (0, 0))) if M_PAD > M else delta_act

    q_spec_kv = pl.BlockSpec((None, None, M, D_qk, bwd_bq), lambda b, g, j, i, qr, _: (b, g, 0, 0, qr[j, i]))
    obar_spec_kv = pl.BlockSpec((None, None, M, D_v, bwd_bq), lambda b, g, j, i, qr, _: (b, g, 0, 0, qr[j, i]))
    gr_spec_kv = pl.BlockSpec((None, None, R, MD_v, bwd_bq), lambda b, g, j, i, qr, _: (b, g, 0, 0, qr[j, i]))
    k_spec_kv = pl.BlockSpec((None, None, M, D_qk, bwd_bkv), lambda b, g, j, i, *_: (b, g, 0, 0, j))
    v_spec_kv = pl.BlockSpec((None, None, M, D_v, bwd_bkv), lambda b, g, j, i, *_: (b, g, 0, 0, j))
    w_spec_kv = pl.BlockSpec((None, None, W_PAD, bwd_bq), lambda b, g, j, i, qr, _: (b, g, 0, qr[j, i]))
    w1_spec_kv = pl.BlockSpec((None, None, W1_PAD, bwd_bq), lambda b, g, j, i, qr, _: (b, g, 0, qr[j, i]))
    lse_spec_kv = pl.BlockSpec((None, None, M_PAD, bwd_bq), lambda b, g, j, i, qr, _: (b, g, 0, qr[j, i]))
    q_seg_kv = pl.BlockSpec((None, 8, bwd_bq), lambda b, g, j, i, qr, _: (b, 0, qr[j, i])) if use_segment_ids else None
    k_seg_kv = pl.BlockSpec((None, bwd_bkv, 128), lambda b, g, j, i, *_: (b, j, 0)) if use_segment_ids else None

    dq_part, dwpre_part, dkg, dvg = pl.pallas_call(
        _bwd_fused_kv_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                q_spec_kv, k_spec_kv, v_spec_kv, obar_spec_kv, gr_spec_kv,
                w_spec_kv, w1_spec_kv, lse_spec_kv, lse_spec_kv,
                q_seg_kv, k_seg_kv,
            ],
            out_specs=[
                pl.BlockSpec((None, None, None, M, D_qk, bwd_bq), lambda b, g, j, i, *_: (j, b, g, 0, 0, i)),
                pl.BlockSpec((None, None, None, W_PAD, bwd_bq), lambda b, g, j, i, *_: (j, b, g, 0, i)),
                k_spec_kv,
                v_spec_kv,
            ],
            scratch_shapes=[
                pltpu.VMEM((M, D_qk, bwd_bkv), F32),
                pltpu.VMEM((M, D_v, bwd_bkv), F32),
                pltpu.VMEM((M, D_qk, bwd_bq), F32),
            ],
            grid=(B, G, nkv, nq),
        ),
        out_shape=[
            jax.ShapeDtypeStruct((nkv, B, G, M, D_qk, T), qg.dtype),
            jax.ShapeDtypeStruct((nkv, B, G, W_PAD, T), F32),
            jax.ShapeDtypeStruct((B, G, M, D_qk, T), kg.dtype),
            jax.ShapeDtypeStruct((B, G, M, D_v, T), vg.dtype),
        ],
        compiler_params=cparams,
        interpret=interpret,
        name="dc2_flash_bwd_fused_kv",
    )(q_idx_arr, kv_run_mask, qg, kg, vg, dobar_g, dgr_g, wpre, w1post, lse, delta, q_seg, k_seg)
    dqg = jnp.sum(dq_part.astype(F32), axis=0).astype(qg.dtype)
    dwpre = jnp.sum(dwpre_part, axis=0)
    return dqg, dkg, dvg, dwpre, dw1post

  return fwd_local, bwd_local


def dc2_flash_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    pre_q_dw_args: tuple[jax.Array, jax.Array, Optional[jax.Array]],
    post_q_dw_args: tuple[jax.Array, jax.Array, Optional[jax.Array]],
    decoder_segment_ids: Optional[jax.Array] = None,
    config: Any = None,
    mesh: Optional[jax.sharding.Mesh] = None,
    dot_prec: Any = None,
    strictly_causal: bool = False,
    residual_checkpoint_name: Optional[str] = None,
    interpret: bool = False,
) -> jax.Array:
  """Entry point for Unified Two-Pass Global Flash-DCMHA on `query/key [B,T,H,D_qk]`, `value [B,T,H,D_v]`."""
  if query.shape[:3] != key.shape[:3] or query.shape[:3] != value.shape[:3] or query.shape[3] != key.shape[3]:
    raise ValueError(
        f"dc2_flash_attention shape mismatch: query={query.shape}, key={key.shape}, value={value.shape}"
    )
  bsz, seq_len, num_heads, qk_dim_orig = query.shape
  v_dim_orig = value.shape[3]
  if dot_prec is None and getattr(config, "matmul_precision", "") == "highest":
    dot_prec = lax.Precision.HIGHEST

  num_groups = int(pre_q_dw_args[0].shape[2])
  rank = int(pre_q_dw_args[0].shape[3])
  if num_heads % num_groups != 0:
    raise ValueError(f"num_heads ({num_heads}) must be divisible by dc_num_groups ({num_groups}).")
  group_heads = num_heads // num_groups

  qk_dim_pad = _pad8(qk_dim_orig)
  v_dim_pad = _pad8(v_dim_orig)

  if num_groups > 1:
    bq = min(int(getattr(config, "dc_grouped_block_q", 1024)), seq_len)
    bkv = min(int(getattr(config, "dc_grouped_block_kv", 1024)), seq_len)
    ckv = min(int(getattr(config, "dc_grouped_block_kv_compute", 512)), bkv)
    bwd_cap = 512 if group_heads * qk_dim_pad > 512 else 1024
    bwd_ckv_cap = 256 if group_heads * qk_dim_pad > 512 else 512
    bwd_bq = min(int(getattr(config, "dc_grouped_bwd_block_q", bwd_cap)), bwd_cap, seq_len)
    bwd_bkv = min(int(getattr(config, "dc_grouped_bwd_block_kv", bwd_cap)), bwd_cap, seq_len)
    bwd_ckv = min(int(getattr(config, "dc_grouped_bwd_block_kv_compute", bwd_ckv_cap)), bwd_ckv_cap, bwd_bkv)
  else:
    bq = min(int(getattr(config, "dc_block_q", 512)), seq_len)
    bkv = min(int(getattr(config, "dc_block_kv", 512)), seq_len)
    ckv = min(int(getattr(config, "dc_block_kv_compute", 256)), bkv)
    ungrouped_bwd_bq_cap = 256 if group_heads * max(qk_dim_pad, v_dim_pad) > 1024 else 512
    bwd_bq = min(int(getattr(config, "dc_bwd_block_q", ungrouped_bwd_bq_cap)), ungrouped_bwd_bq_cap, seq_len)
    bwd_bkv = min(int(getattr(config, "dc_bwd_block_kv", 512)), seq_len)
    bwd_ckv = min(int(getattr(config, "dc_bwd_block_kv_compute", 256)), bwd_bkv)

  vmem_mib = int(getattr(config, "dc_vmem_mib", 96))
  residual_name = (
      residual_checkpoint_name
      if residual_checkpoint_name is not None
      else (getattr(config, "bam_splash_residual_name", None) or None)
  )

  is_tpu_target = (
      jax.default_backend() == "tpu"
      or (mesh is not None and getattr(mesh.devices.flat[0], "platform", "") == "tpu")
      or bool(getattr(config, "compile_topology", ""))
  )
  can_use_tpu_pallas = (
      (is_tpu_target or interpret)
      and seq_len >= 128
      and seq_len % bq == 0
      and seq_len % bkv == 0
      and seq_len % bwd_bq == 0
      and seq_len % bwd_bkv == 0
  )
  if not can_use_tpu_pallas:
    return _reference_dc2_attention(
        query, key, value, pre_q_dw_args, post_q_dw_args,
        seg_ids=decoder_segment_ids, dot_prec=dot_prec, strictly_causal=strictly_causal,
    )

  use_dd = pre_q_dw_args[2] is not None
  if use_dd != (post_q_dw_args[2] is not None):
    raise ValueError("pre_q_dw_args[2] (pre_dd) and post_q_dw_args[2] (post_dd) must both be provided or both None.")

  # Match `strict_causal_splash`'s leading `transpose(0, 2, 1, 3)` (`[B,T,H,D] -> [B,H,T,D]`) so XLA
  # algebraically cancels `loom_pallas.read`'s trailing `transpose(0, 2, 1, 3)`, leaving a single
  # `SEQ_MINOR` `(T <-> D)` transpose + major-row pad into `[B, G, M, D_pad, T]`.
  q_nh, k_nh, v_nh = (jnp.transpose(x, (0, 2, 1, 3)) for x in (query, key, value))
  qg_in = q_nh.reshape(bsz, num_groups, group_heads, seq_len, qk_dim_orig).transpose(0, 1, 2, 4, 3)
  kg_in = k_nh.reshape(bsz, num_groups, group_heads, seq_len, qk_dim_orig).transpose(0, 1, 2, 4, 3)
  vg_in = v_nh.reshape(bsz, num_groups, group_heads, seq_len, v_dim_orig).transpose(0, 1, 2, 4, 3)
  if qk_dim_pad > qk_dim_orig:
    pad_qk = ((0, 0), (0, 0), (0, 0), (0, qk_dim_pad - qk_dim_orig), (0, 0))
    qg_in = jnp.pad(qg_in, pad_qk)
    kg_in = jnp.pad(kg_in, pad_qk)
  if v_dim_pad > v_dim_orig:
    vg_in = jnp.pad(vg_in, ((0, 0), (0, 0), (0, 0), (0, v_dim_pad - v_dim_orig), (0, 0)))

  fwd_local, bwd_local = _make_tpu_dc2_kernels(
      num_groups=num_groups,
      group_heads=group_heads,
      rank=rank,
      qk_dim=qk_dim_pad,
      v_dim=v_dim_pad,
      bq=bq,
      bkv=bkv,
      ckv=ckv,
      bwd_bq=bwd_bq,
      bwd_bkv=bwd_bkv,
      bwd_ckv=bwd_ckv,
      vmem_mib=vmem_mib,
      use_segment_ids=decoder_segment_ids is not None,
      strictly_causal=strictly_causal,
      use_dd=use_dd,
      dot_prec=dot_prec,
      interpret=interpret,
  )

  wpre = pack_dc2_pre_weights(*pre_q_dw_args)
  post_qw1, post_qw2, post_qdd = post_q_dw_args
  w1post = pack_dc2_w1post(post_qw1)

  if mesh is None:
    def _run_fwd_sharded(qg, kg, vg, wp, w1p, seg):
      return fwd_local(qg, kg, vg, wp, w1p, seg)
    def _run_bwd_sharded(qg, kg, vg, wp, w1p, obar_g, lse, seg, dobar_g, dgr_g):
      return bwd_local(qg, kg, vg, wp, w1p, obar_g, lse, seg, dobar_g, dgr_g)
  else:
    q_g_spec = nn.logical_to_mesh_axes(("activation_kv_batch", None, None, None, None))
    gr_spec = nn.logical_to_mesh_axes(("activation_kv_batch", None, None, None, None))
    w_spec = nn.logical_to_mesh_axes(("activation_batch", None, None, None))
    lse_spec = nn.logical_to_mesh_axes(("activation_batch", None, None, None))
    seg_spec = nn.logical_to_mesh_axes(("activation_batch", None)) if decoder_segment_ids is not None else None

    _run_fwd_sharded = shard_map(
        fwd_local,
        mesh=mesh,
        in_specs=(q_g_spec, q_g_spec, q_g_spec, w_spec, w_spec, seg_spec),
        out_specs=(q_g_spec, gr_spec, lse_spec),
        check_rep=False,
    )
    _run_bwd_sharded = shard_map(
        bwd_local,
        mesh=mesh,
        in_specs=(q_g_spec, q_g_spec, q_g_spec, w_spec, w_spec, q_g_spec, lse_spec, seg_spec, q_g_spec, gr_spec),
        out_specs=(q_g_spec, q_g_spec, q_g_spec, w_spec, w_spec),
        check_rep=False,
    )

  @jax.custom_vjp
  def _sharded_core(qg, kg, vg, wp, w1p, seg):
    obar_g, gr_g, _ = _run_fwd_sharded(qg, kg, vg, wp, w1p, seg)
    return obar_g, gr_g

  def _sharded_fwd_vjp(qg, kg, vg, wp, w1p, seg):
    obar_g, gr_g, lse = _run_fwd_sharded(qg, kg, vg, wp, w1p, seg)
    if residual_name is not None:
      obar_g = ad_checkpoint.checkpoint_name(obar_g, name=residual_name)
      gr_g = ad_checkpoint.checkpoint_name(gr_g, name=residual_name)
      lse = ad_checkpoint.checkpoint_name(lse, name=residual_name)
    return (obar_g, gr_g), (qg, kg, vg, wp, w1p, obar_g, lse, seg)

  def _sharded_bwd_vjp(res, cts):
    qg, kg, vg, wp, w1p, obar_g, lse, seg = res
    dobar_g, dgr_g = cts
    dqg, dkg, dvg, dwp, dw1p = _run_bwd_sharded(qg, kg, vg, wp, w1p, obar_g, lse, seg, dobar_g, dgr_g)
    return dqg, dkg, dvg, dwp, dw1p, None

  _sharded_core.defvjp(_sharded_fwd_vjp, _sharded_bwd_vjp)

  obar_g, gr_g = _sharded_core(qg_in, kg_in, vg_in, wpre, w1post, decoder_segment_ids)
  # Combine `(O_bar, G_r)` and slice `:v_dim_orig` in `SEQ_MINOR` (`[B, G, ..., T]`) BEFORE transposing,
  # avoiding two full FP32 `[B, T, H, D_v_pad]` layout transposes in forward and backward.
  obar_v = (obar_g[:, :, :, :v_dim_orig, :] if v_dim_pad > v_dim_orig else obar_g).astype(F32)
  gr_v = gr_g.reshape(bsz, num_groups, rank, group_heads, v_dim_pad, seq_len)
  gr_v = (gr_v[:, :, :, :, :v_dim_orig, :] if v_dim_pad > v_dim_orig else gr_v).astype(F32)
  w2_sm = post_qw2.astype(F32).transpose(0, 2, 3, 4, 1)[:, :, :, :, None, :]  # [B, G, R, M, 1, T]
  if post_qdd is not None:
    dd_sm = (1.0 + post_qdd.astype(F32)).transpose(0, 2, 3, 1)[:, :, :, None, :]  # [B, G, M, 1, T]
    diag_sm = obar_v * dd_sm
  else:
    diag_sm = obar_v
  out_sm = (diag_sm + jnp.sum(gr_v * w2_sm, axis=2)).reshape(bsz, num_heads, v_dim_orig, seq_len).astype(value.dtype)
  return jnp.transpose(out_sm.transpose(0, 1, 3, 2), (0, 2, 1, 3))


# ==============================================================================
# Single-Pass Online-Softmax Flash Pre-Compose (`pre_dc_flash_attention`)
# ==============================================================================


def pack_pre_dc_weights(w_pre: jax.Array) -> jax.Array:
  """Packs `w_pre [B, T, G, M_out, M_in]` with 8-sublane-padded `M_out` into `[B, G, M_in * M_PAD, T]` FP32."""
  b, t, g, m_out, m_in = w_pre.shape
  if m_out != m_in:
    raise ValueError(f"pack_pre_dc_weights expects square group matrices, got {w_pre.shape}")
  m_pad = _pad8(m_out)
  w = w_pre.astype(F32).transpose(0, 2, 4, 3, 1)  # [B, G, M_in, M_out, T]
  if m_pad > m_out:
    w = jnp.pad(w, ((0, 0), (0, 0), (0, 0), (0, m_pad - m_out), (0, 0)))
  return w.reshape(b, g, m_in * m_pad, t)


@functools.lru_cache(maxsize=32)
def _compact_q_major_schedule(seq_len: int, b_q: int, b_kv: int, strictly_causal: bool = False):
  """Compact 1D causal `(q_idx, kv_idx, mode, is_first, is_last)` worklist skipping upper-triangular tiles."""
  nq, nkv = seq_len // b_q, seq_len // b_kv
  rows = []
  for i in range(nq):
    q_start, q_end = i * b_q, (i + 1) * b_q - 1
    active = []
    for j in range(nkv):
      k_start, k_end = j * b_kv, (j + 1) * b_kv - 1
      has_valid = (k_start < q_end) if strictly_causal else (k_start <= q_end)
      if has_valid or j == 0:
        full_unmasked = (k_end < q_start) if strictly_causal else (k_end <= q_start)
        active.append((j, 2 if full_unmasked else 1))
    for idx, (j, md) in enumerate(active):
      rows.append((i, j, md, int(idx == 0), int(idx == len(active) - 1)))
  return np.asarray(rows, dtype=np.int32).T  # [5, num_active]


def _reference_pre_dc_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    w_pre: jax.Array,
    seg_ids: Optional[jax.Array] = None,
    dot_prec: Any = None,
    strictly_causal: bool = False,
) -> jax.Array:
  """Exact chunked pure-JAX reference for single-pass within-group `M x M` score pre-composition."""
  b, t, h, d_qk = q.shape
  d_v = v.shape[-1]
  g, m = w_pre.shape[2], w_pre.shape[3]
  qg = q.reshape(b, t, g, m, d_qk).astype(F32)
  kg = k.reshape(b, t, g, m, d_qk).astype(F32)
  vg = v.reshape(b, t, g, m, d_v)

  cs = min(256, t)
  outs = []
  for q0 in range(0, t, cs):
    q1 = min(q0 + cs, t)
    s_end = (q1 - 1) if strictly_causal else q1
    if s_end <= 0:
      outs.append(jnp.zeros((b, q1 - q0, g, m, d_v), dtype=v.dtype))
      continue
    s_chunk = jnp.einsum(
        "bcgmd,bkgmd->bgmck", qg[:, q0:q1], kg[:, :s_end], precision=dot_prec, preferred_element_type=F32
    )
    s_tilde = jnp.einsum(
        "bgmck,bcghm->bghck", s_chunk, w_pre[:, q0:q1].astype(F32), precision=dot_prec, preferred_element_type=F32
    )
    q_idx = jnp.arange(q0, q1)[:, None]
    k_idx = jnp.arange(0, s_end)[None, :]
    causal_ok = (k_idx < q_idx) if strictly_causal else (k_idx <= q_idx)
    valid = causal_ok[None, None, None, :, :]
    if seg_ids is not None:
      seg_match = (seg_ids[:, q0:q1, None] == seg_ids[:, None, :s_end])[:, None, None, :, :]
      valid = valid & seg_match
    p = jax.nn.softmax(jnp.where(valid, s_tilde, DEFAULT_MASK_VALUE), axis=-1)
    p = jnp.where(valid, p, 0.0).astype(v.dtype)
    o_chunk = jnp.einsum("bghck,bkghd->bcghd", p, vg[:, :s_end], precision=dot_prec, preferred_element_type=F32)
    outs.append(o_chunk.astype(v.dtype))
  return jnp.concatenate(outs, axis=1).reshape(b, t, h, d_v).astype(v.dtype)


@functools.lru_cache(maxsize=32)
def _make_tpu_pre_dc_kernels(
    num_groups: int,
    group_heads: int,
    qk_dim: int,
    v_dim: int,
    bq: int,
    bkv: int,
    ckv: int,
    bwd_bq: int,
    bwd_bkv: int,
    bwd_ckv: int,
    vmem_mib: int,
    use_segment_ids: bool,
    strictly_causal: bool = False,
    dot_prec: Any = None,
    interpret: bool = False,
):
  """Builds `HEAD_DIM_MINOR` `[B, G, M, T, D]` compact-causal forward & KV-major backward Pallas kernels."""
  G, M = num_groups, group_heads
  D_qk, D_v = qk_dim, v_dim
  if bq % 128 != 0 or ckv % 128 != 0 or bwd_bq % 128 != 0 or bwd_ckv % 128 != 0:
    raise ValueError("pre_dc_pallas block sizes must be multiples of 128.")
  if bkv % ckv != 0 or bwd_bkv % bwd_ckv != 0:
    raise ValueError("block_kv must be a multiple of block_kv_compute.")

  M_PAD = _pad8(M)
  W_PAD = M * M_PAD
  D_qk_pad = _pad8(D_qk)
  D_v_pad = _pad8(D_v)
  num_fwd_sub = bkv // ckv
  num_bwd_sub = bwd_bkv // bwd_ckv
  fwd_cparams = pltpu.CompilerParams(
      dimension_semantics=("parallel", "parallel", "arbitrary"),
      vmem_limit_bytes=int(vmem_mib) * 1024 * 1024,
  )
  bwd_cparams = pltpu.CompilerParams(
      dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
      vmem_limit_bytes=int(vmem_mib) * 1024 * 1024,
  )

  def _dot(lhs, rhs, dims):
    return lax.dot_general(lhs, rhs, dims, precision=dot_prec, preferred_element_type=F32)

  def _pad_m(x):
    return jnp.pad(x, ((0, M_PAD - M), (0, 0))) if M_PAD > M else x

  def _hdm_to_sm(ref_or_arr, d_orig: int, d_pad: int, sl=None):
    """Load `[M, T_blk, D]` (`HEAD_DIM_MINOR`) and XLU-transpose to dense `[M, D_pad, T_blk]` (`SEQ_MINOR`)."""
    d_lanes = ((d_pad + 127) // 128) * 128
    parts = []
    for m in range(M):
      xm = ref_or_arr[m] if sl is None else ref_or_arr[m, sl, :]
      if d_lanes > d_orig:
        xm = jnp.pad(xm, ((0, 0), (0, d_lanes - d_orig)))
      xt = xm.T
      parts.append(xt[:d_pad] if d_lanes > d_pad else xt)
    return jnp.stack(parts, axis=0)

  def _sm_to_hdm_store(src_mdt, dst_ref, d_orig: int, d_pad: int):
    """XLU-transpose dense `[M, D_pad, T_blk]` (`SEQ_MINOR`) into `[M, T_blk, D]` (`HEAD_DIM_MINOR`) VMEM ref."""
    d_lanes = ((d_pad + 127) // 128) * 128
    for m in range(M):
      xm = src_mdt[m]
      if d_lanes > d_pad:
        xm = jnp.pad(xm, ((0, d_lanes - d_pad), (0, 0)))
      xt = xm.T
      dst_ref[m] = (xt[:, :d_orig] if d_lanes > d_orig else xt).astype(dst_ref.dtype)

  def _mix_scores(s_raw, wpre):
    s_pad = lax.slice_in_dim(wpre, 0, M_PAD, axis=0)[:, None, :] * lax.slice_in_dim(s_raw, 0, 1, axis=0)
    for m in range(1, M):
      w_col = lax.slice_in_dim(wpre, m * M_PAD, (m + 1) * M_PAD, axis=0)
      s_m = lax.slice_in_dim(s_raw, m, m + 1, axis=0)
      s_pad = s_pad + w_col[:, None, :] * s_m
    return lax.slice_in_dim(s_pad, 0, M, axis=0) if M_PAD > M else s_pad

  def _load_seg_pair(q_seg_ref, k_seg_ref, sub, step_ckv, target_bq):
    if not use_segment_ids:
      return None, None
    q_s = q_seg_ref[:1, :]
    k_slice = k_seg_ref[...] if step_ckv == k_seg_ref.shape[0] else k_seg_ref[pl.ds(sub * step_ckv, step_ckv), :]
    rep = target_bq // 128
    k_s = jnp.tile(k_slice, (1, rep)) if interpret else pltpu.repeat(k_slice, rep, axis=1)
    return q_s, k_s

  def _prepare_seg_arrays(seg_ids, b_dim, t_dim):
    if not use_segment_ids:
      return None, None
    q_seg = lax.broadcast_in_dim(seg_ids, (b_dim, 8, t_dim), (0, 2))
    k_seg = lax.broadcast_in_dim(seg_ids, (b_dim, t_dim, 128), (0, 1))
    return q_seg, k_seg

  # 1. Single-Pass Compact-Causal Batched Online-Softmax Forward (grid: B, G, num_active)
  def _fwd_pre_kernel(
      sched_ref,
      q_ref, k_ref, v_ref, wpre_ref, q_seg_ref, k_seg_ref,
      o_ref, lse_ref,
      m_s_ref, l_s_ref, o_s_ref,
  ):
    step = pl.program_id(2)
    q_idx = sched_ref[0, step]
    kv_idx = sched_ref[1, step]
    md = sched_ref[2, step]
    is_first = sched_ref[3, step]
    is_last = sched_ref[4, step]

    @pl.when(is_first == 1)
    def _init():
      m_s_ref[...] = jnp.full_like(m_s_ref, DEFAULT_MASK_VALUE)
      l_s_ref[...] = jnp.zeros_like(l_s_ref)
      o_s_ref[...] = jnp.zeros_like(o_s_ref)

    q = q_ref[...]
    wpre = wpre_ref[...]
    q_end_excl = (q_idx + 1) * bq - (1 if strictly_causal else 0)

    def fwd_sub_step(sub, _):
      k_start = kv_idx * bkv + sub * ckv

      @pl.when(k_start <= q_end_excl)
      def _run_sub():
        if num_fwd_sub == 1:
          k_sub, v_sub = k_ref[...], v_ref[...]
        else:
          sl = pl.ds(sub * ckv, ckv)
          k_sub, v_sub = k_ref[:, sl, :], v_ref[:, sl, :]

        s_raw = _dot(k_sub, q, (((2,), (2,)), ((0,), (0,))))
        s_tilde = _mix_scores(s_raw, wpre)
        q_s, k_s = _load_seg_pair(q_seg_ref, k_seg_ref, sub, ckv, bq)
        valid = _sub_valid(md, q_idx * bq, k_start, bq, ckv, q_s, k_s, strictly_causal)
        s_masked = jnp.where(valid[None, :, :], s_tilde, DEFAULT_MASK_VALUE)

        m_prev = m_s_ref[...][:M, :]
        m_next = jnp.maximum(m_prev, jnp.max(s_masked, axis=1))
        alpha = jnp.where(m_prev > DEFAULT_MASK_VALUE, jnp.exp(m_prev - m_next), 0.0)
        p_sub = jnp.where(valid[None, :, :], jnp.exp(s_masked - m_next[:, None, :]), 0.0)
        l_next = alpha * l_s_ref[...][:M, :] + jnp.sum(p_sub, axis=1)
        v_pad = jnp.pad(v_sub, ((0, 0), (0, 0), (0, D_v_pad - D_v))) if D_v_pad > D_v else v_sub
        o_step = _dot(v_pad, p_sub.astype(v_sub.dtype), (((1,), (1,)), ((0,), (0,))))
        o_s_ref[...] = o_s_ref[...] * alpha[:, None, :] + o_step
        m_s_ref[...], l_s_ref[...] = _pad_m(m_next), _pad_m(l_next)

    if num_fwd_sub == 1:
      fwd_sub_step(0, None)
    else:
      lax.fori_loop(0, num_fwd_sub, fwd_sub_step, None)

    @pl.when(is_last == 1)
    def _done():
      l_fin = l_s_ref[...][:M, :]
      m_fin = m_s_ref[...][:M, :]
      has_valid = l_fin > 0.0
      safe_l = jnp.where(has_valid, l_fin, 1.0)
      inv_l = jnp.where(has_valid, 1.0 / safe_l, 0.0)
      _sm_to_hdm_store(o_s_ref[...] * inv_l[:, None, :], o_ref, D_v, D_v_pad)
      lse_fin = jnp.where(has_valid, m_fin + jnp.log(safe_l), DEFAULT_MASK_VALUE)
      lse_ref[...] = _pad_m(lse_fin)

  def fwd_local(qg, kg, vg, wpre, seg_ids):
    B, _, _, T, _ = qg.shape
    sched_np = _compact_q_major_schedule(T, bq, bkv, strictly_causal)
    num_active = int(sched_np.shape[1])
    sched_arr = jnp.asarray(sched_np)
    q_seg, k_seg = _prepare_seg_arrays(seg_ids, B, T)

    q_spec = pl.BlockSpec((None, None, M, bq, D_qk), lambda b, g, s, sr: (b, g, 0, sr[0, s], 0))
    k_spec = pl.BlockSpec((None, None, M, bkv, D_qk), lambda b, g, s, sr: (b, g, 0, sr[1, s], 0))
    v_spec = pl.BlockSpec((None, None, M, bkv, D_v), lambda b, g, s, sr: (b, g, 0, sr[1, s], 0))
    o_spec = pl.BlockSpec((None, None, M, bq, D_v), lambda b, g, s, sr: (b, g, 0, sr[0, s], 0))
    w_spec = pl.BlockSpec((None, None, W_PAD, bq), lambda b, g, s, sr: (b, g, 0, sr[0, s]))
    lse_spec = pl.BlockSpec((None, None, M_PAD, bq), lambda b, g, s, sr: (b, g, 0, sr[0, s]))
    q_seg_spec = pl.BlockSpec((None, 8, bq), lambda b, g, s, sr: (b, 0, sr[0, s])) if use_segment_ids else None
    k_seg_spec = pl.BlockSpec((None, bkv, 128), lambda b, g, s, sr: (b, sr[1, s], 0)) if use_segment_ids else None

    return pl.pallas_call(
        _fwd_pre_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[q_spec, k_spec, v_spec, w_spec, q_seg_spec, k_seg_spec],
            out_specs=[o_spec, lse_spec],
            scratch_shapes=[
                pltpu.VMEM((M_PAD, bq), F32),
                pltpu.VMEM((M_PAD, bq), F32),
                pltpu.VMEM((M, D_v_pad, bq), F32),
            ],
            grid=(B, G, num_active),
        ),
        out_shape=[
            jax.ShapeDtypeStruct((B, G, M, T, D_v), vg.dtype),
            jax.ShapeDtypeStruct((B, G, M_PAD, T), F32),
        ],
        compiler_params=fwd_cparams,
        interpret=interpret,
        name="pre_dc_flash_fwd",
    )(sched_arr, qg, kg, vg, wpre, q_seg, k_seg)

  # 2. Single-Pass Batched KV-Major Backward (grid: B, G, nkv, nq)
  def _bwd_pre_kv_kernel(
      q_idx_ref, run_mask_ref,
      q_ref, k_ref, v_ref, do_ref, wpre_ref, wpre_t_ref, lse_ref, delta_ref, q_seg_ref, k_seg_ref,
      dq_part_ref, dwpre_part_ref, dk_ref, dv_ref,
      dk_s_ref, dv_s_ref, dq_s_ref, dw_s_ref,
  ):
    kv_idx, step_idx = pl.program_id(2), pl.program_id(3)
    nq = run_mask_ref.shape[1]

    @pl.when(step_idx == 0)
    def _init():
      dk_s_ref[...] = jnp.zeros_like(dk_s_ref)
      dv_s_ref[...] = jnp.zeros_like(dv_s_ref)

    mode = run_mask_ref[kv_idx, step_idx]
    q_idx = q_idx_ref[kv_idx, step_idx]

    @pl.when(mode == 0)
    def _zero():
      dq_part_ref[...] = jnp.zeros_like(dq_part_ref)
      dwpre_part_ref[...] = jnp.zeros_like(dwpre_part_ref)

    @pl.when(mode > 0)
    def _body():
      q_sm = _hdm_to_sm(q_ref, D_qk, D_qk_pad)
      do_sm = _hdm_to_sm(do_ref, D_v, D_v_pad)
      wpre, wpre_t = wpre_ref[...], wpre_t_ref[...]
      lse, delta = lse_ref[...][:M, :], delta_ref[...][:M, :]
      dq_s_ref[...] = jnp.zeros_like(dq_s_ref)
      dw_s_ref[...] = jnp.zeros_like(dw_s_ref)
      q_end_excl = (q_idx + 1) * bwd_bq - (1 if strictly_causal else 0)

      def bwd_sub_step(sub, _):
        k_start = kv_idx * bwd_bkv + sub * bwd_ckv

        @pl.when(k_start <= q_end_excl)
        def _run_bwd_sub():
          sl_hdm = None if num_bwd_sub == 1 else pl.ds(sub * bwd_ckv, bwd_ckv)
          sl_sm = pl.ds(sub * bwd_ckv, bwd_ckv)
          k_sm = _hdm_to_sm(k_ref, D_qk, D_qk_pad, sl=sl_hdm)
          v_sm = _hdm_to_sm(v_ref, D_v, D_v_pad, sl=sl_hdm)

          s_raw = _dot(k_sm, q_sm, (((1,), (1,)), ((0,), (0,))))
          s_tilde = _mix_scores(s_raw, wpre)
          q_s, k_s = _load_seg_pair(q_seg_ref, k_seg_ref, sub, bwd_ckv, bwd_bq)
          valid = _sub_valid(mode, q_idx * bwd_bq, k_start, bwd_bq, bwd_ckv, q_s, k_s, strictly_causal)
          s_masked = jnp.where(valid[None, :, :], s_tilde, DEFAULT_MASK_VALUE)
          p = jnp.where(valid[None, :, :], jnp.exp(s_masked - lse[:, None, :]), 0.0)

          dv_step = _dot(do_sm, p.astype(do_sm.dtype), (((2,), (2,)), ((0,), (0,))))
          dv_s_ref[:, :, sl_sm] = dv_s_ref[:, :, sl_sm] + dv_step

          dp = jnp.where(valid[None, :, :], _dot(v_sm, do_sm, (((1,), (1,)), ((0,), (0,)))), 0.0)
          ds_tilde = p * (dp - delta[:, None, :])

          ds_raw = _mix_scores(ds_tilde, wpre_t)
          ds_tilde_pad = jnp.pad(ds_tilde, ((0, M_PAD - M), (0, 0), (0, 0))) if M_PAD > M else ds_tilde
          dw_parts = [
              jnp.sum(ds_tilde_pad * lax.slice_in_dim(s_raw, m, m + 1, axis=0), axis=1)
              for m in range(M)
          ]
          dw_s_ref[...] = dw_s_ref[...] + jnp.concatenate(dw_parts, axis=0)

          dk_step = _dot(q_sm, ds_raw.astype(q_sm.dtype), (((2,), (2,)), ((0,), (0,))))
          dq_sub = _dot(k_sm, ds_raw.astype(k_sm.dtype), (((2,), (1,)), ((0,), (0,))))
          dk_s_ref[:, :, sl_sm] = dk_s_ref[:, :, sl_sm] + dk_step
          dq_s_ref[...] = dq_s_ref[...] + dq_sub

      if num_bwd_sub == 1:
        bwd_sub_step(0, None)
      else:
        lax.fori_loop(0, num_bwd_sub, bwd_sub_step, None)
      _sm_to_hdm_store(dq_s_ref[...], dq_part_ref, D_qk, D_qk_pad)
      dwpre_part_ref[...] = dw_s_ref[...]

    @pl.when(step_idx == nq - 1)
    def _done():
      _sm_to_hdm_store(dk_s_ref[...], dk_ref, D_qk, D_qk_pad)
      _sm_to_hdm_store(dv_s_ref[...], dv_ref, D_v, D_v_pad)

  def bwd_local(qg, kg, vg, wpre, wpre_t, o_g, lse, seg_ids, do_g):
    B, _, _, T, _ = qg.shape
    nq, nkv = T // bwd_bq, T // bwd_bkv
    q_idx_np, kv_run_mask_np = _kv_major_schedule(T, bwd_bq, bwd_bkv)
    q_idx_arr, kv_run_mask = jnp.asarray(q_idx_np), jnp.asarray(kv_run_mask_np)
    q_seg, k_seg = _prepare_seg_arrays(seg_ids, B, T)

    delta_act = jnp.sum(o_g.astype(F32) * do_g.astype(F32), axis=4)
    delta = jnp.pad(delta_act, ((0, 0), (0, 0), (0, M_PAD - M), (0, 0))) if M_PAD > M else delta_act

    q_spec_kv = pl.BlockSpec((None, None, M, bwd_bq, D_qk), lambda b, g, j, i, qr, _: (b, g, 0, qr[j, i], 0))
    o_spec_kv = pl.BlockSpec((None, None, M, bwd_bq, D_v), lambda b, g, j, i, qr, _: (b, g, 0, qr[j, i], 0))
    k_spec_kv = pl.BlockSpec((None, None, M, bwd_bkv, D_qk), lambda b, g, j, i, *_: (b, g, 0, j, 0))
    v_spec_kv = pl.BlockSpec((None, None, M, bwd_bkv, D_v), lambda b, g, j, i, *_: (b, g, 0, j, 0))
    w_spec_kv = pl.BlockSpec((None, None, W_PAD, bwd_bq), lambda b, g, j, i, qr, _: (b, g, 0, qr[j, i]))
    lse_spec_kv = pl.BlockSpec((None, None, M_PAD, bwd_bq), lambda b, g, j, i, qr, _: (b, g, 0, qr[j, i]))
    q_seg_kv = pl.BlockSpec((None, 8, bwd_bq), lambda b, g, j, i, qr, _: (b, 0, qr[j, i])) if use_segment_ids else None
    k_seg_kv = pl.BlockSpec((None, bwd_bkv, 128), lambda b, g, j, i, *_: (b, j, 0)) if use_segment_ids else None

    dq_part, dwpre_part, dkg, dvg = pl.pallas_call(
        _bwd_pre_kv_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                q_spec_kv, k_spec_kv, v_spec_kv, o_spec_kv,
                w_spec_kv, w_spec_kv, lse_spec_kv, lse_spec_kv, q_seg_kv, k_seg_kv,
            ],
            out_specs=[
                pl.BlockSpec((None, None, None, M, bwd_bq, D_qk), lambda b, g, j, i, *_: (j, b, g, 0, i, 0)),
                pl.BlockSpec((None, None, None, W_PAD, bwd_bq), lambda b, g, j, i, *_: (j, b, g, 0, i)),
                k_spec_kv,
                v_spec_kv,
            ],
            scratch_shapes=[
                pltpu.VMEM((M, D_qk_pad, bwd_bkv), F32),
                pltpu.VMEM((M, D_v_pad, bwd_bkv), F32),
                pltpu.VMEM((M, D_qk_pad, bwd_bq), F32),
                pltpu.VMEM((W_PAD, bwd_bq), F32),
            ],
            grid=(B, G, nkv, nq),
        ),
        out_shape=[
            jax.ShapeDtypeStruct((nkv, B, G, M, T, D_qk), qg.dtype),
            jax.ShapeDtypeStruct((nkv, B, G, W_PAD, T), F32),
            jax.ShapeDtypeStruct((B, G, M, T, D_qk), kg.dtype),
            jax.ShapeDtypeStruct((B, G, M, T, D_v), vg.dtype),
        ],
        compiler_params=bwd_cparams,
        interpret=interpret,
        name="pre_dc_flash_bwd_kv",
    )(q_idx_arr, kv_run_mask, qg, kg, vg, do_g, wpre, wpre_t, lse, delta, q_seg, k_seg)
    dqg = jnp.sum(dq_part.astype(F32), axis=0).astype(qg.dtype)
    dwpre = jnp.sum(dwpre_part, axis=0)
    return dqg, dkg, dvg, dwpre

  return fwd_local, bwd_local


def pre_dc_flash_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    w_pre: jax.Array,
    decoder_segment_ids: Optional[jax.Array] = None,
    config: Any = None,
    mesh: Optional[jax.sharding.Mesh] = None,
    dot_prec: Any = None,
    strictly_causal: bool = False,
    residual_checkpoint_name: Optional[str] = None,
    interpret: bool = False,
) -> jax.Array:
  """Single-pass online-softmax Flash Pre-Compose on `query/key [B,T,H,D_qk]`, `value [B,T,H,D_v]`, `w_pre [B,T,G,M,M]`."""
  if query.shape[:3] != key.shape[:3] or query.shape[:3] != value.shape[:3] or query.shape[3] != key.shape[3]:
    raise ValueError(
        f"pre_dc_flash_attention shape mismatch: query={query.shape}, key={key.shape}, value={value.shape}"
    )
  bsz, seq_len, num_heads, qk_dim_orig = query.shape
  v_dim_orig = value.shape[3]
  if dot_prec is None and getattr(config, "matmul_precision", "") == "highest":
    dot_prec = lax.Precision.HIGHEST

  num_groups = int(w_pre.shape[2])
  group_heads = int(w_pre.shape[3])
  if num_heads != num_groups * group_heads or w_pre.shape[4] != group_heads:
    raise ValueError(f"Incompatible w_pre shape {w_pre.shape} for num_heads={num_heads}.")

  qk_lanes = ((qk_dim_orig + 127) // 128) * 128
  if group_heads <= 4:
    bq = min(int(getattr(config, "dc_grouped_block_q", 1024)), seq_len)
    bkv = min(int(getattr(config, "dc_grouped_block_kv", 1024)), seq_len)
    ckv = min(int(getattr(config, "dc_grouped_block_kv_compute", 512)), 512, bkv)
    bwd_cap = 512 if group_heads * qk_lanes > 512 else 1024
    bwd_ckv_cap = 256 if group_heads * qk_lanes > 512 else 512
    bwd_bq = min(int(getattr(config, "dc_grouped_bwd_block_q", bwd_cap)), bwd_cap, seq_len)
    bwd_bkv = min(int(getattr(config, "dc_grouped_bwd_block_kv", bwd_cap)), bwd_cap, seq_len)
    bwd_ckv = min(int(getattr(config, "dc_grouped_bwd_block_kv_compute", bwd_ckv_cap)), bwd_ckv_cap, bwd_bkv)
  elif group_heads <= 8 and qk_lanes <= 128:
    bq = min(int(getattr(config, "dc_grouped_block_q", 512)), 512, seq_len)
    bkv = min(int(getattr(config, "dc_grouped_block_kv", 1024)), 1024, seq_len)
    ckv = min(int(getattr(config, "dc_grouped_block_kv_compute", 512)), 512, bkv)
    bwd_bq = min(int(getattr(config, "dc_grouped_bwd_block_q", 512)), 512, seq_len)
    bwd_bkv = min(int(getattr(config, "dc_grouped_bwd_block_kv", 1024)), 1024, seq_len)
    bwd_ckv = min(int(getattr(config, "dc_grouped_bwd_block_kv_compute", 512)), 512, bwd_bkv)
  else:
    bq = min(512, seq_len)
    bkv = min(1024, seq_len)
    ckv = min(256, bkv)
    bwd_bq = min(512, seq_len)
    bwd_bkv = min(512, seq_len)
    bwd_ckv = min(256, bwd_bkv)

  vmem_mib = int(getattr(config, "dc_vmem_mib", 96))
  residual_name = (
      residual_checkpoint_name
      if residual_checkpoint_name is not None
      else (getattr(config, "bam_splash_residual_name", None) or None)
  )

  is_tpu_target = (
      jax.default_backend() == "tpu"
      or (mesh is not None and getattr(mesh.devices.flat[0], "platform", "") == "tpu")
      or bool(getattr(config, "compile_topology", ""))
  )
  can_use_tpu_pallas = (
      (is_tpu_target or interpret)
      and seq_len >= 128
      and seq_len % bq == 0
      and seq_len % bkv == 0
      and seq_len % bwd_bq == 0
      and seq_len % bwd_bkv == 0
  )
  if not can_use_tpu_pallas:
    return _reference_pre_dc_attention(
        query, key, value, w_pre, seg_ids=decoder_segment_ids, dot_prec=dot_prec, strictly_causal=strictly_causal
    )

  # Direct zero-copy HEAD_DIM_MINOR reshape from `[B, N, T, D]` (`0` pad, `0` slice, `0` extra transpose)
  qg_in = jnp.transpose(query, (0, 2, 1, 3)).reshape(bsz, num_groups, group_heads, seq_len, qk_dim_orig)
  kg_in = jnp.transpose(key, (0, 2, 1, 3)).reshape(bsz, num_groups, group_heads, seq_len, qk_dim_orig)
  vg_in = jnp.transpose(value, (0, 2, 1, 3)).reshape(bsz, num_groups, group_heads, seq_len, v_dim_orig)

  fwd_local, bwd_local = _make_tpu_pre_dc_kernels(
      num_groups=num_groups,
      group_heads=group_heads,
      qk_dim=qk_dim_orig,
      v_dim=v_dim_orig,
      bq=bq,
      bkv=bkv,
      ckv=ckv,
      bwd_bq=bwd_bq,
      bwd_bkv=bwd_bkv,
      bwd_ckv=bwd_ckv,
      vmem_mib=vmem_mib,
      use_segment_ids=decoder_segment_ids is not None,
      strictly_causal=strictly_causal,
      dot_prec=dot_prec,
      interpret=interpret,
  )
  wpre = pack_pre_dc_weights(w_pre)
  wpre_t = pack_pre_dc_weights(jnp.swapaxes(w_pre, 3, 4))

  if mesh is None:
    def _run_fwd_sharded(qg, kg, vg, wp, seg):
      return fwd_local(qg, kg, vg, wp, seg)
    def _run_bwd_sharded(qg, kg, vg, wp, wp_t, o_g, lse, seg, do_g):
      return bwd_local(qg, kg, vg, wp, wp_t, o_g, lse, seg, do_g)
  else:
    q_g_spec = nn.logical_to_mesh_axes(("activation_kv_batch", None, None, None, None))
    w_spec = nn.logical_to_mesh_axes(("activation_batch", None, None, None))
    lse_spec = nn.logical_to_mesh_axes(("activation_batch", None, None, None))
    seg_spec = nn.logical_to_mesh_axes(("activation_batch", None)) if decoder_segment_ids is not None else None

    _run_fwd_sharded = shard_map(
        fwd_local,
        mesh=mesh,
        in_specs=(q_g_spec, q_g_spec, q_g_spec, w_spec, seg_spec),
        out_specs=(q_g_spec, lse_spec),
        check_rep=False,
    )
    _run_bwd_sharded = shard_map(
        bwd_local,
        mesh=mesh,
        in_specs=(q_g_spec, q_g_spec, q_g_spec, w_spec, w_spec, q_g_spec, lse_spec, seg_spec, q_g_spec),
        out_specs=(q_g_spec, q_g_spec, q_g_spec, w_spec),
        check_rep=False,
    )

  @jax.custom_vjp
  def _sharded_core(qg, kg, vg, wp, wp_t, seg):
    del wp_t
    o_g, _ = _run_fwd_sharded(qg, kg, vg, wp, seg)
    return o_g

  def _sharded_fwd_vjp(qg, kg, vg, wp, wp_t, seg):
    o_g, lse = _run_fwd_sharded(qg, kg, vg, wp, seg)
    if residual_name is not None:
      o_g = ad_checkpoint.checkpoint_name(o_g, name=residual_name)
      lse = ad_checkpoint.checkpoint_name(lse, name=residual_name)
    return o_g, (qg, kg, vg, wp, wp_t, o_g, lse, seg)

  def _sharded_bwd_vjp(res, do_g):
    qg, kg, vg, wp, wp_t, o_g, lse, seg = res
    dqg, dkg, dvg, dwp = _run_bwd_sharded(qg, kg, vg, wp, wp_t, o_g, lse, seg, do_g)
    return dqg, dkg, dvg, dwp, None, None

  _sharded_core.defvjp(_sharded_fwd_vjp, _sharded_bwd_vjp)

  o_g = _sharded_core(qg_in, kg_in, vg_in, wpre, wpre_t, decoder_segment_ids)
  return jnp.transpose(o_g.reshape(bsz, num_heads, seq_len, v_dim_orig), (0, 2, 1, 3)).astype(value.dtype)
