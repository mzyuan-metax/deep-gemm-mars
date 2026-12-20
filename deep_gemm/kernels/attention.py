"""MQA-logits kernels (DeepSeek Sparse Attention index logits) for Mars.

Core semantics (upstream parity, SM90-class execution model):

    score[m, h, n] = sum_d  q[m, h, d] * kv[n, d]
    logits[m, n]   = sum_h  relu(score[m, h, n]) * weights[m, h]

with a per-row KV window ``[ks[m], ke[m])`` (prefill form) or
``[0, context_len[m])`` (paged form); positions outside the window are
filled with ``-inf`` (``clean_logits=True``) or ``0.0``.

Operand formats:

* ``fp8_*``   E4M3 operands.  Prefill: ``q`` may carry an optional per-token
  scale (``None`` = direct cast, scale 1.0); ``kv`` is an
  ``(values, per-token-scale)`` pair.  Paged: the KV cache uses the fused
  page layout ``[num_blocks, block_kv, 1, head_dim + 4]`` (per-token E4M3
  values followed by one FP32 scale per token, block-segregated bytes).
* ``bf16_*``  native BF16 operands (no scales).
* ``int8_*``  INT8 operands with per-token FP32 scales (paged fused layout
  ``[num_blocks, block_size, 1, head_dim + 4]``: ``block_size * head_dim``
  INT8 values followed by ``block_size`` FP32 scales).  The query scale is
  folded into ``weights`` by the caller (query quantization uses scale 1.0
  inside the kernel).

Outputs are FP32 for the fp8/int8 paths and BF16 for the sparse fused
paths, matching the upstream SM90-class conventions.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch

from .. import runtime
from . import gated

logger = logging.getLogger(__name__)

_INT32_MAX = 2 ** 31 - 1


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------

def _dequant_kv_pair(kv, dtype_out: torch.dtype = torch.float32):
    """Dequantize a prefill KV operand given as ``(values, scales)``.

    ``scales`` may be ``None`` (scale 1.0), a per-token 1-D tensor, or a
    per-token 2-D tensor broadcastable over the head dim.
    """
    if isinstance(kv, tuple):
        values, scales = kv
    else:
        values, scales = kv, None
    gated.check_not_fp4(values, 'kv')
    x = values.to(torch.float32)
    if scales is not None:
        s = scales.to(torch.float32)
        if s.dim() == 1 and x.dim() == 2:
            x = x * s[:, None]
        elif s.dim() == x.dim():
            x = x * s
        else:
            x = x * s.reshape([-1] + [1] * (x.dim() - s.dim()))
    return x.to(dtype_out)


def _dequant_q(q, dtype_out: torch.dtype = torch.float32):
    """Dequantize a query operand: plain tensor, or ``(values, scales)``.

    Supported scale encodings:
      * ``None`` -- direct cast (scale 1.0, the SM90-class FP8 convention);
      * floating-point scales broadcastable over the leading dims;
      * packed-UE8M0 INT32 scales (each INT32 holds 4 UE8M0 bytes covering
        4 groups of 32 elements -- the SM100-class MXFP8 convention, handled
        best-effort for emulation).
    """
    if isinstance(q, tuple):
        values, scales = q
    else:
        values, scales = q, None
    gated.check_not_fp4(values, 'q')
    x = values.to(torch.float32)
    if scales is None:
        return x.to(dtype_out)
    from ..utils.math import unpack_ue8m0_from_int, align as _align
    if scales.dtype in (torch.int32, torch.uint8, torch.int8):
        s = unpack_ue8m0_from_int(scales.contiguous())     # (..., G) floats
        d = x.size(-1)
        gran = 32  # MXFP8 query scales use gran_k = 32
        num_groups = -(-d // gran)
        assert s.size(-1) >= num_groups or s.size(-1) == _align(num_groups, 4), \
            f'packed query scale count {s.size(-1)} incompatible with dim {d}'
        gidx = torch.arange(d, device=x.device) // gran
        s_exp = s[..., :num_groups].gather(-1, gidx.expand(*s.shape[:-1], d))
        x = x * s_exp
        return x.to(dtype_out)
    s = scales.to(torch.float32)
    # Broadcast floating scales over the trailing dim(s).
    lead = list(x.shape[:s.dim()])
    x = x * s.reshape(lead + [1] * (x.dim() - s.dim()))
    return x.to(dtype_out)


def _split_fused_paged_cache(kv_cache: torch.Tensor, head_dim: int):
    """Split a block-segregated fused paged cache.

    Physical page layout: ``[block_size * head_dim]`` low-precision values
    followed by ``[block_size]`` FP32 scales (as 4 bytes each).  The logical
    shape is ``[num_blocks, block_size, 1, head_dim + 4]`` (uint8/int8 view)
    or the value/scale dtype views.
    """
    numel = kv_cache.numel()
    flat = kv_cache.view(-1)
    # Determine block geometry from the logical shape.
    assert kv_cache.dim() >= 2
    block_size = kv_cache.size(1) if kv_cache.dim() >= 2 else numel
    fused_width = head_dim + 4
    expected = kv_cache.size(0) * block_size * fused_width
    if numel != expected:
        # Tensors may be passed with the fused flat layout
        # [num_blocks, block_size * fused_width].
        flat = kv_cache.reshape(kv_cache.size(0), -1)
        expected = flat.numel()
    value_bytes = block_size * head_dim
    scale_bytes = block_size * 4
    num_blocks = kv_cache.size(0)
    if kv_cache.dtype in (torch.uint8, torch.int8) and \
            kv_cache.size(-1) == fused_width:
        # Physical layout is block-segregated; recover by flat offsets.
        vflat = kv_cache.contiguous().view(-1)
        values = vflat[:num_blocks * value_bytes].contiguous() \
            .reshape(num_blocks, block_size, head_dim)
        scale_bits = vflat[value_bytes * num_blocks:
                          value_bytes * num_blocks + scale_bytes * num_blocks]
        if scale_bits.numel() == scale_bytes * num_blocks:
            scales = scale_bits.contiguous().reshape(
                num_blocks, block_size, 4).view(torch.float32) \
                .reshape(num_blocks, block_size)
        else:
            # Scales interleaved per token (logical layout interpretation).
            inter = kv_cache.contiguous().reshape(num_blocks, block_size,
                                                  fused_width)
            values = inter[..., :head_dim]
            scales = inter[..., head_dim:].contiguous() \
                .reshape(num_blocks, block_size, 4).view(torch.float32) \
                .reshape(num_blocks, block_size)
        return values, scales
    # Plain value/scale dtype caches (e.g. int8 values + float32 scales).
    return kv_cache, None


def _mqa_logits_core(q: torch.Tensor, kv: torch.Tensor, weights: torch.Tensor,
                     ks: torch.Tensor, ke: torch.Tensor,
                     max_seqlen_k: int, clean_logits: bool,
                     out_dtype: torch.dtype) -> torch.Tensor:
    """Prefill-form MQA logits with per-row windows ``[ks, ke)``.

    ``q``: [M, H, D]; ``kv``: [S_kv, D]; ``weights``: [M, H]; all dequantized
    FP32 here.  Output column ``j`` of row ``m`` is KV position ``ks[m] + j``.
    """
    m, h, d = q.shape
    s_kv = kv.size(0)
    device = q.device
    fill = float('-inf') if clean_logits else 0.0
    logits = torch.full((m, max_seqlen_k), fill, dtype=out_dtype, device=device)
    # Chunk over KV positions to bound the temporary score tensor.
    chunk = max(1, (64 * 1024 * 1024) // max(1, m * h * 4))
    positions = torch.arange(s_kv, device=device)
    w = weights.to(torch.float32).mT  # [H, M] (matches the 'hmn,hm->mn' form)
    for n0 in range(0, s_kv, chunk):
        n1 = min(n0 + chunk, s_kv)
        score = torch.einsum('mhd,nd->hmn', q, kv[n0:n1])   # [H, M, chunk]
        chunk_logits = torch.einsum('hmn,hm->mn', score.relu(), w)  # [M, chunk]
        cols = positions[n0:n1]
        # Row-relative window: output column j <-> KV position ks[m] + j.
        j_chunk = cols[None, :] - ks[:, None]               # [M, chunk]
        valid = (j_chunk >= 0) & (j_chunk < max_seqlen_k) & \
                (cols[None, :] < ke[:, None])
        jc = j_chunk.clamp(0, max_seqlen_k - 1)
        current = logits.gather(1, jc)
        new_values = torch.where(valid, chunk_logits.to(out_dtype), current)
        logits.scatter_(1, jc, new_values)
    return logits


def _paged_mqa_logits_core(q: torch.Tensor, kv_values: torch.Tensor,
                           kv_scales: Optional[torch.Tensor],
                           weights: torch.Tensor, context_lens: torch.Tensor,
                           block_table: torch.Tensor, block_kv: int,
                           max_model_len: int, clean_logits: bool,
                           out_dtype: torch.dtype) -> torch.Tensor:
    """Paged-form MQA logits.

    ``q``: [batch, next_n, H, D]; ``context_lens``: [batch, next_n] (token
    ``j`` of query ``i`` attends to ``[0, context_lens[i, j])``);
    ``block_table``: [batch, pages]; KV pages dequantized on the fly.
    """
    batch, next_n, h, d = q.shape
    device = q.device
    logits = torch.full((batch * next_n, max_model_len),
                        float('-inf') if clean_logits else 0.0,
                        dtype=out_dtype, device=device)
    w = weights.to(torch.float32).view(batch, next_n, h)
    for i in range(batch):
        ctx = context_lens[i] if context_lens.dim() == 2 else context_lens[i:i + 1].expand(next_n)
        ctx = ctx.to(torch.long)
        context_len = int(ctx.max().item())
        if context_len <= 0:
            continue
        num_blocks = (context_len + block_kv - 1) // block_kv
        block_idxs = block_table[i, :num_blocks].to(torch.long)
        kv_slice = kv_values[block_idxs]                    # [nb, block_kv, D]
        kv_slice = kv_slice.reshape(num_blocks * block_kv, d)
        if kv_scales is not None:
            sc = kv_scales[block_idxs].reshape(num_blocks * block_kv).to(torch.float32)
            kv_slice = kv_slice * sc[:, None]
        qx = q[i].transpose(0, 1)                           # [H, next_n, D]
        s = torch.matmul(qx, kv_slice.mT)                   # [H, next_n, total]
        total = kv_slice.size(0)
        offsets = torch.arange(total, device=device)
        mask = offsets[None, :] < ctx[:, None]              # [next_n, total]
        s = torch.where(mask[None], s, torch.tensor(float('-inf'),
                                                    device=device))
        s = s.relu() * w[i].transpose(0, 1)[..., None]      # [H, next_n, total]
        s = s.sum(0)                                        # [next_n, total]
        width = min(total, max_model_len)
        logits[i * next_n:(i + 1) * next_n, :width] = torch.where(
            mask[:, :width], s[:, :width].to(out_dtype), logits[i * next_n:(i + 1) * next_n, :width])
    return logits


# ---------------------------------------------------------------------------
# Prefill MQA logits
# ---------------------------------------------------------------------------

def fp8_fp4_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                       max_seqlen_k: int, clean_logits: bool = True,
                       schedule_meta: Optional[torch.Tensor] = None,
                       backend: Optional[str] = None, **kwargs):
    """Prefill MQA logits with FP8 (E4M3) operands.

    ``q``: ``(q_fp8, q_sf | None)`` or a plain FP8 tensor; ``kv``:
    ``(kv_fp8, kv_sf)``; ``weights``: [M, H] FP32/BF16.  Output: FP32
    [M, max_seqlen_k] (SM90-class convention).
    """
    runtime.resolve_backend(backend)
    q_f = _dequant_q(q)
    kv_f = _dequant_kv_pair(kv)
    return _mqa_logits_core(q_f, kv_f, weights, cu_seq_len_k_start.to(torch.long),
                            cu_seq_len_k_end.to(torch.long), max_seqlen_k,
                            clean_logits, torch.float32)


def fp8_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                   max_seqlen_k: int, clean_logits: bool = True,
                   schedule_meta: Optional[torch.Tensor] = None,
                   backend: Optional[str] = None, **kwargs):
    return fp8_fp4_mqa_logits(q, kv, weights, cu_seq_len_k_start,
                              cu_seq_len_k_end, max_seqlen_k,
                              clean_logits=clean_logits,
                              schedule_meta=schedule_meta, backend=backend,
                              **kwargs)


def bf16_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                    max_seqlen_k: int, clean_logits: bool = True,
                    schedule_meta: Optional[torch.Tensor] = None,
                    backend: Optional[str] = None, **kwargs):
    """Prefill MQA logits with native BF16 operands."""
    q_f = _dequant_q(q)
    kv_f = _dequant_kv_pair(kv)
    return _mqa_logits_core(q_f, kv_f, weights, cu_seq_len_k_start.to(torch.long),
                            cu_seq_len_k_end.to(torch.long), max_seqlen_k,
                            clean_logits, torch.float32)


def int8_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                    max_seqlen_k: int, clean_logits: bool = True,
                    schedule_meta: Optional[torch.Tensor] = None,
                    backend: Optional[str] = None, **kwargs):
    """Prefill MQA logits with INT8 operands.

    ``q``: plain INT8 [M, H, D] (query scale folded into ``weights``);
    ``kv``: ``(values INT8 [S_kv, D], scales FP32 [S_kv])``.
    """
    q_f = q.to(torch.float32)
    kv_f = _dequant_kv_pair(kv)
    return _mqa_logits_core(q_f, kv_f, weights, cu_seq_len_k_start.to(torch.long),
                            cu_seq_len_k_end.to(torch.long), max_seqlen_k,
                            clean_logits, torch.float32)


def get_mqa_logits_metadata(cu_seq_len_k_start: torch.Tensor,
                            cu_seq_len_k_end: torch.Tensor,
                            num_kv_tokens: int, num_heads: int) -> torch.Tensor:
    """Scheduler workspace for the scheduled prefill path.

    Execution on this stack does not consume SM scheduling workspaces; the
    workspace is returned as an opaque zeroed INT32 tensor with the upstream
    shape contract (``schedule_meta`` arguments accept it transparently).
    """
    num_q = cu_seq_len_k_start.size(0)
    assert num_q > 0 and cu_seq_len_k_end.size(0) == num_q
    return torch.zeros((max(1, num_q // 64 + 1),), dtype=torch.int32,
                       device=cu_seq_len_k_start.device)


# ---------------------------------------------------------------------------
# Paged MQA logits
# ---------------------------------------------------------------------------

def get_paged_mqa_logits_metadata(context_lens: torch.Tensor, block_kv: int,
                                  num_sms: int,
                                  indices: Optional[torch.Tensor] = None,
                                  workers_per_sm: Optional[int] = None) -> torch.Tensor:
    """Scheduler workspace for the paged path: INT32 ``(num_sms + 1, 2)``,
    matching the upstream shape contract.  Content is opaque on this stack
    (torch execution does not consume SM scheduling data)."""
    assert context_lens.dim() == 2
    assert num_sms > 0
    assert context_lens.dtype == torch.int32
    return torch.zeros((num_sms + 1, 2), dtype=torch.int32,
                       device=context_lens.device)


def _prepare_paged_fp8(kv_cache: torch.Tensor, head_dim: int):
    """Decode the fused FP8 paged cache into (values_fp8, per-token scales)."""
    num_blocks = kv_cache.size(0)
    block_size = kv_cache.size(1)
    fused_width = head_dim + 4
    if kv_cache.dtype == torch.uint8 and kv_cache.size(-1) == fused_width:
        flat = kv_cache.contiguous().reshape(num_blocks, -1)
        values = flat[:, :block_size * head_dim].contiguous() \
            .reshape(num_blocks, block_size, head_dim) \
            .view(torch.float8_e4m3fn)
        scales = flat[:, block_size * head_dim:
                      block_size * head_dim + block_size * 4].contiguous() \
            .reshape(num_blocks, block_size, 4).view(torch.float32) \
            .reshape(num_blocks, block_size)
        return values, scales
    if kv_cache.dtype == torch.float8_e4m3fn:
        # Non-fused: values only (scales absent => 1.0)
        return kv_cache, None
    raise ValueError(f'Unsupported fused FP8 paged cache dtype {kv_cache.dtype}')


def fp8_fp4_paged_mqa_logits(q, kv_cache, weights, context_lens, block_table,
                             schedule_meta: Optional[torch.Tensor] = None,
                             max_context_len: Optional[int] = None,
                             clean_logits: bool = True,
                             indices: Optional[torch.Tensor] = None,
                             backend: Optional[str] = None, **kwargs):
    """Paged MQA logits with FP8 (E4M3) operands and the fused page cache.

    ``kv_cache``: fused layout ``[num_blocks, block_kv, 1, head_dim + 4]``
    (per-token E4M3 values followed by one FP32 scale per token).
    ``context_lens``: ``[batch, next_n]`` INT32 per-token context lengths.
    """
    runtime.resolve_backend(backend)
    if indices is not None:
        raise NotImplementedError(
            'Varlen (indices) paged MQA logits is an SM100-only layout and '
            'is not supported on this stack')
    q_shape = q[0].shape if isinstance(q, tuple) else q.shape
    head_dim = q_shape[-1]
    q_f = _dequant_q(q)
    if q_f.dim() == 3:
        q_f = q_f.unsqueeze(1)  # [batch, 1, H, D] form when input was 3-D
    values, scales = _prepare_paged_fp8(kv_cache, head_dim)
    values_f = values.to(torch.float32)
    ctx = context_lens
    if ctx.dim() == 1:
        ctx = ctx.unsqueeze(-1)
    return _paged_mqa_logits_core(
        q_f, values_f, scales, weights, ctx, block_table,
        kv_cache.size(1), max_context_len, clean_logits, torch.float32)


def fp8_paged_mqa_logits(q, kv_cache, weights, context_lens, block_table,
                         schedule_meta: Optional[torch.Tensor] = None,
                         max_context_len: Optional[int] = None,
                         clean_logits: bool = True,
                         indices: Optional[torch.Tensor] = None,
                         backend: Optional[str] = None, **kwargs):
    return fp8_fp4_paged_mqa_logits(q, kv_cache, weights, context_lens,
                                    block_table, schedule_meta=schedule_meta,
                                    max_context_len=max_context_len,
                                    clean_logits=clean_logits,
                                    indices=indices, backend=backend, **kwargs)


def bf16_paged_mqa_logits(q, kv_cache, weights, context_lens, block_table,
                          schedule_meta: Optional[torch.Tensor] = None,
                          max_context_len: Optional[int] = None,
                          clean_logits: bool = True,
                          indices: Optional[torch.Tensor] = None,
                          backend: Optional[str] = None, **kwargs):
    """Paged MQA logits with native BF16 KV pages."""
    runtime.resolve_backend(backend)
    values = kv_cache
    if values.dtype == torch.uint8:
        raise ValueError('bf16_paged_mqa_logits expects BF16 KV pages, '
                         'got a uint8 fused cache')
    ctx = context_lens
    if ctx.dim() == 1:
        ctx = ctx.unsqueeze(-1)
    q_f = q.to(torch.float32) if isinstance(q, torch.Tensor) else _dequant_q(q)
    if q_f.dim() == 3:
        q_f = q_f.unsqueeze(1)
    return _paged_mqa_logits_core(
        q_f, values.to(torch.float32), None, weights, ctx, block_table,
        kv_cache.size(1), max_context_len, clean_logits, torch.float32)


# ---------------------------------------------------------------------------
# INT8 paged MQA logits (the Mars-stack DSV4 index-cache path)
# ---------------------------------------------------------------------------

def _split_int8_paged_kv_cache(kv_cache: torch.Tensor, head_dim: int):
    """Split the block-segregated INT8 paged cache.

    Logical shape ``[num_blocks, block_size, 1, head_dim + 4]`` (uint8/int8);
    physical layout per page: ``block_size * head_dim`` INT8 values followed
    by ``block_size`` FP32 scales.  ``stride(0)`` may span packed slabs.
    """
    num_blocks = kv_cache.size(0)
    block_size = kv_cache.size(1)
    fused_flat = kv_cache.view(torch.int8).reshape(num_blocks, -1) \
        if kv_cache.dtype != torch.int8 else kv_cache.reshape(num_blocks, -1)
    if fused_flat.size(1) < block_size * (head_dim + 4):
        fused_flat = kv_cache.view(torch.int8).view(
            num_blocks, block_size * (head_dim + 4))
    value_bytes = block_size * head_dim
    value_flat = fused_flat[:, :value_bytes]
    scale_flat = fused_flat[:, value_bytes:
                            value_bytes + block_size * 4]
    values = value_flat.view(num_blocks, block_size, head_dim)
    scales = scale_flat.view(num_blocks, block_size, 4).view(torch.float32)
    return values, scales


def int8_paged_mqa_logits(q: torch.Tensor, kv_cache: torch.Tensor,
                          weights: torch.Tensor, context_lens: torch.Tensor,
                          block_tables: torch.Tensor,
                          schedule_metadata: Optional[torch.Tensor] = None,
                          max_model_len: Optional[int] = None,
                          clean_logits: bool = True,
                          indices: Optional[torch.Tensor] = None,
                          backend: Optional[str] = None, **kwargs) -> torch.Tensor:
    """INT8 paged MQA logits on a block-segregated paged KV cache.

    Args:
        q: contiguous INT8 ``[batch, next_n, heads, head_dim]``; the
            per-token/head scale is folded into ``weights`` by the caller.
        kv_cache: paged cache, logical shape
            ``[num_blocks, block_size, 1, head_dim + 4]`` (uint8/int8).
            Each page stores ``block_size * head_dim`` INT8 values first,
            followed by ``block_size`` FP32 scales.
        weights: ``[batch * next_n, heads]`` FP32/BF16.
        context_lens: INT32, ``[batch]`` or ``[batch, next_n]``.
        block_tables: INT32 ``[batch, pages]``.
        schedule_metadata: opaque scheduler workspace (ignored by execution).
        max_model_len: output width.
        clean_logits: fill outside-window positions with ``-inf`` (True)
            or ``0.0`` (False).

    Per-row KV window: with 1-D ``context_lens``, row ``(b, t)`` attends to
    ``[0, context_lens[b] - next_n + t + 1)`` (the last token sees the full
    context); with 2-D ``context_lens``, row ``(b, t)`` attends to
    ``[0, context_lens[b, t])``.
    """
    runtime.resolve_backend(backend)
    if indices is not None:
        raise NotImplementedError(
            'Varlen (indices) INT8 paged MQA logits is not supported on '
            'this stack')
    if q.dtype != torch.int8:
        raise ValueError(f'q must be INT8, got {q.dtype}')
    batch, next_n, num_heads, head_dim = q.shape
    num_blocks, block_size, _ = kv_cache.shape[0], kv_cache.shape[1], None
    values, scales = _split_int8_paged_kv_cache(kv_cache, head_dim)

    ctx = context_lens.to(torch.int32)
    if ctx.dim() == 2:
        # 2-D form: window(b, t) = [0, context_lens[b, t]).
        per_row = ctx.reshape(-1).to(torch.long).clamp(min=0)
    else:
        # 1-D form: row (b, t) attends to [0, caps[b] - next_n + t + 1)
        # (the last token of the request sees the full context).
        caps = ctx.to(torch.long)
        offsets = torch.arange(next_n, device=q.device, dtype=torch.long)
        per_row = (caps[:, None] - next_n + offsets[None, :] + 1) \
            .reshape(-1).clamp(min=0)

    rows = batch * next_n
    logits = torch.full((rows, max_model_len),
                        float('-inf') if clean_logits else 0.0,
                        dtype=torch.float32, device=q.device)
    w = weights.to(torch.float32).view(rows, num_heads)
    q_f = q.to(torch.float32).view(rows, num_heads, head_dim)
    values_f = values.to(torch.float32)
    scales_f = scales.to(torch.float32)

    block_kv = block_size
    for b in range(batch):
        for t in range(next_n):
            r = b * next_n + t
            limit = int(per_row[r].item())
            if limit <= 0:
                continue
            width = min(limit, max_model_len)
            num_needed = (width + block_kv - 1) // block_kv
            phys = block_tables[b, :num_needed].to(torch.long)
            kv_vals = values_f[phys].reshape(-1, head_dim)[:width]
            kv_scs = scales_f[phys].reshape(-1)[:width]
            kv = kv_vals * kv_scs[:, None]                  # [width, D]
            score = torch.einsum('hd,nd->hn', q_f[r], kv)   # [H, width]
            logits[r, :width] = (score.relu() * w[r][:, None]).sum(0)
    return logits

# ---------------------------------------------------------------------------
# Sparse (two-level indexer) MQA logits -- INT8 path (the Mars-stack DSV4
# published-blocks path).  The schedule format is defined by this port:
# ``get_paged_sparse_mqa_logits_metadata`` resolves the selected logical block
# ids through the page table into physical pool sparse-block ids
# (ascending, ``INT32_MAX``-padded), and ``int8_paged_sparse_mqa_logits``
# consumes that schedule.  Consumers (the reference integrations) pass the
# schedule through opaquely.
# ---------------------------------------------------------------------------

def get_paged_sparse_mqa_logits_metadata(context_lens: torch.Tensor,
                                         block_table: torch.Tensor,
                                         indices: Optional[torch.Tensor],
                                         page_kv: int,
                                         sparse_kv_block_indices: torch.Tensor,
                                         qk_dtype: torch.dtype,
                                         sparse_block_kv: int = 8) -> torch.Tensor:
    """Resolve per-row selected block ids into a physical sparse-block schedule.

    Args:
        context_lens: ``[rows]`` INT32 sequence lengths.
        block_table: ``[rows, pages]`` INT32 page table at the index pool's
            page size.
        indices: ``[rows]`` INT32 request ids (pairing hint; kept for contract
            parity -- execution is per-row).
        page_kv: pool page size in tokens.
        sparse_kv_block_indices: ``[rows, k]`` INT32 selected logical block
            ids (``sparse_block_kv``-token blocks, any order, ``-1`` padded).
        qk_dtype: operand dtype (contract parity).
        sparse_block_kv: tokens per sparse block (8 or 16).

    Returns:
        INT32 ``[rows, k]`` schedule: resolved physical pool sparse-block ids
        ascending, ``INT32_MAX`` past ``min(k, ceil(seq_len / sparse_block_kv))``.
    """
    assert sparse_block_kv in (8, 16)
    assert page_kv > 0 and page_kv % sparse_block_kv == 0
    assert context_lens.dim() == 1 and context_lens.dtype == torch.int32
    assert block_table.dim() == 2 and block_table.dtype == torch.int32
    assert sparse_kv_block_indices.dim() == 2 and \
        sparse_kv_block_indices.dtype == torch.int32
    rows, k = sparse_kv_block_indices.shape
    bpp = page_kv // sparse_block_kv
    num_pool_pages = block_table.size(1)
    schedule = torch.full((rows, k), _INT32_MAX, dtype=torch.int32,
                          device=context_lens.device)
    seq_lens = context_lens.to(torch.long)
    blocks = sparse_kv_block_indices.to(torch.long)
    for r in range(rows):
        valid = (blocks[r] >= 0) & (blocks[r] < num_pool_pages * bpp)
        ids = blocks[r][valid]
        if ids.numel() == 0:
            continue
        # Page-transform: logical block id -> physical pool sparse-block id.
        phys = block_table[r, ids // bpp].to(torch.long) * bpp + ids % bpp
        capacity = min(k, -(-int(seq_lens[r].item()) // sparse_block_kv))
        # Ascending resolved ids; the first ``capacity`` entries are kept,
        # the remaining slots stay INT32_MAX-padded.
        sorted_phys = phys[torch.argsort(phys)]
        n_keep = min(capacity, sorted_phys.numel())
        schedule[r, :n_keep] = sorted_phys[:n_keep].to(torch.int32)
    return schedule


def int8_paged_sparse_mqa_logits(q: torch.Tensor, k_cache: torch.Tensor,
                                 weights: torch.Tensor,
                                 block_table: Optional[torch.Tensor] = None,
                                 context_lens: Optional[torch.Tensor] = None,
                                 indices: Optional[torch.Tensor] = None,
                                 sparse_block_kv: int = 8,
                                 metadata: Optional[torch.Tensor] = None,
                                 backend: Optional[str] = None, **kwargs) -> torch.Tensor:
    """INT8 sparse (published-blocks) MQA logits.

    ``q``: INT8 ``[rows, 1, heads, head_dim]`` (scale folded into weights).
    ``k_cache``: pool pages, logical ``[num_blocks, page_kv, 1, head_dim + 4]``
    (block-segregated INT8 values + FP32 per-token scales).
    ``metadata``: schedule from :func:`get_paged_sparse_mqa_logits_metadata`.

    Returns BF16 ``[rows, k * sparse_block_kv]`` logits of the published
    blocks (zeros for ``INT32_MAX`` schedule slots and positions beyond the
    row's context length).
    """
    runtime.resolve_backend(backend)
    assert metadata is not None, 'int8_paged_sparse_mqa_logits requires metadata'
    assert sparse_block_kv in (8, 16)
    if q.dim() == 4 and q.size(1) == 1:
        q = q[:, 0]
    assert q.dim() == 3 and q.dtype == torch.int8, \
        f'q must be INT8 [rows, heads, head_dim], got {q.dtype} {tuple(q.shape)}'
    rows, num_heads, head_dim = q.shape
    schedule = metadata.to(torch.int32)
    k = schedule.size(1)
    page_kv = k_cache.size(1)
    # Fused pool layout: per page, ``page_kv * head_dim`` INT8 values followed
    # by ``page_kv`` FP32 per-token scales (block-segregated).
    num_blocks = k_cache.size(0)
    fused = k_cache.view(torch.int8).reshape(num_blocks, -1) \
        if k_cache.dtype != torch.int8 else k_cache.reshape(num_blocks, -1)
    value_bytes = page_kv * head_dim
    values = fused[:, :value_bytes].contiguous() \
        .reshape(num_blocks, page_kv, head_dim)
    scales = fused[:, value_bytes:value_bytes + page_kv * 4].contiguous() \
        .reshape(num_blocks, page_kv, 4).view(torch.float32) \
        .reshape(num_blocks, page_kv)                       # [num_blocks, page_kv]
    values_f = values.to(torch.float32)
    scales_f = scales.to(torch.float32)
    w = weights.to(torch.float32)
    q_f = q.to(torch.float32)
    out = torch.zeros((rows, k * sparse_block_kv), dtype=torch.bfloat16,
                      device=q.device)
    ctx = context_lens.to(torch.long) if context_lens is not None else None
    for r in range(rows):
        for s in range(k):
            phys = int(schedule[r, s].item())
            col0 = s * sparse_block_kv
            if phys >= _INT32_MAX:
                continue
            base = phys * sparse_block_kv
            valid_o = sparse_block_kv
            if ctx is not None:
                valid_o = min(valid_o, max(0, int(ctx[r].item()) - base))
            if valid_o <= 0:
                continue
            positions = base + torch.arange(valid_o, device=q.device)
            pages = positions // page_kv
            slots = positions % page_kv
            kv = values_f[pages, slots] * scales_f[pages, slots][:, None]
            score = torch.einsum('hd,od->ho', q_f[r], kv)   # [H, valid_o]
            row = (score.relu() * w[r][:, None]).sum(0)     # [valid_o]
            out[r, col0:col0 + valid_o] = row.to(torch.bfloat16)
    return out


def get_sparse_mqa_logits_metadata(*args, **kwargs):
    gated.raise_unsupported('get_sparse_mqa_logits_metadata (contiguous '
                            'sparse form; use the paged sparse schedule)')


def fp8_fp4_sparse_mqa_logits(*args, **kwargs):
    gated.raise_fp4_unsupported('fp8_fp4_sparse_mqa_logits')


def fp8_fp4_paged_sparse_mqa_logits(*args, **kwargs):
    gated.raise_fp4_unsupported('fp8_fp4_paged_sparse_mqa_logits (the INT8 '
                                'paged sparse path int8_paged_sparse_mqa_logits '
                                'is the supported surface on this stack)')
