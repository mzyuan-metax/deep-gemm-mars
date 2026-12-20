"""Triton-launch-compatible shim for the INT8 paged MQA logits kernel.

The reference integration on the Mars stack launches the vendor kernel with
Triton launch syntax::

    from deep_gemm.kernels.mqa.int8.triton_paged import int8_paged_mqa_logits_kernel
    int8_paged_mqa_logits_kernel[(num_worker_blocks,)](
        q, kv_values, kv_scales, weights, context_caps, q_limits,
        block_tables, schedule_metadata, logits, *strides, ...,
        NEXT_N=..., NUM_HEADS=..., HEAD_DIM=..., BLOCK_KV=..., BLOCK_H=...,
        BLOCK_GROUP=..., NEED_HEAD_MASK=..., num_warps=..., num_stages=...,
        pipeline=..., scenario=...)

This port executes the same mathematics through PyTorch; the launch shim
preserves the call signature (grid subscript, positional strides/scalars and
constexpr keyword arguments) so callers keep working unchanged.  The grid
size, ``num_warps``/``num_stages``/``pipeline``/``scenario`` hints and the
schedule metadata are accepted and ignored (torch execution does not consume
SM scheduling), and strides are ignored (indexing is logical).
"""

from __future__ import annotations

import torch


class _TritonStyleLauncher:
    """Callable with Triton kernel launch syntax, executing on PyTorch."""

    def __getitem__(self, grid):
        def launch(q, kv_values, kv_scales, weights, context_caps, q_limits,
                   block_tables, schedule_metadata, logits,
                   *args, **kwargs):
            next_n = kwargs.get('NEXT_N', 1)
            num_heads = kwargs.get('NUM_HEADS', q.shape[2])
            head_dim = kwargs.get('HEAD_DIM', q.shape[3])
            block_kv = kwargs.get('BLOCK_KV', kv_values.shape[1])
            batch_size = q.shape[0]
            rows = batch_size * next_n

            # Per-row KV window: ``q_limits`` is the inclusive last position
            # (window = [0, q_limits[r]]); negative limits mean empty rows.
            limits = (q_limits.to(torch.long) + 1).clamp(min=0)

            values = kv_values.to(torch.float32)          # [B, block_kv, D]
            scales = kv_scales.to(torch.float32)          # [B, block_kv]
            w = weights.to(torch.float32).view(rows, num_heads)
            q_f = q.to(torch.float32).view(rows, num_heads, head_dim)
            out_dtype = logits.dtype

            for b in range(batch_size):
                for t in range(next_n):
                    r = b * next_n + t
                    limit = int(limits[r].item())
                    if limit <= 0:
                        continue
                    width = min(limit, logits.size(1))
                    num_needed = (width + block_kv - 1) // block_kv
                    phys = block_tables[b, :num_needed].to(torch.long)
                    kv_vals = values[phys].reshape(-1, head_dim)[:width]
                    kv_scs = scales[phys].reshape(-1)[:width]
                    kv = kv_vals * kv_scs[:, None]
                    score = torch.einsum('hd,nd->hn', q_f[r], kv)  # [H, width]
                    row = (score.relu() * w[r][:, None]).sum(0)
                    logits[r, :width] = row.to(out_dtype)
            return logits
        return launch

    def __call__(self, *args, **kwargs):
        return self[(1,)](*args, **kwargs)


int8_paged_mqa_logits_kernel = _TritonStyleLauncher()