"""Hyperconnection kernels for the Mars HTHPCC stack.

``tf32_hc_prenorm_gemm`` computes the prenorm-GEMM fusion of the
hyperconnection path:

    d = a @ b.T          (FP32 result)
    s = sum(a ** 2, -1)  (per-row squared norm for the prenorm)

Upstream runs this on TF32 tensor cores.  The Mars GPU supports TF32, but raw
TF32 accumulation does not meet the upstream verification gate (the reference
test requires ~1e-8 normalized difference against FP32), so this port uses an
error-compensated decomposition (hi/lo split matmuls, the 2x/3x-TF32 scheme):
with TF32 enabled the decomposition lands at FP32-level accuracy, and with
TF32 disabled it degrades gracefully to plain FP32 matmuls.

``mega_mhc`` (the fused multi-head hyperconnection kernel with Sinkhorn
mixing, RMSNorm and FP8 quantized outputs) is outside the ported surface --
see :mod:`deep_gemm.kernels.gated`.
"""

from __future__ import annotations

from typing import Optional

import torch

from . import gated


def _tf32_split(x: torch.Tensor):
    """Split ``x`` into a TF32-representable high part and a low residual."""
    bits = x.view(torch.int32)
    # TF32 keeps 10 mantissa bits; zero the low 13.
    hi_bits = bits & ~0x1FFF
    hi = hi_bits.view(torch.float32)
    lo = x - hi
    return hi, lo


def _compensated_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """FP32-accurate matmul via TF32 hi/lo compensation.

    ``a @ b`` with error compensation: splits both operands (a split is a
    no-op when the operand is already TF32-exact, e.g. BF16 inputs) and sums
    the three cross products.  When TF32 is disabled in the ambient PyTorch
    settings these become plain FP32 matmuls and the result is still exact.
    """
    a = a.float()
    b = b.float()
    a_hi, a_lo = _tf32_split(a)
    b_hi, b_lo = _tf32_split(b)
    out = torch.matmul(a_hi, b_hi)
    out = out + torch.matmul(a_hi, b_lo)
    out = out + torch.matmul(a_lo, b_hi)
    return out


def tf32_hc_prenorm_gemm(a: torch.Tensor, b: torch.Tensor, d: torch.Tensor,
                         s: torch.Tensor, num_splits: Optional[int] = None,
                         **kwargs) -> None:
    """Prenorm GEMM: ``d = a @ b.T`` and ``s = rowsum(a^2)``.

    Args:
        a: ``[m, k]`` BF16/FP32 activations.
        b: ``[n, k]`` FP32 weights.
        d: ``[m, n]`` FP32 output, or ``[num_splits, m, n]`` for split form.
        s: ``[m]`` FP32 output, or ``[num_splits, m]`` for split form.
        num_splits: optional split-K factor; per-split partials are summed by
            the caller (matches the upstream split semantics).
    """
    assert a.dtype in (torch.bfloat16, torch.float32)
    assert b.dtype == torch.float32
    m, k = a.shape
    n = b.size(0)
    if num_splits is None:
        d.copy_(_compensated_matmul(a, b.mT))
        s.copy_(a.float().square().sum(-1))
        return
    assert d.size(0) == num_splits and s.size(0) == num_splits
    # Even K partition; partial sums reconstruct the full result exactly.
    splits = torch.tensor_split(torch.arange(k, device=a.device), num_splits)
    for i, idx in enumerate(splits):
        if idx.numel() == 0:
            d[i].zero_()
            s[i].zero_()
            continue
        d[i].copy_(_compensated_matmul(a[:, idx], b[:, idx].mT))
        s[i].copy_(a[:, idx].float().square().sum(-1))


def mega_mhc(*args, **kwargs):
    gated.raise_unsupported(
        'mega_mhc (fused hyperconnection mixing kernel)')