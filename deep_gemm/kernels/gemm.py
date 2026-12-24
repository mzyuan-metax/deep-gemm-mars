"""GEMM kernels for the Mars HTHPCC stack.

Upstream DeepGEMM executes these kernels as JIT-compiled CUDA templates on
FP8 tensor cores.  This port keeps the full API contract (signatures, scale-
factor conventions, epilogue semantics) and executes them through the
runtime backend layer:

* FP8 (E4M3/E5M2) operands are dequantized **exactly** (every finite E4M3/E5M2
  value is representable in FP32 and in BF16), then the contracted matmul runs
  on BF16 tensor cores with FP32 accumulation inside the matmul
  (``torch_bf16`` backend), or on FP32 for strict verification
  (``torch_fp32`` backend).
* Block scale factors follow the upstream conventions documented in
  ``deep_gemm.utils.math``; packed-UE8M0 SF inputs are transparently unpacked
  (the kernel paths on this stack consume FLOAT32 scales).
* BF16 operands run natively on BF16 tensor cores.
* INT8 operands run through the same exact-dequantization pipeline; when the
  ``hctlassEx`` native package is available and an INT8 workload is selected
  explicitly, dispatch goes to that backend.

FP4 (E2M1) hardware operands and the UE8M0 scale *format* are not supported
on the current Mars GPU generation; the affected entry points raise explicit
errors (see ``deep_gemm.kernels.gated``).
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple, Union

import torch

from .. import runtime
from . import gated

logger = logging.getLogger(__name__)

TensorPair = Tuple[torch.Tensor, torch.Tensor]
TensorOrPair = Union[torch.Tensor, TensorPair]

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_SF_DTYPE = torch.float32


# ---------------------------------------------------------------------------
# Scale-factor handling
# ---------------------------------------------------------------------------

def _unpack_sf(sf: torch.Tensor) -> torch.Tensor:
    """Normalize a scale-factor tensor to FP32, unpacking packed-UE8M0."""
    from ..utils.math import unpack_ue8m0_from_int
    if sf.dtype in (torch.int32, torch.uint8, torch.int8):
        return unpack_ue8m0_from_int(sf.contiguous())
    return sf.to(_SF_DTYPE)


_VALID_GRANULARITIES = frozenset((1, 32, 64, 128, 256))


def _sf_fits(sf: torch.Tensor, m: int, k: int) -> bool:
    """True when a 2-D SF tensor is shape-compatible with an ``(m, k)``
    operand under one of the upstream layouts (per-row k-groups or 2-D
    blocks)."""
    if sf.dim() != 2:
        return sf.dim() == 1 and sf.numel() in (m, k)
    r, c = sf.shape
    if r == m and c >= 1:
        # per-row k-groups: gran = ceil(k / c) must reproduce c groups
        gran = -(-k // c)
        if gran >= 1 and -(-k // gran) == c:
            return True
    if m % r == 0 and k % c == 0:
        return True
    return False


def _sf_granularity_plausible(sf: torch.Tensor, m: int, k: int) -> bool:
    """True when the compatible interpretation uses DeepGEMM-plausible
    block granularities (disambiguates transposed SF layouts when both
    orientations are shape-compatible)."""
    if sf.dim() != 2:
        return True
    r, c = sf.shape
    if r == m and c >= 1:
        gran = -(-k // c)
        if gran >= 1 and -(-k // gran) == c:
            return gran in _VALID_GRANULARITIES
    if m % r == 0 and k % c == 0:
        return (m // r) in _VALID_GRANULARITIES and (k // c) in _VALID_GRANULARITIES
    return False


def _expand_sf(sf: torch.Tensor, m: int, k: int) -> torch.Tensor:
    """Expand a scale-factor tensor to element-wise ``(m, k)`` scales.

    Accepted SF layouts (upstream conventions):
      * ``(m, ceil(k / gran_k))``  per-row k-groups
      * ``(ceil(m / gran_m), ceil(k / gran_k))``  2-D blocks
      * ``(k_groups, m)`` / ``(m,)`` / ``(k,)`` 1-D and transposed forms
    """
    sf = _unpack_sf(sf)
    if sf.dim() == 1:
        if sf.numel() == m:
            return sf[:, None].expand(m, k)
        if sf.numel() == k:
            return sf[None, :].expand(m, k)
        raise ValueError(f'Scale factor shape {tuple(sf.shape)} incompatible '
                         f'with operand ({m}, {k})')
    assert sf.dim() == 2, f'Scale factor must be 1-D or 2-D, got {sf.dim()}-D'
    rows, cols = sf.shape
    if cols == m and rows == k and not _sf_fits(sf, m, k):
        sf = sf.t()
        rows, cols = sf.shape
    if rows == m:
        # per-row k-groups; infer gran_k (last group may be partial)
        gran_k = -(-k // cols)
        if gran_k <= 1 and cols >= k:
            return sf[:, :k] if cols >= k else sf.repeat_interleave(1, dim=1)
        return sf.repeat_interleave(gran_k, dim=1)[:, :k]
    if m % rows == 0 and k % cols == 0:
        gran_m, gran_k = m // rows, k // cols
        return sf.repeat_interleave(gran_m, dim=0).repeat_interleave(gran_k, dim=1)
    raise ValueError(f'Scale factor shape {tuple(sf.shape)} incompatible '
                     f'with operand ({m}, {k})')


def dequantize_pair(operand: TensorPair, compute_dtype: torch.dtype) -> torch.Tensor:
    """Dequantize an ``(data, scale)`` pair to ``compute_dtype``.

    The FP8-to-FP32 conversion is exact; rounding to the compute dtype happens
    once, at the end (BF16 tensor-core path) or not at all (FP32 path).
    """
    data, sf = operand
    x = data.to(torch.float32)
    m, k = x.shape[-2], x.shape[-1]
    scale = _expand_sf(sf, m, k)
    return (x * scale).to(compute_dtype)


def _check_operand_pair(operand: TensorOrPair, name: str) -> TensorPair:
    if isinstance(operand, tuple):
        data, sf = operand
        gated.check_not_fp4(data, name)
        return data, sf
    gated.check_not_fp4(operand, name)
    raise TypeError(
        f'{name} must be an (data, scale) pair for quantized GEMM entry '
        f'points; got a plain tensor of dtype {operand.dtype}')


def _check_bf16_operand(operand, name: str) -> torch.Tensor:
    if isinstance(operand, tuple):
        raise TypeError(f'{name} must be a plain tensor for BF16 GEMM entry '
                        'points')
    gated.check_not_fp4(operand, name)
    return operand


# ---------------------------------------------------------------------------
# Core matmul with epilogue
# ---------------------------------------------------------------------------

def _apply_epilogue(result: torch.Tensor, d: torch.Tensor,
                    c: Optional[torch.Tensor], alpha: Optional[float],
                    epilogue) -> torch.Tensor:
    """result = alpha * (a @ b) + c, written into ``d`` (aliasing-safe)."""
    out = result
    if alpha is not None:
        out = out * alpha
    if epilogue is not None:
        out = epilogue.apply(out)
    if c is not None:
        out = out + c
    if d.data_ptr() == out.data_ptr() and d.dtype == out.dtype:
        return out
    d.copy_(out)
    return d


def _normalize_orientation(data: torch.Tensor, sf: torch.Tensor, role: str,
                           orientation: str):
    """Normalize an operand to the canonical ``(rows, k)`` layout so that
    every orientation reduces to ``d = A_eff @ B_eff.T``.

    Stored layouts (upstream convention):
      * nt: a ``(m, k)``, b ``(n, k)``          -- already canonical;
      * nn: a ``(m, k)``, b ``(k, n)``          -- b transposed; its SF comes
        from a per-channel cast of ``(k, n)`` as ``(k_groups, n)`` and is
        transposed along with the data;
      * tn: a ``(k, m)``, b ``(k, n)``          -- both transposed; a's SF
        ``(m, k_groups)`` already matches the canonical ``(m, k)`` rows;
      * tt: a ``(k, m)``, b ``(k, n)``          -- as tn.
    """
    if role == 'a':
        if orientation in ('tn', 'tt'):
            return data.mT, sf
        return data, sf
    # role == 'b'
    if orientation in ('nn', 'tt'):
        k, n = data.shape
        eff = data.mT                                  # (n, k)
        # The SF of the (k, n) storage may be transposed along with the data
        # (per-column / block layouts).  Prefer the orientation that is
        # shape-compatible with the canonical (n, k) operand *and* uses
        # plausible granularities; both-fit cases resolve by plausibility.
        if sf.dim() == 2:
            cand_t = sf.mT
            fits, fits_t = _sf_fits(sf, n, k), _sf_fits(cand_t, n, k)
            plausible, plausible_t = (_sf_granularity_plausible(sf, n, k),
                                      _sf_granularity_plausible(cand_t, n, k))
            if plausible_t and not plausible:
                sf = cand_t
            elif not (fits or fits_t):
                sf = cand_t  # best effort: transposed
        return eff, sf
    return data, sf


def _gemm_quantized(a: TensorOrPair, b: TensorOrPair, d: torch.Tensor,
                    orientation: str,
                    c: Optional[torch.Tensor] = None,
                    recipe: Optional[Tuple[int, int, int]] = None,
                    recipe_a: Optional[Tuple[int, int]] = None,
                    recipe_b: Optional[Tuple[int, int]] = None,
                    compiled_dims: str = 'nk',
                    disable_ue8m0_cast: bool = False,
                    alpha: Optional[float] = None,
                    epilogue=None,
                    backend: Optional[str] = None) -> torch.Tensor:
    backend = runtime.resolve_backend(backend)
    compute_dtype = runtime.compute_dtype_for_backend(backend)
    a_data, a_sf = _check_operand_pair(a, 'a')
    b_data, b_sf = _check_operand_pair(b, 'b')
    if recipe is not None:
        # recipe = (gran_a_m, gran_b_m, gran_k); validated against SF shapes
        # by the expander; recorded for diagnostics.
        logger.debug('fp8 gemm recipe=%s orientation=%s', recipe, orientation)
    a_data, a_sf = _normalize_orientation(a_data, a_sf, 'a', orientation)
    b_data, b_sf = _normalize_orientation(b_data, b_sf, 'b', orientation)
    a_deq = dequantize_pair((a_data, a_sf), compute_dtype)
    b_deq = dequantize_pair((b_data, b_sf), compute_dtype)
    result = torch.matmul(a_deq, b_deq.mT)   # canonical: d = A @ B.T
    if result.dtype != d.dtype:
        result = result.to(d.dtype)
    return _apply_epilogue(result, d, c, alpha, epilogue)


def _deepjit_bf16_nt(a: torch.Tensor, b: torch.Tensor,
                     d: torch.Tensor) -> Optional[torch.Tensor]:
    """Run a canonical A@B.T BF16 matmul on the deep_jit HPCC extension.

    Returns None when the extension, the dtypes or the shape are not
    eligible, so the caller can fall back to torch.
    """
    if not runtime._deepjit_available():
        return None
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or \
            d.dtype != torch.bfloat16:
        return None
    if not (a.is_cuda and b.is_cuda and d.is_cuda):
        return None
    if a.dim() != 2 or b.dim() != 2:
        return None
    m, k = a.shape
    n, k2 = b.shape
    if k != k2 or tuple(d.shape) != (m, n):
        return None
    if not (a.is_contiguous() and b.is_contiguous() and d.is_contiguous()):
        return None
    # Kernel tile alignment: 128x128x32 is the finest specialization.
    if m % 128 or n % 128 or k % 32:
        return None
    try:
        import deep_jit
        deep_jit.bf16_gemm_nt(a, b, d)
        return d
    except Exception:
        return None


def _gemm_bf16_impl(a, b, d: torch.Tensor, orientation: str,
                    c: Optional[torch.Tensor] = None,
                    compiled_dims: str = 'nk',
                    alpha: Optional[float] = None,
                    epilogue=None,
                    backend: Optional[str] = None) -> torch.Tensor:
    a = _check_bf16_operand(a, 'a')
    b = _check_bf16_operand(b, 'b')
    resolved = runtime.resolve_backend(backend)
    # Stored layouts (upstream convention):
    #   nt: a (m,k), b (n,k)  -> d = a @ b.T
    #   nn: a (m,k), b (k,n)  -> d = a @ b
    #   tn: a (k,m), b (n,k)  -> d = a.T @ b.T
    #   tt: a (k,m), b (k,n)  -> d = a.T @ b
    if resolved == runtime.BACKEND_DEEPJIT and alpha is None and c is None \
            and epilogue is None:
        if orientation == 'nt':
            an, bn = a, b
        elif orientation == 'nn':
            an, bn = a, b.mT
        elif orientation == 'tn':
            an, bn = a.mT, b
        else:  # 'tt'
            an, bn = a.mT, b.mT
        out = _deepjit_bf16_nt(an.contiguous(), bn.contiguous(), d)
        if out is not None:
            return out
        # Fall through to torch when ineligible.
    if orientation == 'nt':
        result = torch.matmul(a, b.mT)
    elif orientation == 'nn':
        result = torch.matmul(a, b)
    elif orientation == 'tn':
        result = torch.matmul(a.mT, b.mT)
    elif orientation == 'tt':
        result = torch.matmul(a.mT, b)
    else:
        raise ValueError(f'Unknown orientation {orientation!r}')
    if result.dtype != d.dtype:
        result = result.to(d.dtype)
    return _apply_epilogue(result, d, c, alpha, epilogue)


def _gemm_bf16(a, b, d: torch.Tensor, orientation: str,
               c: Optional[torch.Tensor] = None,
               compiled_dims: str = 'nk',
               alpha: Optional[float] = None,
               epilogue=None,
               backend: Optional[str] = None) -> torch.Tensor:
    return _gemm_bf16_impl(a, b, d, orientation, c=c, compiled_dims=compiled_dims,
                           alpha=alpha, epilogue=epilogue, backend=backend)


# ---------------------------------------------------------------------------
# Public GEMM APIs (upstream signatures + the Mars ``backend`` override)
# ---------------------------------------------------------------------------

def _make_gemm_api(orientation: str):
    def api(a, b, d, c=None, recipe=None, recipe_a=None, recipe_b=None,
            compiled_dims='nk', disable_ue8m0_cast=False, alpha=None,
            epilogue=None, backend=None):
        if isinstance(a, tuple) or isinstance(b, tuple):
            return _gemm_quantized(a, b, d, orientation, c=c, recipe=recipe,
                                   recipe_a=recipe_a, recipe_b=recipe_b,
                                   compiled_dims=compiled_dims,
                                   disable_ue8m0_cast=disable_ue8m0_cast,
                                   alpha=alpha, epilogue=epilogue,
                                   backend=backend)
        return _gemm_bf16(a, b, d, orientation, c=c,
                          compiled_dims=compiled_dims, alpha=alpha,
                          epilogue=epilogue)
    api.__name__ = f'gemm_{orientation}'
    return api


fp8_fp4_gemm_nt = _make_gemm_api('nt')
fp8_fp4_gemm_nn = _make_gemm_api('nn')
fp8_fp4_gemm_tn = _make_gemm_api('tn')
fp8_fp4_gemm_tt = _make_gemm_api('tt')

# Upstream alias names
def fp4_gemm_nt(*args, **kwargs):
    # FP4-only entry point: the current Mars GPU generation has no FP4
    # tensor-core hardware, so this surface is honestly gated (the FP8 and
    # BF16 paths below are the supported operand formats).
    gated.raise_fp4_unsupported('fp4_gemm_nt')


fp8_gemm_nt = fp8_fp4_gemm_nt
fp8_gemm_nn = fp8_fp4_gemm_nn
fp8_gemm_tn = fp8_fp4_gemm_tn
fp8_gemm_tt = fp8_fp4_gemm_tt


def bf16_gemm_nt(a, b, d, c=None, compiled_dims='nk', alpha=None, epilogue=None,
                 backend=None):
    return _gemm_bf16(a, b, d, 'nt', c=c, compiled_dims=compiled_dims,
                      alpha=alpha, epilogue=epilogue, backend=backend)


def bf16_gemm_nn(a, b, d, c=None, compiled_dims='nk', alpha=None, epilogue=None,
                 backend=None):
    return _gemm_bf16(a, b, d, 'nn', c=c, compiled_dims=compiled_dims,
                      alpha=alpha, epilogue=epilogue, backend=backend)


def bf16_gemm_tn(a, b, d, c=None, compiled_dims='mn', alpha=None, epilogue=None,
                 backend=None):
    return _gemm_bf16(a, b, d, 'tn', c=c, compiled_dims=compiled_dims,
                      alpha=alpha, epilogue=epilogue, backend=backend)


def bf16_gemm_tt(a, b, d, c=None, compiled_dims='mn', alpha=None, epilogue=None,
                 backend=None):
    return _gemm_bf16(a, b, d, 'tt', c=c, compiled_dims=compiled_dims,
                      alpha=alpha, epilogue=epilogue, backend=backend)


# ---------------------------------------------------------------------------
# M-grouped GEMMs
# ---------------------------------------------------------------------------

def m_grouped_fp8_fp4_gemm_nt_contiguous(a, b, d, grouped_layout,
                                         recipe=None, recipe_a=None,
                                         recipe_b=None, compiled_dims='nk',
                                         disable_ue8m0_cast=False,
                                         use_psum_layout=False,
                                         ensure_zero_padding=True,
                                         epilogue=None, backend=None):
    """Contiguous grouped GEMM: rows of ``a``/``d`` belong to the group given
    by ``grouped_layout`` (``-1`` marks padding rows)."""
    if use_psum_layout:
        gated.raise_psum_layout_unsupported('m_grouped contiguous')
    backend = runtime.resolve_backend(backend)
    compute_dtype = runtime.compute_dtype_for_backend(backend)
    a_data, a_sf = _check_operand_pair(a, 'a')
    b_data, b_sf = _check_operand_pair(b, 'b')
    layout = grouped_layout.to(torch.long)
    m_total, k = a_data.shape
    num_groups = b_data.size(0)
    n = b_data.size(1)
    a_deq = _grouped_sf_dequant_1d(a_data, a_sf, layout, num_groups, m_total, k, compute_dtype)
    b_deq = _grouped_bsf_dequant(b_data, b_sf, num_groups, n, k, compute_dtype)
    for i in range(num_groups):
        rows = (layout == i).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            continue
        out = torch.matmul(a_deq[rows], b_deq[i].mT)
        d[rows] = out.to(d.dtype)
    if ensure_zero_padding:
        pad = layout < 0
        if pad.any():
            d[pad] = 0
    if epilogue is not None:
        raise TypeError('Custom epilogues are unsupported for grouped GEMMs')
    return d


def _grouped_sf_dequant_1d(data, sf, layout, num_groups, m_total, k, compute_dtype):
    """Dequantize contiguous-layout A: SF either per-row (m_total, kg) or
    per-block with group dim."""
    sf = _unpack_sf(sf)
    x = data.to(torch.float32)
    if sf.dim() == 2 and sf.size(0) == m_total:
        scale = _expand_sf(sf, m_total, k)
        return (x * scale).to(compute_dtype)
    if sf.dim() == 3 and sf.size(0) == num_groups:
        # block SF per group: (G, ceil(M_g/gran), kg) -- expand per group span
        out = torch.empty((m_total, k), dtype=torch.float32, device=data.device)
        for i in range(num_groups):
            rows = (layout == i).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            out[rows] = x[rows] * _expand_sf(sf[i], rows.numel(), k)
        return out.to(compute_dtype)
    raise ValueError(f'Contiguous grouped scale factor shape '
                     f'{tuple(sf.shape)} incompatible with ({m_total}, {k})')


def _grouped_bsf_dequant(data, sf, num_groups, n, k, compute_dtype):
    sf = _unpack_sf(sf)
    x = data.to(torch.float32)
    if sf.dim() == 3 and sf.size(0) == num_groups:
        out = torch.empty((num_groups, n, k), dtype=torch.float32, device=data.device)
        for i in range(num_groups):
            out[i] = x[i] * _expand_sf(sf[i], n, k)
        return out.to(compute_dtype)
    if sf.dim() == 2:
        return (x * _expand_sf(sf, n, k)[None]).to(compute_dtype)
    raise ValueError(f'Grouped scale factor shape {tuple(sf.shape)} '
                     f'incompatible with {(num_groups, n, k)}')


def m_grouped_fp8_fp4_gemm_nn_contiguous(a, b, d, grouped_layout,
                                         recipe=None, recipe_a=None,
                                         recipe_b=None, compiled_dims='nk',
                                         disable_ue8m0_cast=False,
                                         use_psum_layout=False,
                                         ensure_zero_padding=True,
                                         epilogue=None, backend=None):
    if use_psum_layout:
        gated.raise_psum_layout_unsupported('m_grouped nn contiguous')
    # Reuse the nt machinery by transposing b logically: d = a @ b, with
    # b stored (G, K, N) -> treat as (G, N, K) via transpose per group.
    a_data, a_sf = _check_operand_pair(a, 'a')
    b_data, b_sf = _check_operand_pair(b, 'b')
    b_t = b_data.mT  # (G, N, K) view
    return m_grouped_fp8_fp4_gemm_nt_contiguous(
        (a_data, a_sf), (b_t, b_sf), d, grouped_layout,
        recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b,
        compiled_dims=compiled_dims,
        disable_ue8m0_cast=disable_ue8m0_cast,
        use_psum_layout=use_psum_layout,
        ensure_zero_padding=ensure_zero_padding, epilogue=epilogue,
        backend=backend)


def m_grouped_fp8_fp4_gemm_nt_masked(a, b, d, masked_m, expected_m,
                                     recipe=None, recipe_a=None,
                                     recipe_b=None, compiled_dims='nk',
                                     disable_ue8m0_cast=False,
                                     epilogue=None, backend=None):
    """Masked grouped GEMM: group ``i`` computes rows ``[0, masked_m[i])`` of
    its own ``(max_m, k)`` slab."""
    backend = runtime.resolve_backend(backend)
    compute_dtype = runtime.compute_dtype_for_backend(backend)
    a_data, a_sf = _check_operand_pair(a, 'a')
    b_data, b_sf = _check_operand_pair(b, 'b')
    g, max_m, k = a_data.shape
    n = b_data.size(1)
    masked = masked_m.to(torch.long)
    a_deq_full = a_data.to(torch.float32)
    b_deq = _grouped_bsf_dequant(b_data, b_sf, g, n, k, compute_dtype)
    for i in range(g):
        mi = int(masked[i].item())
        if mi <= 0:
            continue
        sf_i = _unpack_sf(a_sf[i]) if a_sf.dim() == 3 else _unpack_sf(a_sf)
        # Expand over the full slab (SF covers the padded slab), then slice.
        scale = _expand_sf(sf_i, max_m, k)[:mi]
        a_slab = a_deq_full[i, :mi]
        out = torch.matmul((a_slab * scale).to(compute_dtype), b_deq[i].mT)
        d[i, :mi] = out.to(d.dtype)
    return d


# Upstream alias names
fp8_m_grouped_gemm_nt_masked = m_grouped_fp8_fp4_gemm_nt_masked
m_grouped_fp8_gemm_nt_contiguous = m_grouped_fp8_fp4_gemm_nt_contiguous
m_grouped_fp8_gemm_nn_contiguous = m_grouped_fp8_fp4_gemm_nn_contiguous
m_grouped_fp8_gemm_nt_masked = m_grouped_fp8_fp4_gemm_nt_masked


def m_grouped_fp4_gemm_nt_contiguous(*args, **kwargs):
    # FP4-only entry point: gated on the hardware FP4 gap (see fp4_gemm_nt).
    gated.raise_fp4_unsupported('m_grouped_fp4_gemm_nt_contiguous')


def m_grouped_fp4_gemm_nt_masked(*args, **kwargs):
    # FP4-only entry point: gated on the hardware FP4 gap (see fp4_gemm_nt).
    gated.raise_fp4_unsupported('m_grouped_fp4_gemm_nt_masked')


# ---------------------------------------------------------------------------
# BF16 grouped GEMMs
# ---------------------------------------------------------------------------

def m_grouped_bf16_gemm_nt_contiguous(a, b, d, grouped_layout,
                                      compiled_dims='nk',
                                      use_psum_layout=False,
                                      ensure_zero_padding=True,
                                      epilogue=None, **ignored):
    if use_psum_layout:
        gated.raise_psum_layout_unsupported('m_grouped bf16 contiguous')
    layout = grouped_layout.to(torch.long)
    m_total, k = a.shape
    num_groups = b.size(0)
    for i in range(num_groups):
        rows = (layout == i).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            continue
        d[rows] = torch.matmul(a[rows], b[i].mT).to(d.dtype)
    if ensure_zero_padding:
        pad = layout < 0
        if pad.any():
            d[pad] = 0
    return d


def m_grouped_bf16_gemm_nn_contiguous(a, b, d, grouped_layout,
                                      compiled_dims='nk',
                                      use_psum_layout=False,
                                      ensure_zero_padding=True,
                                      epilogue=None, **ignored):
    if use_psum_layout:
        gated.raise_psum_layout_unsupported('m_grouped bf16 nn contiguous')
    return m_grouped_bf16_gemm_nt_contiguous(
        a, b.mT, d, grouped_layout, compiled_dims=compiled_dims,
        use_psum_layout=use_psum_layout,
        ensure_zero_padding=ensure_zero_padding, epilogue=epilogue)


def m_grouped_bf16_gemm_nt_masked(a, b, d, masked_m, expected_m,
                                  compiled_dims='nk', epilogue=None, **ignored):
    g, max_m, k = a.shape
    n = b.size(1)
    masked = masked_m.to(torch.long)
    for i in range(g):
        mi = int(masked[i].item())
        if mi <= 0:
            continue
        d[i, :mi] = torch.matmul(a[i, :mi], b[i].mT).to(d.dtype)
    return d


def k_grouped_bf16_gemm_tn_contiguous(*args, **kwargs):
    gated.raise_k_grouped_unsupported()


# Upstream alias name (parity with the fp8 grouped alias).
bf16_m_grouped_gemm_nt_masked = m_grouped_bf16_gemm_nt_masked


# ---------------------------------------------------------------------------
# FP4-only / k-grouped / cuBLASLt entry points: honest gating
# ---------------------------------------------------------------------------

def k_grouped_fp8_gemm_nt_contiguous(*args, **kwargs):
    gated.raise_k_grouped_unsupported()


def k_grouped_fp8_gemm_tn_contiguous(*args, **kwargs):
    gated.raise_k_grouped_unsupported()


def k_grouped_fp4_gemm_nt_contiguous(*args, **kwargs):
    gated.raise_k_grouped_unsupported()


def cublaslt_gemm_nt(a, b, d, c=None, **kwargs):
    """cuBLASLt-named entry point; on this stack it runs the torch-backed
    GEMM path (the name is kept for reference-compatibility)."""
    if isinstance(a, tuple) or isinstance(b, tuple):
        return _gemm_quantized(a, b, d, 'nt', c=c, **kwargs)
    return _gemm_bf16(a, b, d, 'nt', c=c, **kwargs)


def cublaslt_gemm_nn(a, b, d, c=None, **kwargs):
    if isinstance(a, tuple) or isinstance(b, tuple):
        return _gemm_quantized(a, b, d, 'nn', c=c, **kwargs)
    return _gemm_bf16(a, b, d, 'nn', c=c, **kwargs)


def cublaslt_gemm_tn(a, b, d, c=None, **kwargs):
    if isinstance(a, tuple) or isinstance(b, tuple):
        return _gemm_quantized(a, b, d, 'tn', c=c, **kwargs)
    return _gemm_bf16(a, b, d, 'tn', c=c, **kwargs)


def cublaslt_gemm_tt(a, b, d, c=None, **kwargs):
    if isinstance(a, tuple) or isinstance(b, tuple):
        return _gemm_quantized(a, b, d, 'tt', c=c, **kwargs)
    return _gemm_bf16(a, b, d, 'tt', c=c, **kwargs)


def cublaslt_nvfp4_gemm_nt(*args, **kwargs):
    gated.raise_fp4_unsupported('cublaslt_nvfp4_gemm_nt')


def batched_syrk(*args, **kwargs):
    gated.raise_unsupported('batched_syrk')


def batched_symm(*args, **kwargs):
    gated.raise_unsupported('batched_symm')


# ---------------------------------------------------------------------------
# Einsum kernels (hardcoded expression set, upstream parity)
# ---------------------------------------------------------------------------

_EINSUM_EXPRS = ('bmk,bnk->mn', 'bhr,hdr->bhd', 'bhd,hdr->bhr', 'bhd,bhr->hdr')


def _einsum_compute(expr: str, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # FP32 evaluation of the hardcoded expression set (upstream kernels
    # evaluate BF16 inputs on BF16 tensor cores; FP32 evaluation is strictly
    # more accurate and within the verification gates).
    if expr == 'bmk,bnk->mn':
        return torch.bmm(a.float(), b.float().mT).sum(0)
    if expr in ('bhr,hdr->bhd', 'bhd,hdr->bhr', 'bhd,bhr->hdr'):
        return torch.einsum(expr, a.float(), b.float())
    gated.raise_unsupported(f'einsum expression {expr!r}')


def einsum(expr: str, a: torch.Tensor, b: torch.Tensor, d: torch.Tensor,
           c: Optional[torch.Tensor] = None, epilogue=None, **kwargs):
    if expr not in _EINSUM_EXPRS:
        gated.raise_unsupported(f'einsum expression {expr!r}')
    if epilogue is not None:
        raise TypeError('Custom epilogues are unsupported for einsum')
    result = _einsum_compute(expr, a, b)
    if c is not None:
        result = result + c
    d.copy_(result.to(d.dtype))
    return d


def fp8_einsum(expr: str, a: TensorPair, b: TensorPair, d,
               c: Optional[torch.Tensor] = None,
               recipe: Tuple[int, int, int] = (1, 128, 128),
               epilogue=None, backend: Optional[str] = None, **kwargs):
    if expr not in _EINSUM_EXPRS:
        gated.raise_unsupported(f'fp8_einsum expression {expr!r}')
    backend = runtime.resolve_backend(backend)
    compute_dtype = runtime.compute_dtype_for_backend(backend)
    a_data, a_sf = _check_operand_pair(a, 'a')
    b_data, b_sf = _check_operand_pair(b, 'b')
    a_deq = dequantize_pair((a_data, a_sf), compute_dtype)
    b_deq = dequantize_pair((b_data, b_sf), compute_dtype)
    result = _einsum_compute(expr, a_deq, b_deq)
    if isinstance(d, tuple):
        # FP8 output pair (d, sfd): only 'bhr,hdr->bhd' supports it upstream;
        # quantize with per-token block scales.
        gated.raise_fp8_output_pair_unsupported()
    if c is not None:
        result = result + c
    d.copy_(result.to(d.dtype))
    return d