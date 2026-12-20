"""Scale-factor layout helpers for the Mars HTHPCC stack.

The reference CUDA stack uses TMA (Tensor Memory Accelerator) aligned scale
layouts on SM90+/SM100+.  The Mars GPU has no TMA, and the reference
integration on this stack consumes the *native* scale layout (no repacking),
so the TMA-aligned helpers here are identity-preserving pass-throughs kept
for API compatibility.  ``transform_sf_into_required_layout`` normalizes a
scale-factor tensor into the layout the kernels of this port consume.
"""

import torch
from typing import Optional

from .. import runtime


def get_tma_aligned_size(x: int, alignment: int = 4) -> int:
    """No-TMA stack: the aligned size is the native size (alignment kept for
    API parity; callers that need the historical value can compute it)."""
    return x


def get_mn_major_tma_aligned_tensor(sf: torch.Tensor) -> torch.Tensor:
    """Return the scale layout required by the active DeepGEMM backend.

    On this stack the answer is always the native layout (identity)."""
    return sf


def get_mn_major_tma_aligned_packed_ue8m0_tensor(sf: torch.Tensor) -> torch.Tensor:
    """Packed-UE8M0 scale layout without TMA padding: native layout."""
    return sf


def get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor(sf: torch.Tensor) -> torch.Tensor:
    return sf


# Aliases (upstream parity)
get_m_alignment_for_contiguous_layout = runtime.get_mk_alignment_for_contiguous_layout
get_k_alignment_for_contiguous_layout = runtime.get_mk_alignment_for_contiguous_layout
get_theoretical_mk_alignment_for_contiguous_layout = \
    runtime.get_theoretical_mk_alignment_for_contiguous_layout
set_mk_alignment_for_contiguous_layout = runtime.set_mk_alignment_for_contiguous_layout
get_mk_alignment_for_contiguous_layout = runtime.get_mk_alignment_for_contiguous_layout


def transform_sf_into_required_layout(sf: torch.Tensor,
                                      gran_k: int = 128,
                                      layout: Optional[str] = None) -> torch.Tensor:
    """Normalize a scale-factor tensor into the layout consumed by the GEMM
    kernels of this port.

    The kernels read SF tensors with the native (row, k-group) semantics and
    transparently unpack packed-UE8M0 (int32/uint8) encodings, so the required
    layout is the input layout itself; packed inputs are normalized to FP32 so
    downstream shape checks see a single representation.
    """
    from .math import unpack_ue8m0_from_int
    if sf.dtype in (torch.int32, torch.uint8, torch.int8):
        return unpack_ue8m0_from_int(sf.contiguous())
    return sf