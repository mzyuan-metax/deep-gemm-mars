"""Shared test helpers (adapted from the upstream DeepGEMM test utilities)."""

import torch


def convert_to_fp8(x):
    """Identity passthrough for E4M3 operands (upstream converts FP4->FP8)."""
    data, sf = x
    return data, sf


def per_block_cast_to_fp8_ref(x: torch.Tensor, gran_k: int = 128):
    """Reference block quantization used by the GEMM tests."""
    from deep_gemm.utils.math import per_block_cast_to_fp8
    return per_block_cast_to_fp8(x, use_ue8m0=False, gran_k=gran_k)


def per_token_cast_to_fp8_ref(x: torch.Tensor, gran_k: int = 128):
    from deep_gemm.utils.math import per_token_cast_to_fp8
    return per_token_cast_to_fp8(x, use_ue8m0=False, gran_k=gran_k)