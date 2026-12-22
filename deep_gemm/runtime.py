"""Runtime state, backend dispatch and the JIT-replacement layer.

Upstream DeepGEMM compiles CUDA templates at run time with nvcc and executes
them on FP8 tensor cores.  The Mars HTHPCC stack has no FP8 tensor-core path
on the current Mars GPU generation, and the offline build toolchain cannot
translate FP8 tensor-core PTX, so this port replaces the JIT engine with a
direct execution layer on top of PyTorch (hcBLAS-backed) and the optional
``hctlassEx`` native GEMM package:

* ``torch_bf16``  (default)  FP8 operands are dequantized exactly to FP32 and
  evaluated through BF16 tensor-core matmuls with FP32 accumulation inside
  the matmul; the output is cast to the destination dtype.
* ``torch_fp32``  high-precision mode used for strict semantic verification:
  FP32 dequantization + FP32 matmul (error at FP32 accumulation level only).
* ``hctlassEx``   dispatch INT8 GEMM workloads to the vendor-native
  ``hctlassEx`` package when it is importable; FP8 workloads still fall back
  to the BF16 path because the native package has no FP8 entry points.
* ``deepjit``     route BF16 GEMM workloads through the ``deep_jit`` HPCC
  extension (JIT-compiled Mars BF16 GEMM kernels from the deepjit-mars
  package), falling back to ``torch_bf16`` when the extension is absent.

The "compile" surface (``set_compile_mode`` / ``get_compile_mode`` /
``compiled_dims`` arguments) is preserved for API compatibility; there is
nothing to compile, so it only records state.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

BACKEND_TORCH_BF16 = 'torch_bf16'
BACKEND_TORCH_FP32 = 'torch_fp32'
BACKEND_HCTLASSEX = 'hctlassEx'
BACKEND_DEEPJIT = 'deepjit'
_VALID_BACKENDS = (BACKEND_TORCH_BF16, BACKEND_TORCH_FP32, BACKEND_HCTLASSEX,
                   BACKEND_DEEPJIT)

_state = {
    'num_sms': None,
    'tc_util': 100,
    'pdl': False,
    'deterministic': False,
    'ignore_compile_dims': False,
    'block_size_multiple_of': 1,
    'compile_mode': 'always',
    'mk_alignment_for_contiguous_layout': 4,
}


def _default_num_sms() -> int:
    env = os.environ.get('DG_NUM_SMS')
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        sms = getattr(props, 'multi_processor_count', 0)
        if sms and sms > 0:
            return int(sms)
    except Exception:
        pass
    return 64


def shutdown() -> None:
    """Upstream-parity no-op: there are no native handles to release."""
    return None


def set_num_sms(new_num_sms: int) -> None:
    assert new_num_sms > 0
    _state['num_sms'] = int(new_num_sms)


def get_num_sms() -> int:
    if _state['num_sms'] is None:
        _state['num_sms'] = _default_num_sms()
    return _state['num_sms']


def set_tc_util(new_tc_util: int) -> None:
    _state['tc_util'] = int(new_tc_util)


def get_tc_util() -> int:
    return _state['tc_util']


def set_pdl(new_enable_pdl: bool) -> None:
    _state['pdl'] = bool(new_enable_pdl)


def get_pdl() -> bool:
    return _state['pdl']


def use_deterministic_algorithms(enabled: bool) -> None:
    _state['deterministic'] = bool(enabled)


def is_deterministic() -> bool:
    return _state['deterministic']


def set_ignore_compile_dims(new_value: bool) -> None:
    _state['ignore_compile_dims'] = bool(new_value)


def set_block_size_multiple_of(new_value) -> None:
    _state['block_size_multiple_of'] = new_value


def set_compile_mode(mode: str) -> None:
    _state['compile_mode'] = str(mode)


def get_compile_mode() -> str:
    return _state['compile_mode']


def set_mk_alignment_for_contiguous_layout(new_value: int) -> None:
    _state['mk_alignment_for_contiguous_layout'] = int(new_value)


def get_mk_alignment_for_contiguous_layout() -> int:
    return _state['mk_alignment_for_contiguous_layout']


def get_theoretical_mk_alignment_for_contiguous_layout() -> int:
    return 4


def _hctlassEx_available() -> bool:
    try:
        import hctlassEx  # noqa: F401
        return True
    except ImportError:
        return False


def _deepjit_available() -> bool:
    try:
        import deep_jit  # noqa: F401
        return hasattr(deep_jit, 'bf16_gemm_nt')
    except ImportError:
        return False


def resolve_backend(backend: Optional[str] = None) -> str:
    """Resolve the requested execution backend.

    ``None``/``'auto'`` mirrors the reference integration on the Mars stack:
    prefer ``hctlassEx`` when the native package is importable, otherwise use
    the BF16 torch path.
    """
    if backend is None or backend == 'auto':
        if _hctlassEx_available():
            return BACKEND_HCTLASSEX
        return BACKEND_TORCH_BF16
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f'Unknown DeepGEMM backend {backend!r}; expected one of '
            f'{_VALID_BACKENDS} or "auto"')
    if backend == BACKEND_HCTLASSEX and not _hctlassEx_available():
        raise RuntimeError(
            "Backend 'hctlassEx' was requested but the 'hctlassEx' package "
            'is not installed')
    if backend == BACKEND_DEEPJIT and not _deepjit_available():
        raise RuntimeError(
            "Backend 'deepjit' was requested but the 'deep_jit' extension "
            'is not installed')
    return backend


def compute_dtype_for_backend(backend: str) -> torch.dtype:
    backend = resolve_backend(backend)
    if backend == BACKEND_TORCH_FP32:
        return torch.float32
    # torch_bf16 and hctlassEx FP8 fallback both evaluate on BF16 tensor cores.
    return torch.bfloat16


def is_hpcc_stack() -> bool:
    """True when running inside the Mars HTHPCC PyTorch build."""
    return 'hpcc' in getattr(torch, '__version__', '') or \
        'hpcc' in getattr(torch.version, 'cuda', '' or '')