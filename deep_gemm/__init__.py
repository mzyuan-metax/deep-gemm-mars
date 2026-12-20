"""DeepGEMM on the Mars HTHPCC stack.

Source port of the DeepGEMM API surface (upstream: deepseek-ai/DeepGEMM) for
the Mars HTHPCC platform.  Upstream executes FP8 GEMM workloads as JIT-compiled
CUDA templates on FP8 tensor cores; this port preserves the full API contract
(signatures, scale-factor conventions, epilogue semantics) and executes them
through PyTorch tensor-core paths with exact FP8/INT8 dequantization -- see
``deep_gemm.runtime`` for the backend layer and ``deep_gemm.kernels.gated``
for the honestly-gated surfaces (FP4 hardware operands, MegaMoE, ...).
"""

__version__ = '0.5.0'

import atexit
import os

# Runtime state / backend dispatch (replaces the upstream JIT engine)
from .runtime import (
    shutdown,
    set_num_sms,
    get_num_sms,
    set_tc_util,
    get_tc_util,
    set_ignore_compile_dims,
    set_block_size_multiple_of,
    set_pdl,
    get_pdl,
    use_deterministic_algorithms,
    set_compile_mode,
    get_compile_mode,
    resolve_backend,
)

# GEMM kernels (FP8/FP4-alias/BF16, grouped, einsum)
from .kernels.gemm import (
    fp8_fp4_gemm_nt, fp8_fp4_gemm_nn, fp8_fp4_gemm_tn, fp8_fp4_gemm_tt,
    fp4_gemm_nt,
    fp8_gemm_nt, fp8_gemm_nn, fp8_gemm_tn, fp8_gemm_tt,
    m_grouped_fp4_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nn_contiguous,
    m_grouped_fp4_gemm_nt_masked,
    m_grouped_fp8_gemm_nt_masked,
    fp8_m_grouped_gemm_nt_masked,
    k_grouped_fp4_gemm_nt_contiguous,
    k_grouped_fp8_gemm_nt_contiguous,
    k_grouped_fp8_gemm_tn_contiguous,
    bf16_gemm_nt, bf16_gemm_nn, bf16_gemm_tn, bf16_gemm_tt,
    m_grouped_bf16_gemm_nt_contiguous,
    m_grouped_bf16_gemm_nn_contiguous,
    m_grouped_bf16_gemm_nt_masked,
    k_grouped_bf16_gemm_tn_contiguous,
    bf16_m_grouped_gemm_nt_masked,
    einsum,
    fp8_einsum,
    cublaslt_gemm_nt, cublaslt_gemm_nn, cublaslt_gemm_tn, cublaslt_gemm_tt,
    cublaslt_nvfp4_gemm_nt,
    batched_syrk, batched_symm,
)

# Attention (MQA logits) kernels
from .kernels.attention import (
    get_mqa_logits_metadata,
    fp8_fp4_mqa_logits,
    fp8_mqa_logits,
    bf16_mqa_logits,
    int8_mqa_logits,
    get_paged_mqa_logits_metadata,
    fp8_fp4_paged_mqa_logits,
    fp8_paged_mqa_logits,
    bf16_paged_mqa_logits,
    int8_paged_mqa_logits,
    get_sparse_mqa_logits_metadata,
    get_paged_sparse_mqa_logits_metadata,
    fp8_fp4_sparse_mqa_logits,
    fp8_fp4_paged_sparse_mqa_logits,
    int8_paged_sparse_mqa_logits,
)

# Hyperconnection kernels
from .kernels.hyperconnection import (
    tf32_hc_prenorm_gemm,
    mega_mhc,
)

# Gated surfaces (explicit errors, see deep_gemm.kernels.gated)
from .kernels import gated as _gated


def _make_gated(name: str):
    def _gated_api(*args, **kwargs):
        _gated.raise_unsupported(name)
    _gated_api.__name__ = name
    return _gated_api


# MegaMoE family (SM100 symmetric-memory fused MoE): gated.
get_symm_buffer_for_mega_moe = _make_gated('get_symm_buffer_for_mega_moe')
get_symm_buffer_for_mega_moe_inference = _make_gated(
    'get_symm_buffer_for_mega_moe_inference')
transform_weights_for_mega_moe = _make_gated('transform_weights_for_mega_moe')
fp8_fp4_mega_moe = _make_gated('fp8_fp4_mega_moe')
bf16_mega_moe = _make_gated('bf16_mega_moe')
fp8_mega_moe = _make_gated('fp8_mega_moe')
mega_moe_pre_dispatch = _make_gated('mega_moe_pre_dispatch')
mega_moe_pre_dispatch_sm90 = _make_gated('mega_moe_pre_dispatch_sm90')
get_block_m_for_mega_moe_inference = _make_gated(
    'get_block_m_for_mega_moe_inference')
bf16_mega_gate = _make_gated('bf16_mega_gate')


class MegaMoEInferenceSymmetricBuffer:
    """Gated placeholder: symmetric-memory buffers do not exist on this
    stack; construction raises."""

    def __init__(self, *args, **kwargs):
        _gated.raise_unsupported('MegaMoEInferenceSymmetricBuffer')


# Experimental kernels: gated.
class _Experimental:
    def __getattr__(self, name):
        _gated.raise_unsupported(f'experimental.{name}')


experimental = _Experimental()


# Epilogue classes (the subset with well-defined deterministic semantics)
class Epilogue:
    """Base class for GEMM epilogues (``deep_gemm.epilogue.X``)."""


class Identity(Epilogue):
    def apply(self, x):
        return x


class Alpha(Epilogue):
    def __init__(self, alpha):
        self.alpha = float(alpha)

    def apply(self, x):
        return x * self.alpha


class FP8CastWithClamp(Epilogue):
    """Unclamped FP8 cast epilogue placeholder: raising FP8 outputs from GEMM
    are SM100-only upstream; gated here."""

    def __init__(self, *args, **kwargs):
        _gated.raise_fp8_output_pair_unsupported()

    def apply(self, x):
        raise NotImplementedError


class BF16StochasticRounding(Epilogue):
    def __init__(self, *args, **kwargs):
        _gated.raise_unsupported('BF16StochasticRounding epilogue')

    def apply(self, x):
        raise NotImplementedError


class FP8StochasticRounding(Epilogue):
    def __init__(self, *args, **kwargs):
        _gated.raise_unsupported('FP8StochasticRounding epilogue')

    def apply(self, x):
        raise NotImplementedError


class _EpilogueModule:
    Epilogue = Epilogue
    Identity = Identity
    Alpha = Alpha
    FP8CastWithClamp = FP8CastWithClamp
    BF16StochasticRounding = BF16StochasticRounding
    FP8StochasticRounding = FP8StochasticRounding


epilogue = _EpilogueModule()


# Locality domains: a single (unlocalized) domain on this stack.
class _LocalityDomain:
    @staticmethod
    def get_num_locality_domains() -> int:
        return 1

    @staticmethod
    def is_localization_available() -> bool:
        return False

    @staticmethod
    def localize(x):
        return x

    @staticmethod
    def is_localized() -> bool:
        return False

    @staticmethod
    def destroy_localizer() -> None:
        return None


locality_domain = _LocalityDomain()
get_num_locality_domains = _LocalityDomain.get_num_locality_domains
is_localization_available = _LocalityDomain.is_localization_available
localize = _LocalityDomain.localize
is_localized = _LocalityDomain.is_localized
destroy_localizer = _LocalityDomain.destroy_localizer


# Utilities and testing helpers (upstream import order; no star import of
# `testing` -- it would shadow the `utils` package with `testing.utils`).
from . import utils
from .utils import *  # noqa: F401,F403
from . import testing

# Legacy Triton kernels for A100: not applicable to this stack (the port
# executes through tensor-core paths on every supported Mars GPU generation).
try:
    from . import legacy  # noqa: F401
except ImportError:
    pass

# Parity no-op for the upstream atexit shutdown hook.
atexit.register(shutdown)