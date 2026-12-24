"""Platform dispatch and honest-gating verification (Mars HTHPCC stack).

Covers the platform-specific behaviour that the framework integrations rely
on but that the numerical suites do not exercise:

  * backend resolution semantics -- ``auto``/``None`` mirror the reference
    integration (prefer ``hctlassEx`` when importable, else ``torch_bf16``);
    an explicit request for an unavailable backend raises instead of
    silently downgrading;
  * FP8 software-execution honesty -- the current Mars GPU generation has no
    FP8 tensor cores, so FP8 GEMM runs through exact dequantization +
    BF16/FP32 matmul; the semantic track (vs the FP32 dequantized reference)
    must stay at FP32-accumulation level on the ``torch_fp32`` backend;
  * gating surfaces raise with concrete, actionable reasons (FP4 hardware
    operands, MegaMoE family, k-grouped, batched_syrk/symm, sparse MQA
    contiguous form, stochastic-rounding / FP8-output epilogues);
  * single-locality-domain semantics (no localization on this stack).

Run standalone (one of the mars/tests/run_all.sh steps):

    python mars/tests/test_mars_platform.py

Conditions: Mars GPU visible (``CUDA_VISIBLE_DEVICES``), Mars HTHPCC torch
with ``HPCC_PATH`` exported (run_all.sh does both automatically), and the
``deep_gemm`` package importable (installed wheel or repo root on sys.path).
"""

import os
import sys

# HPCC_PATH must precede `import torch` on the Mars stack (torch decides its
# device backend from the environment at import time).
os.environ.setdefault('HPCC_PATH', '/opt/hpcc')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                '..', '..')))

import torch  # noqa: E402

import deep_gemm  # noqa: E402
from deep_gemm import runtime  # noqa: E402
from deep_gemm.kernels import gated  # noqa: E402
from deep_gemm.testing import assert_check, calc_diff  # noqa: E402
from deep_gemm.utils.math import (  # noqa: E402
    per_token_cast_to_fp8, per_block_cast_to_fp8, per_token_cast_to_fp4)


def test_backend_resolution():
    print('Backend resolution semantics:')
    # auto / None mirror the reference integration: hctlassEx when
    # importable, torch_bf16 otherwise.
    expected_auto = (runtime.BACKEND_HCTLASSEX
                     if runtime._hctlassEx_available()
                     else runtime.BACKEND_TORCH_BF16)
    assert_check(runtime.resolve_backend(None) == expected_auto,
                 f'auto(None) -> {runtime.resolve_backend(None)}')
    assert_check(runtime.resolve_backend('auto') == expected_auto,
                 "auto('auto') mismatch")
    print(f' > auto/None -> {expected_auto} OK')

    # Explicit requests for an unavailable backend must raise (no silent
    # downgrade); an invalid name must raise ValueError.
    try:
        deep_gemm.resolve_backend('not_a_backend')
    except ValueError:
        print(' > unknown backend -> ValueError OK')
    else:
        raise AssertionError('unknown backend should raise ValueError')

    if not runtime._hctlassEx_available():
        try:
            deep_gemm.resolve_backend('hctlassEx')
        except RuntimeError as e:
            assert_check('hctlassEx' in str(e), 'hctlassEx error message')
            print(' > explicit hctlassEx (absent) -> RuntimeError OK')
        else:
            raise AssertionError('explicit hctlassEx should raise when absent')
    if not runtime._deepjit_available():
        try:
            deep_gemm.resolve_backend('deepjit')
        except RuntimeError as e:
            assert_check('deep_jit' in str(e), 'deepjit error message')
            print(' > explicit deepjit (absent) -> RuntimeError OK')
        else:
            raise AssertionError('explicit deepjit should raise when absent')

    # compute_dtype_for_backend mapping.
    assert_check(runtime.compute_dtype_for_backend('torch_fp32')
                 == torch.float32, 'torch_fp32 -> fp32')
    assert_check(runtime.compute_dtype_for_backend('torch_bf16')
                 == torch.bfloat16, 'torch_bf16 -> bf16')
    assert_check(runtime.compute_dtype_for_backend('auto')
                 == runtime.compute_dtype_for_backend(expected_auto),
                 'auto dtype mapping')
    print(' > compute_dtype_for_backend OK')
    print()


def test_fp8_software_execution_honesty():
    """FP8 runs through exact dequantization (no FP8 tensor-core path here).

    The semantic track compares against the FP32 matmul of the *dequantized*
    FP8 operands -- the quantity the upstream FP8 kernels compute -- with the
    ``torch_fp32`` backend at FP32-accumulation tolerance.  This is the
    honesty probe: the FP8 API surface executes and matches the reference
    despite the hardware gap, through the documented software path.
    """
    print('FP8 software-execution honesty probe:')
    torch.manual_seed(0)
    m, n, k = 256, 256, 512
    a_orig = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    b_orig = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
    a_q, a_sf = per_token_cast_to_fp8(a_orig, use_ue8m0=False)
    b_q, b_sf = per_block_cast_to_fp8(b_orig, use_ue8m0=False)

    # FP8 device tensors are supported (storage/cast, not hardware MMA).
    for dt in (torch.float8_e4m3fn, torch.float8_e5m2):
        t = a_q.to(dt).to('cuda')
        assert_check(t.dtype == dt and t.is_cuda, f'{dt} device tensor')
        back = t.to(torch.float32)
        assert_check(torch.isfinite(back).all(), f'{dt} -> fp32 cast')
    print(' > fp8 device tensor support OK')

    a_deq = a_q.to(torch.float32)
    b_deq = b_q.to(torch.float32)
    a_sf_e = a_sf.repeat_interleave(128, dim=1)[:, :k]
    b_sf_e = b_sf.repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
    ref = (a_deq * a_sf_e) @ (b_deq * b_sf_e).mT

    d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    deep_gemm.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), d,
                          recipe=(1, 128, 128), backend='torch_fp32')
    diff = calc_diff(d, ref.to(d.dtype))
    assert_check(diff < 1e-6, f'torch_fp32 semantic track: {diff:.2e}')
    print(f' > torch_fp32 semantic track diff={diff:.2e} OK')

    d2 = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    deep_gemm.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), d2,
                          recipe=(1, 128, 128), backend='torch_bf16')
    assert_check(torch.isfinite(d2).all(), 'torch_bf16 finite')
    print(' > torch_bf16 path finite OK')
    print()


def test_fp4_entry_gating():
    """FP4 GEMM entry points are gated with a hardware-reason error."""
    print('FP4 entry-point gating:')
    torch.manual_seed(0)
    m, n, k = 128, 128, 256
    a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    b = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
    a_q, a_sf = per_token_cast_to_fp4(a, use_ue8m0=False)
    b_q, b_sf = per_token_cast_to_fp4(b, use_ue8m0=False)
    d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    for call, name in (
        (lambda: deep_gemm.fp4_gemm_nt((a_q, a_sf), (b_q, b_sf), d),
         'fp4_gemm_nt'),
        (lambda: deep_gemm.m_grouped_fp4_gemm_nt_contiguous(
            (a_q, a_sf), (b_q, b_sf), d,
            torch.zeros((m,), dtype=torch.int32, device='cuda')),
         'm_grouped_fp4_gemm_nt_contiguous'),
        (lambda: deep_gemm.cublaslt_nvfp4_gemm_nt(None, None, None),
         'cublaslt_nvfp4_gemm_nt'),
    ):
        try:
            call()
        except gated.HardwareGapError as e:
            assert_check('FP4' in str(e) or 'fp4' in str(e),
                         f'{name} error mentions FP4')
            print(f' > {name}: HardwareGapError OK')
        else:
            raise AssertionError(f'{name} must be gated (FP4 hardware gap)')
    print()


def test_mega_moe_family_gating():
    print('MegaMoE family gating:')
    names = [
        'get_symm_buffer_for_mega_moe',
        'get_symm_buffer_for_mega_moe_inference',
        'transform_weights_for_mega_moe',
        'fp8_fp4_mega_moe', 'bf16_mega_moe', 'fp8_mega_moe',
        'mega_moe_pre_dispatch', 'mega_moe_pre_dispatch_sm90',
        'get_block_m_for_mega_moe_inference', 'bf16_mega_gate',
    ]
    for name in names:
        fn = getattr(deep_gemm, name)
        try:
            fn()
        except NotImplementedError:
            pass
        else:
            raise AssertionError(f'{name} should be gated')
    try:
        deep_gemm.MegaMoEInferenceSymmetricBuffer()
    except NotImplementedError:
        pass
    else:
        raise AssertionError('MegaMoEInferenceSymmetricBuffer should be gated')
    try:
        deep_gemm.experimental.any_kernel_name()
    except NotImplementedError:
        pass
    else:
        raise AssertionError('experimental.* should be gated')
    print(f' > {len(names)} entries + buffer + experimental gated OK')
    print()


def test_other_gated_surfaces():
    print('Other gated surfaces:')
    cases = (
        (lambda: deep_gemm.k_grouped_fp8_gemm_nt_contiguous(
            None, None, None, None, None), 'k_grouped_fp8', NotImplementedError),
        (lambda: deep_gemm.batched_syrk(), 'batched_syrk', NotImplementedError),
        (lambda: deep_gemm.batched_symm(), 'batched_symm', NotImplementedError),
        (lambda: deep_gemm.get_sparse_mqa_logits_metadata(),
         'get_sparse_mqa_logits_metadata', NotImplementedError),
        (lambda: deep_gemm.mega_mhc(), 'mega_mhc', NotImplementedError),
        (lambda: deep_gemm.epilogue.FP8CastWithClamp(),
         'FP8CastWithClamp', (RuntimeError, NotImplementedError)),
        (lambda: deep_gemm.epilogue.BF16StochasticRounding(),
         'BF16StochasticRounding', (RuntimeError, NotImplementedError)),
        (lambda: deep_gemm.epilogue.FP8StochasticRounding(),
         'FP8StochasticRounding', (RuntimeError, NotImplementedError)),
    )
    for call, name, exc in cases:
        try:
            call()
        except exc:
            print(f' > {name}: gated OK')
        else:
            raise AssertionError(f'{name} should be gated')
    # Deterministic epilogues work.
    x = torch.ones((4, 4), device='cuda')
    assert_check(deep_gemm.epilogue.Identity().apply(x).equal(x), 'Identity')
    assert_check(torch.allclose(deep_gemm.epilogue.Alpha(2.0).apply(x),
                                x * 2.0), 'Alpha')
    print(' > Identity/Alpha epilogues OK')
    print()


def test_locality_single_domain():
    print('Locality domain semantics (single domain, no localization):')
    assert_check(deep_gemm.get_num_locality_domains() == 1, 'num domains')
    assert_check(deep_gemm.is_localization_available() is False,
                 'localization unavailable')
    x = torch.ones((2, 2), device='cuda')
    assert_check(deep_gemm.localize(x) is x, 'localize identity')
    assert_check(deep_gemm.is_localized() is False, 'not localized')
    assert_check(deep_gemm.destroy_localizer() is None, 'destroy no-op')
    print(' > single-domain semantics OK')
    print()


def test_runtime_state_api():
    print('Runtime state API:')
    deep_gemm.set_num_sms(64)
    assert_check(deep_gemm.get_num_sms() == 64, 'num_sms roundtrip')
    deep_gemm.set_tc_util(80)
    assert_check(deep_gemm.get_tc_util() == 80, 'tc_util roundtrip')
    deep_gemm.set_tc_util(100)
    deep_gemm.set_pdl(True)
    assert_check(deep_gemm.get_pdl() is True, 'pdl roundtrip')
    deep_gemm.set_pdl(False)
    deep_gemm.use_deterministic_algorithms(True)
    assert_check(runtime.is_deterministic() is True, 'deterministic roundtrip')
    deep_gemm.use_deterministic_algorithms(False)
    deep_gemm.set_compile_mode('auto')
    assert_check(deep_gemm.get_compile_mode() == 'auto', 'compile_mode')
    deep_gemm.set_compile_mode('always')
    deep_gemm.set_ignore_compile_dims(True)
    deep_gemm.set_ignore_compile_dims(False)
    deep_gemm.set_block_size_multiple_of(2)
    align = deep_gemm.get_mk_alignment_for_contiguous_layout()
    assert_check(align == 4, 'contiguous layout alignment default 4')
    assert_check(
        deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout() == 4,
        'theoretical alignment')
    deep_gemm.set_mk_alignment_for_contiguous_layout(4)
    deep_gemm.shutdown()  # upstream-parity no-op
    print(' > state roundtrips OK')
    print()


if __name__ == '__main__':
    torch.manual_seed(0)
    test_backend_resolution()
    test_fp8_software_execution_honesty()
    test_fp4_entry_gating()
    test_mega_moe_family_gating()
    test_other_gated_surfaces()
    test_locality_single_domain()
    test_runtime_state_api()
    print('test_mars_platform: ALL PASS')
