"""Utility verification: quantization math + layout helpers (upstream parity)."""

import torch

import deep_gemm
from deep_gemm.testing import assert_check, calc_diff
from deep_gemm.utils.math import (
    align, ceil_div, ceil_to_ue8m0, pack_ue8m0_to_int, unpack_ue8m0_from_int,
    per_token_cast_to_fp8, per_channel_cast_to_fp8, per_block_cast_to_fp8,
    per_custom_dims_cast_to_fp8, cast_back_from_fp8,
    per_token_cast_to_fp4, cast_back_from_fp4)


def test_math_utils():
    print('Testing math utilities:')
    torch.manual_seed(0)
    m, n = 256, 384
    x = torch.randn((m, n), device='cuda', dtype=torch.bfloat16)

    # per-token cast round-trip (scale recovery within E4M3 precision)
    x_fp8, sf = per_token_cast_to_fp8(x, use_ue8m0=False)
    assert x_fp8.dtype == torch.float8_e4m3fn and sf.dtype == torch.float
    assert sf.shape == (m, ceil_div(n, 128))
    deq = cast_back_from_fp8(x_fp8, sf, gran_k=128)
    diff = calc_diff(deq, x.float())
    assert_check(diff < 1e-2, f'per-token roundtrip: {diff:.2e}')

    # per-block cast round-trip (2-D block SF: manual expansion)
    x_fp8b, sf_b = per_block_cast_to_fp8(x, use_ue8m0=False)
    assert sf_b.shape == (ceil_div(m, 128), ceil_div(n, 128))
    sf_b_e = sf_b.repeat_interleave(128, 0).repeat_interleave(128, 1)[:m, :n]
    deqb = x_fp8b.float() * sf_b_e
    diff = calc_diff(deqb, x.float())
    assert_check(diff < 1e-2, f'per-block roundtrip: {diff:.2e}')

    # per-channel cast round-trip
    x_fp8c, sf_c = per_channel_cast_to_fp8(x, use_ue8m0=False)
    assert sf_c.shape == (ceil_div(m, 128), n)
    deqc = x_fp8c.float() * sf_c.repeat_interleave(128, 0)[:m, :]
    diff = calc_diff(deqc, x.float())
    assert_check(diff < 1e-2, f'per-channel roundtrip: {diff:.2e}')

    # UE8M0 helpers
    s = torch.tensor([0.7, 1.3, 2.5, 3.14], device='cuda')
    ue = ceil_to_ue8m0(s)
    assert (ue >= s).all(), 'ue8m0 must round up'
    packed = pack_ue8m0_to_int(ue.view(1, 4).contiguous())
    unpacked = unpack_ue8m0_from_int(packed)
    assert torch.equal(unpacked.flatten(), ue), 'ue8m0 pack/unpack roundtrip'

    # FP4 cast round-trip (E2M1 grid)
    x4, sf4 = per_token_cast_to_fp4(x, use_ue8m0=False)
    assert x4.dtype == torch.int8 and x4.shape == (m, n // 2)
    deq4 = cast_back_from_fp4(x4, sf4, gran_k=128)
    diff = calc_diff(deq4, x.float())
    assert_check(diff < 5e-2, f'fp4 roundtrip: {diff:.2e}')
    print(' OK')
    print()


def test_layout_utils():
    print('Testing layout utilities:')
    sf = torch.randn((64, 8), device='cuda')
    # No-TMA stack: TMA-aligned helpers are identity pass-throughs.
    assert deep_gemm.utils.layout.get_mn_major_tma_aligned_tensor(sf) is sf
    assert deep_gemm.utils.layout.get_mn_major_tma_aligned_packed_ue8m0_tensor(sf) is sf
    # Alignment helpers
    deep_gemm.utils.layout.set_mk_alignment_for_contiguous_layout(4)
    assert deep_gemm.get_mk_alignment_for_contiguous_layout() == 4
    assert deep_gemm.get_m_alignment_for_contiguous_layout() == 4
    assert deep_gemm.get_k_alignment_for_contiguous_layout() == 4
    assert deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout() == 4
    deep_gemm.utils.layout.set_mk_alignment_for_contiguous_layout(128)
    assert deep_gemm.get_mk_alignment_for_contiguous_layout() == 128
    deep_gemm.utils.layout.set_mk_alignment_for_contiguous_layout(4)
    # transform_sf_into_required_layout: fp32 passthrough, packed unpacked
    out = deep_gemm.transform_sf_into_required_layout(sf)
    assert out is sf
    sf4 = torch.rand((16, 4), device='cuda') + 0.5
    packed = pack_ue8m0_to_int(ceil_to_ue8m0(sf4).contiguous())
    out2 = deep_gemm.transform_sf_into_required_layout(packed)
    assert out2.dtype == torch.float32 and out2.shape == (16, 4)
    assert torch.equal(out2, ceil_to_ue8m0(sf4))
    print(' OK')
    print()


def test_runtime_config():
    print('Testing runtime config state:')
    deep_gemm.set_num_sms(48)
    assert deep_gemm.get_num_sms() == 48
    deep_gemm.set_num_sms(64)
    deep_gemm.set_pdl(True)
    assert deep_gemm.get_pdl() is True
    deep_gemm.set_pdl(False)
    deep_gemm.set_tc_util(80)
    assert deep_gemm.get_tc_util() == 80
    deep_gemm.set_tc_util(100)
    deep_gemm.use_deterministic_algorithms(True)
    deep_gemm.use_deterministic_algorithms(False)
    deep_gemm.set_compile_mode('once')
    assert deep_gemm.get_compile_mode() == 'once'
    deep_gemm.set_compile_mode('always')
    deep_gemm.shutdown()  # parity no-op
    assert deep_gemm.resolve_backend() in ('torch_bf16', 'hctlassEx')
    assert deep_gemm.resolve_backend('torch_fp32') == 'torch_fp32'
    try:
        deep_gemm.resolve_backend('bogus')
        raise AssertionError('bogus backend should raise')
    except ValueError:
        pass
    print(' OK')
    print()


def test_locality_domain():
    print('Testing locality domain (single-domain semantics):')
    assert deep_gemm.get_num_locality_domains() == 1
    assert deep_gemm.is_localization_available() is False
    x = torch.randn(4, 4)
    assert deep_gemm.localize(x) is x
    assert deep_gemm.is_localized() is False
    deep_gemm.destroy_localizer()
    print(' OK')
    print()


if __name__ == '__main__':
    torch.manual_seed(0)
    test_math_utils()
    test_layout_utils()
    test_runtime_config()
    test_locality_domain()
    print('test_utils: ALL PASS')