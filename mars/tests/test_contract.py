"""Contract reproduction suite.

Each test replays a call pattern taken from the reference integrations on the
Mars stack (the sglang ``deep_gemm_wrapper`` / DSV4 index-logits paths and the
vLLM INT8 paged-MQA wrapper), verifying signatures, keyword arguments and
output shapes/dtypes.  These are the contract semantics the ported package
must satisfy for its consumers.
"""

import inspect
import torch

import deep_gemm
from deep_gemm.testing import assert_check, calc_diff
from deep_gemm.utils.math import per_token_cast_to_fp8, per_block_cast_to_fp8


def _fp8_inputs(m, n, k):
    a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    b = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
    a_q, a_sf = per_token_cast_to_fp8(a, use_ue8m0=False)
    b_q, b_sf = per_block_cast_to_fp8(b, use_ue8m0=False)
    return a, b, a_q, a_sf, b_q, b_sf


def test_sglang_fp8_gemm_nt_recipe():
    """sglang fp8.py: deep_gemm.fp8_gemm_nt((qx, sx), (weight, scale), out,
    recipe=(1, 128, 128)) + Mars backend override kwarg."""
    print('Contract: sglang fp8_gemm_nt(recipe=(1,128,128), backend=...):')
    m, n, k = 128, 256, 512
    _, _, a_q, a_sf, b_q, b_sf = _fp8_inputs(m, n, k)
    out = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    for backend in (None, 'torch_bf16', 'torch_fp32', 'auto'):
        deep_gemm.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), out,
                              recipe=(1, 128, 128), backend=backend)
        assert out.dtype == torch.bfloat16 and out.shape == (m, n)
        assert torch.isfinite(out).all()
    print(' > recipe + backend kwargs OK')

    # hctlassEx-style backend selection logic (entrypoint.py pattern)
    try:
        import hctlassEx  # noqa: F401
        backend_name = 'hctlassEx'
    except ImportError:
        backend_name = 'torch_bf16'
    deep_gemm.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), out, recipe=(1, 128, 128),
                          backend=backend_name)
    print(f' > entrypoint backend selection OK ({backend_name})')
    print()


def test_sglang_masked_grouped():
    """sglang deep_gemm_wrapper: fp8_m_grouped_gemm_nt_masked(lhs, rhs, out,
    masked_m, expected_m, **backend_kwargs)."""
    print('Contract: sglang fp8_m_grouped_gemm_nt_masked:')
    g, max_m, n, k = 4, 128, 256, 256
    a = torch.randn((g, max_m, k), device='cuda', dtype=torch.bfloat16)
    b = torch.randn((g, n, k), device='cuda', dtype=torch.bfloat16)
    masked_m = torch.tensor([64, 128, 17, 100], dtype=torch.int32,
                            device='cuda')
    out = torch.empty((g, max_m, n), dtype=torch.bfloat16, device='cuda')
    a_q, a_sf = per_token_cast_to_fp8(a.view(-1, k), use_ue8m0=False)
    a_q = a_q.view(g, max_m, k)
    a_sf = a_sf.view(g, max_m, -1)
    b_q, b_sf = per_block_cast_to_fp8(b.view(-1, k), use_ue8m0=False)
    b_sf = b_sf.view(g, -1, k // 128)
    b_q = b_q.view(g, n, k)
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (a_q, a_sf), (b_q, b_sf), out, masked_m, 96,
        backend='torch_bf16')
    assert torch.isfinite(out[0, :64]).all()
    assert torch.isfinite(out[2, :17]).all()
    print(' > masked grouped OK')

    # contiguous grouped with layout (m_grouped_fp8_gemm_nt_contiguous)
    layout = torch.zeros(256, dtype=torch.int32, device='cuda')
    layout[128:] = 1
    a2 = torch.randn((256, k), device='cuda', dtype=torch.bfloat16)
    b2 = torch.randn((2, n, k), device='cuda', dtype=torch.bfloat16)
    a2_q, a2_sf = per_token_cast_to_fp8(a2, use_ue8m0=False)
    b2_q, b2_sf = per_block_cast_to_fp8(b2.view(-1, k), use_ue8m0=False)
    b2_sf = b2_sf.view(2, -1, k // 128)
    b2_q = b2_q.view(2, n, k)
    out2 = torch.empty((256, n), dtype=torch.bfloat16, device='cuda')
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        (a2_q, a2_sf), (b2_q, b2_sf), out2, layout)
    assert torch.isfinite(out2).all()
    print(' > contiguous grouped OK')
    print()


def test_sglang_paged_mqa_metadata():
    """sglang entrypoint: get_paged_mqa_logits_metadata(context_lens,
    block_kv, num_sms, workers_per_sm=8) on the Mars path."""
    print('Contract: get_paged_mqa_logits_metadata(workers_per_sm=8):')
    context_lens = torch.randint(64, 512, (16, 1), dtype=torch.int32,
                                 device='cuda')
    meta = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens, 64, deep_gemm.get_num_sms(), workers_per_sm=8)
    assert meta.dtype == torch.int32
    assert meta.shape[0] == deep_gemm.get_num_sms() + 1
    print(f' > metadata shape {tuple(meta.shape)} OK')
    print()


def test_sglang_dsv4_int8_paths():
    """sglang DSV4 index_logits: int8_mqa_logits / int8_paged_mqa_logits /
    int8_paged_sparse_mqa_logits call shapes."""
    print('Contract: DSV4 INT8 index-logits call shapes:')
    rows, heads, dim = 32, 32, 64
    q = torch.randint(-127, 128, (rows, heads, dim), device='cuda',
                      dtype=torch.int8)
    kv = torch.randint(-127, 128, (256, dim), device='cuda', dtype=torch.int8)
    kv_sf = torch.rand((256,), device='cuda') * 0.01 + 0.001
    weights = torch.randn((rows, heads), device='cuda', dtype=torch.float32)
    ks = torch.zeros(rows, dtype=torch.int32, device='cuda')
    ke = torch.randint(64, 257, (rows,), dtype=torch.int32, device='cuda')
    out = deep_gemm.int8_mqa_logits(q, (kv, kv_sf), weights, ks, ke,
                                    clean_logits=False, max_seqlen_k=256)
    assert out.shape == (rows, 256) and out.dtype == torch.float32
    print(' > int8_mqa_logits OK')

    # paged form (sglang positional call: q, k_cache, weights, sl, page_table,
    # metadata, max_seq_len, clean_logits)
    batch, next_n, block_size = 8, 1, 64
    q4 = torch.randint(-127, 128, (batch, next_n, heads, dim), device='cuda',
                       dtype=torch.int8).contiguous()
    num_blocks = 32
    physical = torch.randint(0, 256, (num_blocks, block_size * (dim + 4)),
                             device='cuda', dtype=torch.uint8)
    k_cache = physical.view(num_blocks, block_size, 1, dim + 4)
    sl = torch.randint(64, num_blocks * block_size, (batch,),
                       dtype=torch.int32, device='cuda')
    max_blocks = -(-int(sl.max().item()) // block_size)
    page_table = torch.randint(0, num_blocks, (batch, max_blocks),
                               dtype=torch.int32, device='cuda')
    metadata = deep_gemm.get_paged_mqa_logits_metadata(
        sl.unsqueeze(-1).contiguous(), block_size, deep_gemm.get_num_sms(),
        workers_per_sm=8)
    out = deep_gemm.int8_paged_mqa_logits(
        q4, k_cache, weights[:batch * next_n], sl, page_table, metadata,
        num_blocks * block_size, False)
    assert out.shape == (batch * next_n, num_blocks * block_size)
    print(' > int8_paged_mqa_logits (sglang positional) OK')

    # sparse form (sglang keyword call with metadata=schedule)
    page_kv, sparse_block_kv = 64, 8
    bpp = page_kv // sparse_block_kv
    num_pages = 16
    qs = torch.randint(-127, 128, (8, 1, heads, dim), device='cuda',
                       dtype=torch.int8)
    pool = torch.randint(0, 256, (num_pages, page_kv * (dim + 4)),
                         device='cuda', dtype=torch.uint8)
    k_pool = pool.view(num_pages, page_kv, 1, dim + 4)
    context_lens = torch.full((8,), num_pages * page_kv, dtype=torch.int32,
                              device='cuda')
    blocks = torch.randint(0, num_pages * bpp, (8, 4),
                           dtype=torch.int32, device='cuda')
    page_table_s = torch.stack(
        [torch.randperm(num_pages, device='cuda') for _ in range(8)]) \
        .to(torch.int32)
    schedule = deep_gemm.get_paged_sparse_mqa_logits_metadata(
        context_lens, page_table_s,
        torch.zeros(8, dtype=torch.int32, device='cuda'),
        page_kv, blocks, torch.int8, sparse_block_kv)
    out = deep_gemm.int8_paged_sparse_mqa_logits(
        qs, k_pool, weights[:8].to(torch.bfloat16), None, context_lens, None,
        sparse_block_kv, metadata=schedule)
    assert out.shape == (8, 4 * sparse_block_kv)
    assert out.dtype == torch.bfloat16
    print(' > int8_paged_sparse_mqa_logits (sglang keyword) OK')
    print()


def test_vllm_int8_paged_wrapper():
    """vllm-mars wrapper: Triton-launch shim with the full positional
    stride/scalar argument list and constexpr kwargs."""
    print('Contract: vllm-mars Triton-launch shim:')
    from deep_gemm.kernels.mqa.int8.triton_paged import \
        int8_paged_mqa_logits_kernel
    batch, next_n, heads, dim = 4, 2, 32, 64
    block_size = 64
    q = torch.randint(-127, 128, (batch, next_n, heads, dim), device='cuda',
                      dtype=torch.int8).contiguous()
    kv_values = torch.randint(-127, 128, (16, block_size, dim), device='cuda',
                              dtype=torch.int8)
    kv_scales = (torch.rand((16, block_size), device='cuda') * 0.01 + 0.001)
    weights = torch.randn((batch * next_n, heads), device='cuda')
    num_pool_blocks = 16
    context_caps = torch.randint(64, num_pool_blocks * block_size, (batch,),
                                 dtype=torch.int32, device='cuda')
    q_limits = (context_caps[:, None] - next_n +
                torch.arange(next_n, device='cuda',
                             dtype=torch.int32)[None, :]).reshape(-1)
    # Enough pages per row to cover the largest context.
    block_tables = torch.randint(0, num_pool_blocks,
                                 (batch, num_pool_blocks), dtype=torch.int32,
                                 device='cuda')
    schedule = torch.zeros((deep_gemm.get_num_sms() + 1, 2),
                           dtype=torch.int32, device='cuda')
    max_model_len = 16 * block_size
    logits = torch.full((batch * next_n, max_model_len), float('-inf'),
                        dtype=torch.float32, device='cuda')
    int8_paged_mqa_logits_kernel[(schedule.shape[0] - 1,)](
        q, kv_values, kv_scales, weights, context_caps, q_limits,
        block_tables, schedule, logits,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        kv_values.stride(0), kv_values.stride(1), kv_values.stride(2),
        kv_scales.stride(0), kv_scales.stride(1),
        weights.stride(0), weights.stride(1),
        block_tables.stride(0), block_tables.stride(1),
        context_caps.stride(0), q_limits.stride(0),
        schedule.stride(0), schedule.stride(1),
        logits.stride(0), logits.stride(1),
        batch, 16, block_tables.shape[1], max_model_len,
        schedule.shape[0] - 1,
        NEXT_N=next_n, NUM_HEADS=heads, HEAD_DIM=dim, BLOCK_KV=block_size,
        BLOCK_H=32, BLOCK_GROUP=4, NEED_HEAD_MASK=False,
        num_warps=4, num_stages=3, pipeline='cpasync',
        scenario='storeCoalesce')
    finite = logits[torch.isfinite(logits)]
    assert finite.numel() > 0
    print(' > shim full-arg launch OK')
    print()


def test_mismatched_apis_exist():
    """Every API name referenced by the reference integrations must exist."""
    print('Contract: API surface presence:')
    names = [
        'fp8_gemm_nt', 'fp8_gemm_nn', 'fp8_gemm_tn', 'fp8_gemm_tt',
        'fp8_fp4_gemm_nt', 'fp4_gemm_nt',
        'm_grouped_fp8_gemm_nt_contiguous', 'm_grouped_fp8_gemm_nn_contiguous',
        'm_grouped_fp8_gemm_nt_masked', 'fp8_m_grouped_gemm_nt_masked',
        'k_grouped_fp8_gemm_nt_contiguous', 'k_grouped_fp8_gemm_tn_contiguous',
        'k_grouped_fp4_gemm_nt_contiguous',
        'bf16_gemm_nt', 'bf16_gemm_nn', 'bf16_gemm_tn', 'bf16_gemm_tt',
        'm_grouped_bf16_gemm_nt_contiguous',
        'm_grouped_bf16_gemm_nn_contiguous', 'm_grouped_bf16_gemm_nt_masked',
        'k_grouped_bf16_gemm_tn_contiguous', 'bf16_m_grouped_gemm_nt_masked',
        'einsum', 'fp8_einsum',
        'get_mqa_logits_metadata', 'fp8_fp4_mqa_logits', 'fp8_mqa_logits',
        'bf16_mqa_logits', 'int8_mqa_logits',
        'get_paged_mqa_logits_metadata', 'fp8_fp4_paged_mqa_logits',
        'fp8_paged_mqa_logits', 'bf16_paged_mqa_logits', 'int8_paged_mqa_logits',
        'get_sparse_mqa_logits_metadata', 'get_paged_sparse_mqa_logits_metadata',
        'fp8_fp4_sparse_mqa_logits', 'fp8_fp4_paged_sparse_mqa_logits',
        'int8_paged_sparse_mqa_logits',
        'tf32_hc_prenorm_gemm', 'mega_mhc',
        'set_num_sms', 'get_num_sms', 'set_tc_util', 'get_tc_util',
        'set_pdl', 'get_pdl', 'use_deterministic_algorithms',
        'set_ignore_compile_dims', 'set_block_size_multiple_of',
        'set_compile_mode', 'get_compile_mode', 'shutdown',
        'get_mk_alignment_for_contiguous_layout',
        'get_m_alignment_for_contiguous_layout',
        'get_k_alignment_for_contiguous_layout',
        'get_theoretical_mk_alignment_for_contiguous_layout',
        'set_mk_alignment_for_contiguous_layout',
        'transform_sf_into_required_layout', 'ceil_to_ue8m0',
        'pack_ue8m0_to_int', 'unpack_ue8m0_from_int',
        'get_mn_major_tma_aligned_tensor',
        'get_mn_major_tma_aligned_packed_ue8m0_tensor',
        'get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor',
        'cublaslt_gemm_nt', 'cublaslt_gemm_nn', 'cublaslt_gemm_tn',
        'cublaslt_gemm_tt', 'cublaslt_nvfp4_gemm_nt',
        'batched_syrk', 'batched_symm',
        'get_num_locality_domains', 'is_localization_available', 'localize',
        'is_localized', 'destroy_localizer',
        'get_symm_buffer_for_mega_moe', 'transform_weights_for_mega_moe',
        'fp8_fp4_mega_moe', 'bf16_mega_moe', 'mega_moe_pre_dispatch',
        'mega_moe_pre_dispatch_sm90', 'fp8_mega_moe',
        'get_block_m_for_mega_moe_inference', 'bf16_mega_gate',
        'experimental', 'epilogue',
    ]
    missing = [n for n in names if not hasattr(deep_gemm, n)]
    assert not missing, f'missing APIs: {missing}'
    # workers_per_sm kwarg must be accepted (sglang hpcc path).
    sig = inspect.signature(deep_gemm.get_paged_mqa_logits_metadata)
    assert 'workers_per_sm' in sig.parameters
    print(f' > {len(names)} API names present OK')
    print()


if __name__ == '__main__':
    torch.manual_seed(0)
    test_sglang_fp8_gemm_nt_recipe()
    test_sglang_masked_grouped()
    test_sglang_paged_mqa_metadata()
    test_sglang_dsv4_int8_paths()
    test_vllm_int8_paged_wrapper()
    test_mismatched_apis_exist()
    print('test_contract: ALL PASS')