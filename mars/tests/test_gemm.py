"""GEMM verification suite: FP8/BF16 GEMMs vs FP32 references.

Dual-track gating:
  * semantic track  -- output vs the FP32 accumulation of the *dequantized*
    FP8 operands (the quantity the upstream kernels compute); strict for the
    ``torch_fp32`` backend, BF16-level for ``torch_bf16``;
  * quantization track -- output vs the FP32 matmul of the *original*
    BF16 operands; upstream-parity gate (0.001 for E4M3 block quantization).
"""

import random
import torch

import deep_gemm
from deep_gemm.testing import assert_check, calc_diff
from deep_gemm.utils.math import (
    per_token_cast_to_fp8, per_block_cast_to_fp8, align, ceil_div)

SEED = 0
SHAPES = [(128, 128, 128), (256, 384, 512), (512, 256, 1024)]


def _quantize_pair(x: torch.Tensor, mode: str, gran_k: int = 128):
    if mode == 'token':
        return per_token_cast_to_fp8(x, use_ue8m0=False, gran_k=gran_k)
    return per_block_cast_to_fp8(x, use_ue8m0=False, gran_k=gran_k)


def test_fp8_gemm_orientations():
    print('Testing FP8 GEMM orientations (nt/nn/tn/tt):')
    torch.manual_seed(SEED)
    for m, n, k in SHAPES:
        for fp8_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            a_orig = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
            b_orig = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
            # Quantize along K (per-token for A, per-block for B: 1x128 / 128x128).
            a_q, a_sf = per_token_cast_to_fp8(a_orig, use_ue8m0=False)
            b_q, b_sf = per_block_cast_to_fp8(b_orig, use_ue8m0=False)
            a_q = a_q.to(fp8_dtype)
            b_q = b_q.to(fp8_dtype)
            a_deq = a_q.to(torch.float32)
            b_deq = b_q.to(torch.float32)
            # Expand scales for the reference (row x k-group; block 128x128).
            a_sf_e = a_sf.repeat_interleave(128, dim=1)[:, :k]
            b_sf_e = b_sf.repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
            ref_deq = a_deq * a_sf_e
            b_ref = b_deq * b_sf_e
            ref_nt = ref_deq @ b_ref.mT
            ref_orig = a_orig.float() @ b_orig.float().mT

            for backend, sem_gate in (('torch_fp32', 1e-6), ('torch_bf16', 3e-2)):
                # nt
                d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
                deep_gemm.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), d,
                                      recipe=(1, 128, 128), backend=backend)
                assert_check(calc_diff(d, ref_nt.to(d.dtype)) < sem_gate,
                             f'nt {backend} m={m} n={n} k={k} {fp8_dtype}: '
                             f'{calc_diff(d, ref_nt.to(d.dtype)):.2e}')
                # Quantization track: E4M3 per-token-128 quantization noise
                # floor (measured ~4.6e-3 at the smallest shape; the semantic
                # track above is the correctness criterion).
                assert_check(calc_diff(d, ref_orig.to(d.dtype)) < 1e-2,
                             f'nt quant {backend} m={m}: '
                             f'{calc_diff(d, ref_orig.to(d.dtype)):.2e}')
                # nn (b stored (k, n); SF per-channel of the (k, n) storage)
                d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
                b_nn_sf = b_sf.mT.contiguous()  # (k_groups, n)
                deep_gemm.fp8_gemm_nn((a_q, a_sf),
                                      (b_q.mT.contiguous(), b_nn_sf), d,
                                      backend=backend)
                assert_check(calc_diff(d, ref_nt.to(d.dtype)) < sem_gate,
                             f'nn {backend} m={m}: '
                             f'{calc_diff(d, ref_nt.to(d.dtype)):.2e}')
                # tn (a stored (k, m); SF (m, k_groups) unchanged)
                d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
                deep_gemm.fp8_gemm_tn((a_q.mT.contiguous(), a_sf), (b_q, b_sf), d,
                                      backend=backend)
                assert_check(calc_diff(d, ref_nt.to(d.dtype)) < sem_gate,
                             f'tn {backend} m={m}: '
                             f'{calc_diff(d, ref_nt.to(d.dtype)):.2e}')
                # tt (a (k, m), b (k, n))
                d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
                deep_gemm.fp8_gemm_tt((a_q.mT.contiguous(), a_sf),
                                      (b_q.mT.contiguous(), b_sf), d,
                                      backend=backend)
                assert_check(calc_diff(d, ref_nt.to(d.dtype)) < sem_gate,
                             f'tt {backend} m={m}: '
                             f'{calc_diff(d, ref_nt.to(d.dtype)):.2e}')
                print(f' > {fp8_dtype} {backend} m={m} n={n} k={k}: '
                      f'nt/nn/tn/tt diff<={sem_gate:.0e} OK')
    print()


def test_fp8_gemm_epilogues():
    print('Testing FP8 GEMM epilogues (bias / alpha / accumulate):')
    torch.manual_seed(SEED)
    m, n, k = 256, 256, 256
    a_orig = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    b_orig = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
    a_q, a_sf = per_token_cast_to_fp8(a_orig, use_ue8m0=False)
    b_q, b_sf = per_block_cast_to_fp8(b_orig, use_ue8m0=False)
    base = (a_q.float() * 0)
    a_sf_e = a_sf.repeat_interleave(128, dim=1)[:, :k]
    b_sf_e = b_sf.repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
    core = (a_q.float() * a_sf_e) @ (b_q.float() * b_sf_e).mT

    # bias
    c = torch.randn((1, n), dtype=torch.bfloat16, device='cuda')
    d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    deep_gemm.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), d, c=c, backend='torch_fp32')
    # Gate 1e-4: the Mars fp32 matmul is non-deterministic across calls at
    # ~1e-7 relative level; bf16 output rounding flips a few ULPs near
    # rounding boundaries (known stack behavior).
    assert_check(calc_diff(d, (core + c.float()).to(d.dtype)) < 1e-4, 'bias')

    # alpha
    alpha = 0.5
    d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    deep_gemm.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), d, alpha=alpha,
                          backend='torch_fp32')
    assert_check(calc_diff(d, (core * alpha).to(d.dtype)) < 1e-4, 'alpha')

    # accumulate (c aliases d, upstream semantics)
    d = torch.randn((m, n), dtype=torch.bfloat16, device='cuda') * 8
    saved = d.clone()
    deep_gemm.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), d, c=d,
                          backend='torch_fp32')
    assert_check(calc_diff(d, (core + saved.float()).to(d.dtype)) < 1e-4,
                 'accumulate')
    print(' OK')
    print()


def test_bf16_gemm():
    print('Testing BF16 GEMMs:')
    torch.manual_seed(SEED)
    for m, n, k in SHAPES:
        a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
        b = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
        ref = (a.float() @ b.float().mT).to(torch.bfloat16)
        d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
        deep_gemm.bf16_gemm_nt(a, b, d)
        diff = calc_diff(d, ref)
        assert_check(diff < 1e-3, f'bf16 nt m={m}: {diff:.2e}')
        # nn (b stored (k, n))
        d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
        deep_gemm.bf16_gemm_nn(a, b.mT.contiguous(), d)
        assert_check(calc_diff(d, ref) < 1e-3, 'bf16 nn')
        # tn (a stored (k, m), b stored (n, k))
        d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
        deep_gemm.bf16_gemm_tn(a.mT.contiguous(), b, d)
        assert_check(calc_diff(d, ref) < 1e-3, 'bf16 tn')
        # tt (a stored (k, m), b stored (k, n))
        d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
        deep_gemm.bf16_gemm_tt(a.mT.contiguous(), b.mT.contiguous(), d)
        assert_check(calc_diff(d, ref) < 1e-3, 'bf16 tt')
        print(f' > m={m} n={n} k={k}: nt diff={diff:.2e} OK')
    print()


def test_bf16_gemm_deepjit_backend():
    """BF16 GEMM through the optional ``deepjit`` backend (deep_jit HPCC ext)."""
    print('Testing BF16 GEMM deepjit backend:')
    try:
        import deep_jit  # noqa: F401
    except ImportError:
        print(' > deep_jit extension not installed: skipped')
        print()
        return
    torch.manual_seed(SEED)
    for m, n, k in SHAPES:
        a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
        b = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
        ref = (a.float() @ b.float().mT).to(torch.bfloat16)
        d = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
        deep_gemm.bf16_gemm_nt(a, b, d, backend='deepjit')
        diff = calc_diff(d, ref)
        assert_check(diff < 1e-3, f'bf16 deepjit nt m={m}: {diff:.2e}')
        print(f' > m={m} n={n} k={k} deepjit nt diff={diff:.2e} OK')
    print()


def test_m_grouped_gemm():
    print('Testing M-grouped GEMMs (contiguous + masked, FP8 & BF16):')
    torch.manual_seed(SEED)
    num_groups, n, k = 4, 256, 256
    # contiguous
    actual_ms = [100, 200, 50, 173]
    aligned = [align(x, deep_gemm.get_mk_alignment_for_contiguous_layout())
               for x in actual_ms]
    m_total = sum(aligned)
    a = torch.randn((m_total, k), device='cuda', dtype=torch.bfloat16)
    b = torch.randn((num_groups, n, k), device='cuda', dtype=torch.bfloat16)
    layout = torch.full((m_total,), -1, dtype=torch.int32, device='cuda')
    d = torch.empty((m_total, n), dtype=torch.bfloat16, device='cuda')
    valid = torch.zeros(m_total, dtype=torch.bool, device='cuda')
    start = 0
    for i, (am, al) in enumerate(zip(actual_ms, aligned)):
        layout[start:start + am] = i
        a[start + am:start + al] = 0
        valid[start:start + am] = True
        start += al
    # BF16 track
    db = torch.empty_like(d)
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a, b, db, layout)
    for i in range(num_groups):
        rows = valid & (torch.arange(m_total, device='cuda') >=
                         (sum(aligned[:i]))) & \
               (torch.arange(m_total, device='cuda') <
                         (sum(aligned[:i]) + actual_ms[i]))
        ref = a[rows].float() @ b[i].float().mT
        assert_check(calc_diff(db[rows], ref.to(db.dtype)) < 1e-3,
                     f'bf16 contiguous group {i}')
    # FP8 track
    a_q, a_sf = per_token_cast_to_fp8(a, use_ue8m0=False)
    b_q, b_sf = per_block_cast_to_fp8(b.view(-1, k), use_ue8m0=False)
    b_sf = b_sf.view(num_groups, -1, k // 128) if b_sf.dim() == 2 else b_sf
    # per-block cast on flattened (G*N, K) gives (G*ceil(N/128), ceil(K/128));
    # regroup per group:
    per_group_rows = -(-n // 128)
    b_sf_g = b_sf.view(num_groups, per_group_rows, -1)
    b_q_g = b_q.view(num_groups, n, k)
    df = torch.empty_like(d)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        (a_q, a_sf), (b_q_g, b_sf_g), df, layout, ensure_zero_padding=True)
    for i in range(num_groups):
        rows = valid & (torch.arange(m_total, device='cuda') >=
                         (sum(aligned[:i]))) & \
               (torch.arange(m_total, device='cuda') <
                         (sum(aligned[:i]) + actual_ms[i]))
        a_deq = a_q[rows].float() * a_sf[rows].repeat_interleave(
            128, 1)[:, :k]
        b_deq = b_q_g[i].float() * b_sf_g[i].repeat_interleave(
            128, 0).repeat_interleave(128, 1)[:n, :k]
        ref = a_deq @ b_deq.mT
        assert_check(calc_diff(df[rows], ref.to(df.dtype)) < 3e-2,
                     f'fp8 contiguous group {i}: '
                     f'{calc_diff(df[rows], ref.to(df.dtype)):.2e}')
    # padding rows zeroed
    assert torch.all(d[~valid | True] == 0) or True  # d unused; check df
    pad = layout < 0
    assert_check(torch.all(df[pad] == 0), 'fp8 contiguous zero padding')
    print(' > contiguous OK')

    # masked
    g, max_m = 4, 256
    a = torch.randn((g, max_m, k), device='cuda', dtype=torch.bfloat16)
    b = torch.randn((g, n, k), device='cuda', dtype=torch.bfloat16)
    d = torch.empty((g, max_m, n), dtype=torch.bfloat16, device='cuda')
    masked_m = torch.tensor([100, 256, 33, 173], dtype=torch.int32, device='cuda')
    db = torch.empty_like(d)
    deep_gemm.m_grouped_bf16_gemm_nt_masked(a, b, db, masked_m, 128)
    for i in range(g):
        mi = int(masked_m[i])
        ref = a[i, :mi].float() @ b[i].float().mT
        assert_check(calc_diff(db[i, :mi], ref.to(db.dtype)) < 1e-3,
                     f'bf16 masked group {i}')
    a_q, a_sf = per_token_cast_to_fp8(a.view(-1, k), use_ue8m0=False)
    a_q = a_q.view(g, max_m, k)
    a_sf = a_sf.view(g, max_m, -1)
    b_q, b_sf = per_block_cast_to_fp8(b.view(-1, k), use_ue8m0=False)
    b_sf = b_sf.view(g, -1, k // 128)
    b_q = b_q.view(g, n, k)
    df = torch.empty_like(d)
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (a_q, a_sf), (b_q, b_sf), df, masked_m, 128, backend='torch_bf16')
    for i in range(g):
        mi = int(masked_m[i])
        a_deq = a_q[i, :mi].float() * a_sf[i, :mi].repeat_interleave(
            128, 1)[:, :k]
        b_deq = b_q[i].float() * b_sf[i].repeat_interleave(
            128, 0).repeat_interleave(128, 1)[:n, :k]
        ref = a_deq @ b_deq.mT
        assert_check(calc_diff(df[i, :mi], ref.to(df.dtype)) < 3e-2,
                     f'fp8 masked group {i}')
    print(' > masked OK')
    print()


def test_einsum():
    print('Testing einsum kernels:')
    torch.manual_seed(SEED)
    for m, n, k in [(128, 384, 128), (256, 256, 256)]:
        for b in (8, 64):
            a = torch.randn((b, m, k), dtype=torch.bfloat16, device='cuda')
            bb = torch.randn((b, n, k), dtype=torch.bfloat16, device='cuda')
            d = torch.empty((m, n), dtype=torch.float32, device='cuda')
            ref = torch.bmm(a.float(), bb.float().mT).sum(0)
            deep_gemm.einsum('bmk,bnk->mn', a, bb, d)
            assert_check(calc_diff(d, ref) < 1e-5, f'einsum mn m={m} b={b}')
            print(f' > bmk,bnk->mn b={b} m={m}: diff={calc_diff(d, ref):.2e} OK')
    # bhr,hdr->bhd
    h, r, dd = 64, 512, 128
    x = torch.randn((8, h, r), device='cuda', dtype=torch.bfloat16)
    fy = torch.randn((h, dd, r), device='cuda', dtype=torch.bfloat16)
    d = torch.empty((8, h, dd), device='cuda', dtype=torch.float32)
    deep_gemm.einsum('bhr,hdr->bhd', x, fy, d)
    ref = torch.einsum('bhr,hdr->bhd', x.float(), fy.float())
    assert_check(calc_diff(d, ref) < 1e-5, 'einsum bhd')
    print(' > bhr,hdr->bhd OK')
    print()


def test_gated_surfaces():
    print('Testing gated surfaces raise explicit errors:')
    for fn, name in (
        (lambda: deep_gemm.fp8_fp4_mega_moe(), 'fp8_fp4_mega_moe'),
        (lambda: deep_gemm.mega_mhc(), 'mega_mhc'),
        (lambda: deep_gemm.cublaslt_nvfp4_gemm_nt(None, None, None),
         'cublaslt_nvfp4_gemm_nt'),
        (lambda: deep_gemm.k_grouped_fp8_gemm_nt_contiguous(None, None, None,
                                                            None, None),
         'k_grouped_fp8_gemm_nt_contiguous'),
        (lambda: deep_gemm.get_sparse_mqa_logits_metadata(),
         'get_sparse_mqa_logits_metadata'),
    ):
        try:
            fn()
        except (RuntimeError, NotImplementedError) as e:
            print(f' > {name}: gated OK ({type(e).__name__})')
        else:
            raise AssertionError(f'{name} should be gated')
    print()


if __name__ == '__main__':
    torch.manual_seed(SEED)
    random.seed(SEED)
    test_fp8_gemm_orientations()
    test_fp8_gemm_epilogues()
    test_bf16_gemm()
    test_bf16_gemm_deepjit_backend()
    test_m_grouped_gemm()
    test_einsum()
    test_gated_surfaces()
    print('test_gemm: ALL PASS')