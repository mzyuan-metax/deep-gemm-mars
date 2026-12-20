"""Hyperconnection prenorm GEMM verification (upstream 1e-8 gate)."""

import torch

import deep_gemm
from deep_gemm.testing import assert_check, calc_diff


def test_hc_prenorm_gemm():
    print('Testing hyperconnection prenorm GEMM:')
    torch.manual_seed(0)
    for a_dtype in (torch.bfloat16, torch.float32):
        for m in (13, 137, 1024):
            for n, k in [(24, 1024), (24, 512)]:
                for num_splits in (None, 8):
                    a = torch.randn((m, k), dtype=a_dtype, device='cuda')
                    b = torch.randn((n, k), dtype=torch.float, device='cuda')
                    d = torch.empty((m, n), dtype=torch.float, device='cuda') \
                        if num_splits is None else \
                        torch.empty((num_splits, m, n), dtype=torch.float,
                                    device='cuda')
                    s = torch.empty((m,), dtype=torch.float, device='cuda') \
                        if num_splits is None else \
                        torch.empty((num_splits, m), dtype=torch.float,
                                    device='cuda')
                    deep_gemm.tf32_hc_prenorm_gemm(a, b, d, s,
                                                   num_splits=num_splits)
                    final_d = d if num_splits is None else d.sum(0)
                    final_s = s if num_splits is None else s.sum(0)
                    ref_d = a.float() @ b.T
                    ref_s = a.float().square().sum(-1)
                    diff = max(calc_diff(final_d, ref_d),
                               calc_diff(final_s, ref_s))
                    assert_check(diff < 1e-8,
                                 f'{a_dtype} m={m} n={n} k={k} '
                                 f'splits={num_splits}: {diff:.3e}')
                    print(f' > {a_dtype} m={m} k={k} splits={num_splits}: '
                          f'diff={diff:.3e} OK')
    print()


def test_hc_prenorm_tf32_modes():
    print('Testing prenorm GEMM under both TF32 ambient settings:')
    torch.manual_seed(0)
    a = torch.randn((256, 512), dtype=torch.bfloat16, device='cuda')
    b = torch.randn((24, 512), dtype=torch.float, device='cuda')
    ref_d = a.float() @ b.T
    for allow in (True, False):
        torch.backends.cuda.matmul.allow_tf32 = allow
        d = torch.empty((256, 24), dtype=torch.float, device='cuda')
        s = torch.empty((256,), dtype=torch.float, device='cuda')
        deep_gemm.tf32_hc_prenorm_gemm(a, b, d, s)
        diff = calc_diff(d, ref_d)
        assert_check(diff < 1e-8, f'tf32={allow}: {diff:.3e}')
        print(f' > allow_tf32={allow}: diff={diff:.3e} OK')
    torch.backends.cuda.matmul.allow_tf32 = False
    print()


if __name__ == '__main__':
    torch.manual_seed(0)
    test_hc_prenorm_gemm()
    test_hc_prenorm_tf32_modes()
    print('test_hyperconnection: ALL PASS')