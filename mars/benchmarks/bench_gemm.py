#!/usr/bin/env python3
"""Performance observation bench for deep-gemm-mars (Mars HTHPCC).

Records REAL absolute numbers (no fabricated baselines) with explicit test
conditions, per the mars/PERF.md convention.  Covers:

  * BF16 GEMM (``bf16_gemm_nt``) at 4096^3 / 8192^3 / LLM shape --
    TFLOPS via the auto backend (torch_bf16 on this stack);
  * FP8 GEMM (``fp8_gemm_nt``) at 4096^3 and an LLM shape on both
    ``torch_bf16`` and ``torch_fp32`` backends -- TFLOPS + semantic-track
    diff vs the FP32 dequantized reference (the dequantization overhead is
    part of the measured number: there is no FP8 hardware path here);
  * FP8 prefill MQA logits (latency);
  * ``tf32_hc_prenorm_gemm`` (latency, split-K form).

Usage (inside the test venv with Mars torch, GPU visible):

    python mars/benchmarks/bench_gemm.py [--iters N] [--out results.json]

Timing: CUDA events, warmup + median of ``--iters`` timed iterations.
"""

import argparse
import json
import os
import platform
import sys
import time

# HPCC_PATH must precede `import torch` on the Mars stack.
os.environ.setdefault('HPCC_PATH', '/opt/hpcc')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                '..', '..')))

import torch  # noqa: E402

import deep_gemm  # noqa: E402
from deep_gemm.testing import calc_diff  # noqa: E402
from deep_gemm.utils.math import (  # noqa: E402
    per_token_cast_to_fp8, per_block_cast_to_fp8, per_custom_dims_cast_to_fp8)


def _time_fn(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1e3)  # seconds
    times.sort()
    return times[len(times) // 2]  # median


def bench_gemm(label, m, n, k, iters):
    torch.manual_seed(0)
    a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    b = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
    d = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
    fn = lambda: deep_gemm.bf16_gemm_nt(a, b, d)  # noqa: E731
    t = _time_fn(fn, iters)
    tflops = 2.0 * m * n * k / t / 1e12
    ref = (a.float() @ b.float().mT).to(torch.bfloat16)
    diff = float(calc_diff(d, ref))
    print(f' > {label} bf16_gemm_nt m={m} n={n} k={k}: '
          f'{t * 1e3:.3f} ms, {tflops:.1f} TFLOPS (diff={diff:.2e})')
    return {'kernel': f'{label} bf16_gemm_nt', 'm': m, 'n': n, 'k': k,
            'seconds_median': t, 'tflops': round(tflops, 1),
            'diff_vs_fp32_ref': diff}


def bench_fp8_gemm(label, m, n, k, backend, iters):
    torch.manual_seed(0)
    a_orig = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    b_orig = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
    a_q, a_sf = per_token_cast_to_fp8(a_orig, use_ue8m0=False)
    b_q, b_sf = per_block_cast_to_fp8(b_orig, use_ue8m0=False)
    d = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
    fn = lambda: deep_gemm.fp8_gemm_nt(  # noqa: E731
        (a_q, a_sf), (b_q, b_sf), d, recipe=(1, 128, 128), backend=backend)
    t = _time_fn(fn, iters)
    tflops = 2.0 * m * n * k / t / 1e12
    # Semantic-track sanity: FP32 dequantized reference (once, not timed).
    a_deq = a_q.to(torch.float32)
    b_deq = b_q.to(torch.float32)
    a_sf_e = a_sf.repeat_interleave(128, dim=1)[:, :k]
    b_sf_e = b_sf.repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
    ref = (a_deq * a_sf_e) @ (b_deq * b_sf_e).mT
    diff = float(calc_diff(d, ref.to(d.dtype)))
    print(f' > {label} fp8_gemm_nt[{backend}] m={m} n={n} k={k}: '
          f'{t * 1e3:.3f} ms, {tflops:.1f} TFLOPS (semantic diff={diff:.2e})')
    return {'kernel': f'{label} fp8_gemm_nt[{backend}]', 'm': m, 'n': n,
            'k': k, 'backend': backend, 'seconds_median': t,
            'tflops': round(tflops, 1), 'semantic_diff': diff}


def bench_mqa_logits(iters):
    """FP8 prefill MQA logits, decode-style causal window."""
    torch.manual_seed(0)
    seq_len, seq_len_kv, heads, dim = 512, 4096, 32, 64
    q = torch.randn((seq_len, heads, dim), device='cuda',
                    dtype=torch.bfloat16)
    kv = torch.randn((seq_len_kv, dim), device='cuda', dtype=torch.bfloat16)
    weights = torch.randn((seq_len, heads), device='cuda',
                          dtype=torch.float32)
    ks = torch.zeros(seq_len, dtype=torch.int32, device='cuda')
    ke = (torch.arange(seq_len, dtype=torch.int32, device='cuda')
          + (seq_len_kv - seq_len))
    max_seqlen_k = int((ke - ks).max().item())
    q_fp8 = q.to(torch.float8_e4m3fn)
    kv_fp8, kv_sf = per_custom_dims_cast_to_fp8(kv, (0,), False)
    fn = lambda: deep_gemm.fp8_mqa_logits(  # noqa: E731
        (q_fp8, None), (kv_fp8, kv_sf), weights, ks, ke, max_seqlen_k)
    t = _time_fn(fn, iters)
    out = fn()
    # Compressed window form: row m carries (ke[m]-ks[m]) valid columns, the
    # rest stay -inf (clean_logits fill); every row must cover at least the
    # smallest window (seq_len_kv - seq_len).
    finite_counts = torch.isfinite(out).sum(dim=1)
    assert int(finite_counts.min().item()) >= seq_len_kv - seq_len, \
        'MQA logits: row window coverage below the minimal window'
    print(f' > fp8_mqa_logits prefill seq={seq_len} kv={seq_len_kv} '
          f'h={heads} d={dim}: {t * 1e3:.3f} ms')
    return {'kernel': 'fp8_mqa_logits prefill', 'seq_len': seq_len,
            'seq_len_kv': seq_len_kv, 'heads': heads, 'dim': dim,
            'seconds_median': t}


def bench_prenorm(iters):
    torch.manual_seed(0)
    m, n, k = 512, 7168, 2048
    a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    b = torch.randn((n, k), device='cuda', dtype=torch.float32)
    d = torch.empty((m, n), device='cuda', dtype=torch.float32)
    s = torch.empty((m,), device='cuda', dtype=torch.float32)
    fn = lambda: deep_gemm.tf32_hc_prenorm_gemm(a, b, d, s)  # noqa: E731
    t = _time_fn(fn, iters)
    tflops = 2.0 * m * n * k / t / 1e12
    print(f' > tf32_hc_prenorm_gemm m={m} n={n} k={k}: '
          f'{t * 1e3:.3f} ms, {tflops:.1f} TFLOPS')
    return {'kernel': 'tf32_hc_prenorm_gemm', 'm': m, 'n': n, 'k': k,
            'seconds_median': t, 'tflops': round(tflops, 1)}


def _sanitize_device_name(name):
    """Repo red line: no X-series GPU model identifiers in committed content —
    record the generic 'Mars GPU' (SM count carries the technical identity)."""
    import re
    if name and re.search(r'X\s?\d{3}', str(name)):
        return 'Mars GPU'
    return str(name) if name else 'Mars GPU'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    assert torch.cuda.is_available(), 'no CUDA device visible'
    dev = torch.cuda.get_device_properties(torch.cuda.current_device())
    env = {
        'date': __import__('time').strftime('%Y-%m-%d %H:%M:%S %z'),
        'device': _sanitize_device_name(getattr(dev, 'name', '')),
        'sm_count': getattr(dev, 'multi_processor_count', None),
        'torch': torch.__version__,
        'deep_gemm': deep_gemm.__version__,
        'python': platform.python_version(),
        'hpcc_path': os.environ.get('HPCC_PATH', ''),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
        'iters': args.iters,
        'timing': 'CUDA events, warmup 3 + median',
        'note': ('FP8 entries execute via exact dequantization + BF16/FP32 '
                 'matmul (no FP8 tensor cores on this GPU generation); the '
                 'measured time includes dequantization overhead.'),
    }
    print('Environment:', json.dumps(env, ensure_ascii=False, indent=2))

    results = []
    results.append(bench_gemm('llm-shape', 4096, 7168, 7168, args.iters))
    results.append(bench_gemm('square', 4096, 4096, 4096, args.iters))
    results.append(bench_gemm('square', 8192, 8192, 8192, args.iters))
    results.append(bench_fp8_gemm('square', 4096, 4096, 4096,
                                  'torch_bf16', args.iters))
    results.append(bench_fp8_gemm('square', 4096, 4096, 4096,
                                  'torch_fp32', max(5, args.iters // 4)))
    results.append(bench_fp8_gemm('llm-shape', 4096, 7168, 7168,
                                  'torch_bf16', max(5, args.iters // 4)))
    results.append(bench_mqa_logits(args.iters))
    results.append(bench_prenorm(args.iters))

    payload = {'environment': env, 'results': results}
    out = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'results-{}.json'.format(
            __import__('time').strftime('%Y%m%d-%H%M%S')))
    with open(out, 'w') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f'\nbench_gemm: DONE -> {out}')


if __name__ == '__main__':
    main()
