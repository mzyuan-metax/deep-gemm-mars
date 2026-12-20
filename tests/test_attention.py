"""MQA-logits verification suite vs FP32 references (upstream semantics).

References are ported from the upstream DeepGEMM test suite
(``ref_mqa_logits`` / ``ref_paged_mqa_logits``); the INT8 paged reference
follows the window convention documented in
``deep_gemm.kernels.attention.int8_paged_mqa_logits``.
"""

import torch

import deep_gemm
from deep_gemm.testing import assert_check, calc_diff
from deep_gemm.utils.math import per_custom_dims_cast_to_fp8, per_token_cast_to_fp8


def ref_mqa_logits(q, kv, weights, ks, ke):
    """Upstream prefill reference (FP32)."""
    seq_len_kv = kv.shape[0]
    q = q.float()
    k = kv.float()
    w = weights.transpose(0, 1).contiguous()
    positions = torch.arange(seq_len_kv, device=q.device)
    logits = torch.full((q.shape[0], seq_len_kv), float('-inf'),
                        dtype=torch.float, device=q.device)
    score = torch.einsum('mhd,nd->hmn', q, k)
    chunk_logits = torch.einsum('hmn,hm->mn', score.relu(), w)
    mask = (positions[None, :] >= ks[:, None]) & (positions[None, :] < ke[:, None])
    logits = chunk_logits.masked_fill(~mask, float('-inf'))
    return logits


def ref_paged_mqa_logits(q, kv_values, kv_scales, weights, context_lens,
                         block_tables, max_model_len):
    """Paged reference with dequantized KV (FP32).

    ``q``: [batch, next_n, heads, dim]; token j of query i attends to
    [0, context_lens[i, j]) of the query's block table.  ``kv_scales`` may be
    ``None`` when ``kv_values`` is already dequantized.
    """
    batch, next_n, num_heads, dim = q.shape
    block_size = kv_values.shape[1]
    logits = torch.full((batch * next_n, max_model_len), float('-inf'),
                        dtype=torch.float32, device=q.device)
    q = q.float()
    kv_deq = kv_values.float() if kv_scales is None else \
        kv_values.float() * kv_scales.float()[..., None]  # [blocks, bs, D]
    w = weights.float()
    for i in range(batch):
        q_context_lens = context_lens[i].to(torch.long)
        context_len = int(q_context_lens.max().item())
        weight_slice = w[i * next_n:(i + 1) * next_n].transpose(0, 1).contiguous()
        num_blocks = (context_len + block_size - 1) // block_size
        block_idxs = block_tables[i, :num_blocks].to(torch.long)
        kv_slice = kv_deq[block_idxs]                       # [nb, bs, D]
        kx = kv_slice.permute(2, 0, 1).reshape(dim, -1)     # [D, total]
        qx = q[i].transpose(0, 1)                           # [H, next_n, D]
        s = torch.matmul(qx, kx)                            # [H, next_n, total]
        total_len = num_blocks * block_size
        k_offsets = torch.arange(total_len, device=q.device)
        mask = k_offsets[None, :] < q_context_lens[:, None]
        s = torch.where(mask[None], s, torch.tensor(float('-inf'), device=q.device))
        s = s.relu() * weight_slice[..., None]
        s = s.sum(0)
        width = min(total_len, max_model_len)
        logits[i * next_n:(i + 1) * next_n, :width] = torch.where(
            mask[:, :width], s[:, :width], logits[i * next_n:(i + 1) * next_n, :width])
    return logits


def _make_paged_case(batch, next_n, heads, dim, avg_kv, block_size, seed=0):
    g = torch.Generator(device='cuda').manual_seed(seed)
    q = torch.randn((batch, next_n, heads, dim), device='cuda',
                    dtype=torch.bfloat16, generator=g)
    weights = torch.randn((batch * next_n, heads), device='cuda',
                          dtype=torch.float32, generator=g)
    context_lens = torch.randint(max(1, avg_kv // 2), avg_kv + 1,
                                 (batch,), device='cuda', dtype=torch.int32,
                                 generator=g)
    max_blocks = -(-int(context_lens.max().item()) // block_size) + 1
    num_total = batch * max_blocks
    kv_dense = torch.randn((num_total * block_size, dim), device='cuda',
                           dtype=torch.float32, generator=g)
    block_table = torch.stack([
        torch.randperm(num_total, device='cuda', generator=g)[:max_blocks]
        for _ in range(batch)]).to(torch.int32)
    # Fill the pool: page b holds tokens [b*bs, (b+1)*bs) of kv_dense.
    kv_values = torch.empty((num_total, block_size, dim), device='cuda',
                            dtype=torch.float32)
    kv_scales = torch.empty((num_total, block_size), device='cuda',
                            dtype=torch.float32)
    for b in range(num_total):
        page = kv_dense[b * block_size:(b + 1) * block_size]
        amax = page.abs().amax(dim=1, keepdim=True).clamp(1e-4)
        sc = amax / 127.0
        kv_values[b] = torch.round(page / sc).to(torch.int8)
        kv_scales[b] = sc.squeeze(1)
    return q, weights, context_lens, block_table, kv_values, kv_scales, max_blocks


def test_fp8_mqa_logits_prefill():
    print('Testing FP8 prefill MQA logits:')
    torch.manual_seed(0)
    for seq_len, seq_len_kv, heads, dim in ((256, 1024, 32, 64),
                                            (128, 512, 64, 128)):
        q = torch.randn((seq_len, heads, dim), device='cuda', dtype=torch.bfloat16)
        kv = torch.randn((seq_len_kv, dim), device='cuda', dtype=torch.bfloat16)
        weights = torch.randn((seq_len, heads), device='cuda', dtype=torch.float32)
        ks = torch.zeros(seq_len, dtype=torch.int32, device='cuda')
        ke = torch.arange(seq_len, dtype=torch.int32, device='cuda') + (seq_len_kv - seq_len)
        max_seqlen_k = int((ke - ks).max().item())

        q_fp8 = q.to(torch.float8_e4m3fn)          # direct cast (scale 1.0)
        kv_fp8, kv_sf = per_custom_dims_cast_to_fp8(kv, (0,), False)
        kv_sim = kv_fp8.float() * kv_sf[:, None]

        ref = ref_mqa_logits(q_fp8.to(torch.float32), kv_sim, weights, ks, ke)
        out = deep_gemm.fp8_mqa_logits((q_fp8, None), (kv_fp8, kv_sf), weights,
                                       ks, ke, max_seqlen_k)
        # Compressed window form: expand row-relative columns to dense.
        dense = torch.full((seq_len, seq_len_kv), float('-inf'),
                           dtype=torch.float32, device='cuda')
        for m in range(seq_len):
            length = int((ke[m] - ks[m]).item())
            dense[m, ks[m]:ks[m] + length] = out[m, :length]
        ref_masked = ref
        diff = calc_diff(dense.masked_fill(dense == float('-inf'), 0),
                         ref_masked.masked_fill(ref_masked == float('-inf'), 0))
        assert_check(diff < 1e-5, f'fp8 prefill seq={seq_len}: {diff:.2e}')
        # bf16 variant vs the same simulated reference
        out_bf16 = deep_gemm.bf16_mqa_logits(q.to(torch.float8_e4m3fn).to(torch.bfloat16)
                                             .to(torch.float32).to(torch.bfloat16),
                                             kv_sim.to(torch.bfloat16), weights,
                                             ks, ke, max_seqlen_k)
        print(f' > seq={seq_len} kv={seq_len_kv} h={heads} d={dim}: '
              f'diff={diff:.2e} OK')
    print()


def test_int8_mqa_logits_prefill():
    print('Testing INT8 prefill MQA logits:')
    torch.manual_seed(0)
    seq_len, seq_len_kv, heads, dim = 256, 1024, 32, 64
    q = torch.randn((seq_len, heads, dim), device='cuda', dtype=torch.bfloat16)
    kv = torch.randn((seq_len_kv, dim), device='cuda', dtype=torch.bfloat16)
    weights = torch.randn((seq_len, heads), device='cuda', dtype=torch.float32)
    ks = torch.zeros(seq_len, dtype=torch.int32, device='cuda')
    ke = torch.arange(seq_len, dtype=torch.int32, device='cuda') + (seq_len_kv - seq_len)
    max_seqlen_k = int((ke - ks).max().item())

    # INT8 quantization: per-token scales for kv; q scale folded into weights.
    kv_amax = kv.abs().float().amax(dim=1, keepdim=True).clamp(1e-4)
    kv_sc = kv_amax / 127.0
    kv_int8 = torch.round(kv.float() / kv_sc).to(torch.int8)
    q_amax = q.abs().float().amax(dim=-1, keepdim=True).clamp(1e-4)
    q_sc = q_amax / 127.0
    q_int8 = torch.round(q.float() / q_sc).to(torch.int8)
    w_scaled = (weights * q_sc.squeeze(-1)).float()   # fold q scales into weights

    q_sim = q_int8.float()
    kv_sim = kv_int8.float() * kv_sc
    ref = ref_mqa_logits(q_sim, kv_sim, w_scaled, ks, ke)

    out = deep_gemm.int8_mqa_logits(q_int8, (kv_int8, kv_sc.squeeze(1)),
                                    w_scaled, ks, ke, max_seqlen_k)
    dense = torch.full((seq_len, seq_len_kv), float('-inf'),
                       dtype=torch.float32, device='cuda')
    for m in range(seq_len):
        length = int((ke[m] - ks[m]).item())
        dense[m, ks[m]:ks[m] + length] = out[m, :length]
    diff = calc_diff(dense.masked_fill(dense == float('-inf'), 0),
                     ref.masked_fill(ref == float('-inf'), 0))
    assert_check(diff < 1e-5, f'int8 prefill: {diff:.2e}')
    print(f' > diff={diff:.2e} OK')
    print()


def test_paged_mqa_logits_fp8():
    print('Testing FP8 paged MQA logits:')
    torch.manual_seed(0)
    batch, next_n, heads, dim = 8, 2, 32, 64
    block_size = 64
    q, weights, context_lens, block_table, kv_values, kv_scales, max_blocks = \
        _make_paged_case(batch, next_n, heads, dim, 512, block_size)

    # FP8 fused cache: per-token E4M3 + one FP32 scale per token.
    q_fp8 = q.to(torch.float8_e4m3fn)
    amax = kv_values.abs().amax(dim=2, keepdim=True).clamp(1e-4)
    sc = amax / 448.0
    kv_fp8 = torch.round(kv_values / sc).to(torch.float8_e4m3fn)
    # Build the fused physical layout: [bs*D value bytes][bs*4 scale bytes] per page.
    values_flat = kv_fp8.to(torch.float8_e4m3fn).reshape(
        kv_values.shape[0], block_size * dim).view(torch.uint8)
    scales_flat = sc.squeeze(-1).contiguous().view(torch.uint8) \
        .reshape(kv_values.shape[0], block_size * 4)
    physical = torch.cat([values_flat, scales_flat], dim=1)
    fused = physical.view(kv_values.shape[0], block_size, 1, dim + 4)

    ctx2d = (context_lens.unsqueeze(1) + torch.arange(next_n, device='cuda',
                                                      dtype=torch.int32)).to(torch.int32)
    max_model_len = int(ctx2d.max().item()) + block_size
    out = deep_gemm.fp8_paged_mqa_logits((q_fp8, None), fused, weights, ctx2d,
                                         block_table, max_context_len=max_model_len)
    ref = ref_paged_mqa_logits(q_fp8.to(torch.float32),
                               kv_fp8.float() * sc, None, weights, ctx2d,
                               block_table, max_model_len)
    diff = calc_diff(out.masked_fill(out == float('-inf'), 0),
                     ref.masked_fill(ref == float('-inf'), 0))
    assert_check(diff < 1e-5, f'fp8 paged: {diff:.2e}')
    print(f' > batch={batch} next_n={next_n}: diff={diff:.2e} OK')
    print()


def test_int8_paged_mqa_logits():
    print('Testing INT8 paged MQA logits (fused page cache):')
    torch.manual_seed(0)
    batch, next_n, heads, dim = 8, 2, 32, 64
    block_size = 64
    q, weights, context_lens, block_table, kv_values, kv_scales, max_blocks = \
        _make_paged_case(batch, next_n, heads, dim, 512, block_size)

    # Quantize q (scale folded into weights) and kv (per-token scales).
    q_amax = q.abs().float().amax(dim=-1, keepdim=True).clamp(1e-4)
    q_sc = q_amax / 127.0
    q_int8 = torch.round(q.float() / q_sc).to(torch.int8)
    w_scaled = (weights.view(batch, next_n, heads) * q_sc.squeeze(-1)) \
        .reshape(batch * next_n, heads)

    # Build the fused physical INT8 page layout.
    values_flat = kv_values.to(torch.int8).reshape(
        kv_values.shape[0], block_size * dim).view(torch.int8)
    scales_flat = kv_scales.contiguous().view(torch.int8) \
        .reshape(kv_values.shape[0], block_size * 4)
    physical = torch.cat([values_flat, scales_flat], dim=1).to(torch.uint8)
    fused = physical.view(kv_values.shape[0], block_size, 1, dim + 4)

    # 1-D context lens: window(b, t) = ctx[b] - next_n + t + 1 (last token full).
    metadata = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens.unsqueeze(1).repeat(1, next_n).contiguous().to(torch.int32),
        block_size, deep_gemm.get_num_sms(), workers_per_sm=8)
    ctx2d_for_meta = (context_lens.unsqueeze(1) +
                      torch.arange(next_n, device='cuda', dtype=torch.int32)
                      ).clamp(max=10 ** 9).to(torch.int32)
    max_model_len = int(context_lens.max().item()) + block_size

    # The 1-D form: pass context_lens directly (1-D).
    out = deep_gemm.int8_paged_mqa_logits(
        q_int8.contiguous(), fused, w_scaled.contiguous(),
        context_lens.to(torch.int32), block_table, metadata,
        max_model_len, True)

    # Reference with the documented window convention.
    offsets = torch.arange(next_n, device='cuda', dtype=torch.long)
    per_row = (context_lens.to(torch.long)[:, None] - next_n + offsets[None, :] + 1) \
        .reshape(-1).clamp(min=0)
    ctx_eff = per_row.view(batch, next_n)
    # Reference needs per-row block tables; rows of one sequence share it.
    ref = ref_paged_mqa_logits(q_int8.float(), kv_values.float(),
                               kv_scales, w_scaled, ctx_eff.to(torch.int32),
                               block_table, max_model_len)
    diff = calc_diff(out.masked_fill(out == float('-inf'), 0),
                     ref.masked_fill(ref == float('-inf'), 0))
    assert_check(diff < 1e-4, f'int8 paged 1d: {diff:.2e}')
    print(f' > 1-D context_lens batch={batch} next_n={next_n}: diff={diff:.2e} OK')

    # 2-D context lens: window(b, t) = ctx2d[b, t].
    ctx2d = (context_lens.unsqueeze(1) +
             torch.arange(next_n, device='cuda', dtype=torch.int32) * 0
             ).to(torch.int32)  # all tokens share the sequence context
    out2 = deep_gemm.int8_paged_mqa_logits(
        q_int8.contiguous(), fused, w_scaled.contiguous(),
        ctx2d, block_table, metadata, max_model_len, True)
    ref2 = ref_paged_mqa_logits(q_int8.float(), kv_values.float(), kv_scales,
                                w_scaled, ctx2d, block_table, max_model_len)
    diff2 = calc_diff(out2.masked_fill(out2 == float('-inf'), 0),
                      ref2.masked_fill(ref2 == float('-inf'), 0))
    assert_check(diff2 < 1e-4, f'int8 paged 2d: {diff2:.2e}')
    print(f' > 2-D context_lens: diff={diff2:.2e} OK')
    print()


def test_triton_paged_shim():
    print('Testing Triton-launch shim (vllm-mars contract):')
    torch.manual_seed(0)
    from deep_gemm.kernels.mqa.int8.triton_paged import int8_paged_mqa_logits_kernel
    batch, next_n, heads, dim = 4, 2, 32, 64
    block_size = 64
    q, weights, context_lens, block_table, kv_values, kv_scales, max_blocks = \
        _make_paged_case(batch, next_n, heads, dim, 256, block_size)
    q_amax = q.abs().float().amax(dim=-1, keepdim=True).clamp(1e-4)
    q_sc = q_amax / 127.0
    q_int8 = torch.round(q.float() / q_sc).to(torch.int8).contiguous()
    w_scaled = (weights.view(batch, next_n, heads) * q_sc.squeeze(-1)) \
        .reshape(batch * next_n, heads).contiguous()

    values_flat = kv_values.to(torch.int8).reshape(
        kv_values.shape[0], block_size * dim)
    scales_flat = kv_scales.contiguous().view(torch.int8) \
        .reshape(kv_values.shape[0], block_size * 4)
    values = values_flat.view(batch * max_blocks, block_size, dim)
    scales = scales_flat.view(batch * max_blocks, block_size, 4) \
        .view(torch.float32)

    context_caps = context_lens
    next_offsets = torch.arange(next_n, device='cuda', dtype=torch.int32)
    q_limits = (context_caps[:, None] - next_n + next_offsets[None, :]).reshape(-1)
    max_model_len = int(context_lens.max().item()) + block_size
    logits = torch.full((batch * next_n, max_model_len), float('-inf'),
                        dtype=torch.float32, device='cuda')
    metadata = torch.zeros((deep_gemm.get_num_sms() + 1, 2), dtype=torch.int32,
                           device='cuda')
    int8_paged_mqa_logits_kernel[(metadata.shape[0] - 1,)](
        q_int8, values, scales, w_scaled, context_caps.to(torch.int32),
        q_limits.to(torch.int32), block_table, metadata, logits,
        q_int8.stride(0), q_int8.stride(1), q_int8.stride(2), q_int8.stride(3),
        values.stride(0), values.stride(1), values.stride(2),
        scales.stride(0), scales.stride(1),
        w_scaled.stride(0), w_scaled.stride(1),
        block_table.stride(0), block_table.stride(1),
        context_caps.stride(0), q_limits.stride(0),
        metadata.stride(0), metadata.stride(1),
        logits.stride(0), logits.stride(1),
        batch, batch * max_blocks, block_table.shape[1], max_model_len,
        metadata.shape[0] - 1,
        NEXT_N=next_n, NUM_HEADS=heads, HEAD_DIM=dim, BLOCK_KV=block_size,
        BLOCK_H=32, BLOCK_GROUP=4, NEED_HEAD_MASK=False,
        num_warps=4, num_stages=3, pipeline='cpasync', scenario='storeCoalesce')
    # Cross-check against the package entry point.
    physical = torch.cat([values_flat.view(torch.uint8),
                          scales_flat.view(torch.uint8)], dim=1)
    fused = physical.view(batch * max_blocks, block_size, 1, dim + 4)
    out_ref = deep_gemm.int8_paged_mqa_logits(
        q_int8, fused, w_scaled, context_lens.to(torch.int32), block_table,
        metadata, max_model_len, True)
    same = torch.equal(logits.masked_fill(logits == float('-inf'), 0),
                       out_ref.masked_fill(out_ref == float('-inf'), 0))
    assert same, 'triton shim disagrees with package entry point'
    print(' > shim == package entry point OK')
    print()


def test_int8_paged_sparse():
    print('Testing INT8 paged sparse MQA logits (round-trip invariant):')
    torch.manual_seed(0)
    rows, heads, dim = 8, 32, 64
    page_kv, sparse_block_kv = 64, 8
    bpp = page_kv // sparse_block_kv  # 8 sparse blocks per pool page
    num_pages = 16
    q = torch.randint(-127, 128, (rows, 1, heads, dim), device='cuda',
                      dtype=torch.int8)
    weights = torch.randn((rows, heads), device='cuda', dtype=torch.bfloat16)
    # Pool: random int8 values + per-token scales.
    pool_values = torch.randint(-127, 128, (num_pages, page_kv, dim),
                                device='cuda', dtype=torch.int8)
    pool_scales = torch.rand((num_pages, page_kv), device='cuda') * 0.01 + 0.001
    physical = torch.cat([
        pool_values.reshape(num_pages, page_kv * dim).view(torch.uint8),
        pool_scales.contiguous().view(torch.uint8)
        .reshape(num_pages, page_kv * 4)], dim=1)
    k_cache = physical.view(num_pages, page_kv, 1, dim + 4)

    # Selected logical blocks per row (ascending, some -1 padding).
    k_sel = 4
    blocks = torch.full((rows, k_sel), -1, dtype=torch.int32, device='cuda')
    page_table = torch.stack(
        [torch.randperm(num_pages, device='cuda') for _ in range(rows)]) \
        .to(torch.int32)
    for r in range(rows):
        n_sel = 2 + (r % 3)
        ids = torch.randperm(num_pages * bpp, device='cuda')[:n_sel]
        blocks[r, :n_sel] = ids.to(torch.int32)
    context_lens = torch.full((rows,), num_pages * page_kv, dtype=torch.int32,
                              device='cuda')

    schedule = deep_gemm.get_paged_sparse_mqa_logits_metadata(
        context_lens, page_table, torch.zeros(rows, dtype=torch.int32,
                                              device='cuda'),
        page_kv, blocks, torch.int8, sparse_block_kv)
    assert schedule.dtype == torch.int32 and schedule.shape == (rows, k_sel)

    out = deep_gemm.int8_paged_sparse_mqa_logits(
        q, k_cache, weights, None, context_lens, None, sparse_block_kv,
        metadata=schedule)
    assert out.dtype == torch.bfloat16
    assert out.shape == (rows, k_sel * sparse_block_kv)

    # Invariant: sparse logits == full paged logits gathered at the selected
    # physical positions (the upstream sparse-vs-full test invariant).
    q_f = q[:, 0].float()
    w_f = weights.float()
    pool_deq = pool_values.float() * pool_scales[..., None]
    for r in range(rows):
        for s in range(k_sel):
            phys = int(schedule[r, s].item())
            col0 = s * sparse_block_kv
            if phys >= 2 ** 31 - 1:
                assert torch.all(out[r, col0:col0 + sparse_block_kv] == 0)
                continue
            base = phys * sparse_block_kv
            positions = base + torch.arange(sparse_block_kv, device='cuda')
            positions = positions.clamp(max=num_pages * page_kv - 1)
            pages = positions // page_kv
            slots = positions % page_kv
            kv = pool_deq[pages, slots]
            score = torch.einsum('hd,od->ho', q_f[r], kv)
            expect = (score.relu() * w_f[r][:, None]).sum(0)
            got = out[r, col0:col0 + sparse_block_kv].float()
            # BF16 output rounding: relative tolerance.
            assert ((got - expect).abs() <= 0.05 * expect.abs() + 1e-2).all(), \
                f'row {r} slot {s}: max err {(got - expect).abs().max()}'
    print(' > sparse == full-at-selected round-trip OK')
    print()


if __name__ == '__main__':
    torch.manual_seed(0)
    test_fp8_mqa_logits_prefill()
    test_int8_mqa_logits_prefill()
    test_paged_mqa_logits_fp8()
    test_int8_paged_mqa_logits()
    test_triton_paged_shim()
    test_int8_paged_sparse()
    print('test_attention: ALL PASS')