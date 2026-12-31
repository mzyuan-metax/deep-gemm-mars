# deep-gemm-mars

[中文版](README_CN.md)

## 1. Overview

DeepGEMM is a unified high-performance tensor-core kernel library gathering
the key computation primitives of modern large language models — GEMMs
(FP8, FP4, BF16), fused MoE (Mega MoE), MQA scoring for the lightning
indexer, HyperConnection (HC) and more — in a single codebase.

This repository is the source port of DeepGEMM for the **Mars HTHPCC
platform**:

1. **Contract preservation**: the upstream API contract is preserved —
   signatures, scale-factor conventions, and epilogue semantics.
2. **Execution model**: kernels execute through Mars GPU tensor-core paths;
   FP8 workloads run via exact dequantization (E4M3/E5M2 losslessly embedded
   in FP32/BF16) with BF16/FP32 matmuls and FP32 accumulation, since the
   current Mars GPU generation has no FP8 tensor cores. The FP8 API surface
   itself is fully usable in software; hardware FP8 acceleration is a
   separately listed gap (see section 2).
3. **Packaging**: a pure Python wheel — no JIT compilation, no native
   extension.

> Upstream: [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) (MIT).

> Version line: the `0.5.x` line is this port's own version line — upstream
> history has no 0.5.0 (lineage 1.0.0 → 2.x, verified via full-history
> search). The port baseline is the upstream functional generation
> (2.6.x–2.9.x API surface) that the vendor stack integrations correspond
> to. Details: [AGENTS.md](AGENTS.md) and
> [mars/docs/UPSTREAM-TRACK.md](mars/docs/UPSTREAM-TRACK.md).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `v0.5.0` (tag) | 0.5.0 | Baseline port: GEMM/grouped/einsum/MQA logits/HC prenorm contract surface + honest gating; released wheel |
| `v0.5.1` (tag) | 0.5.1 | Adds the optional DeepJIT backend routing for BF16 GEMM (`backend='deepjit'`, deepjit-mars extension) |
| `main` | 0.5.1 line | Current development line: full functional-test loop (`mars/tests/`, one-click runner), FP4 entry-point honest gating fix, performance observation bench, `mars/` documentation set |

## 2. Features

**Supported** (per-item verification in
[mars/reports/](mars/reports/) and [AGENTS.md](AGENTS.md)):

- FP8 (E4M3/E5M2) scaled GEMM: `fp8_gemm_nt/nn/tn/tt` with 1×128 per-token
  and 128×128 block recipes, FLOAT32 scale factors (packed UE8M0 inputs
  transparently unpacked); executed as exact dequantization + BF16/FP32
  matmul (FP32 accumulation inside the matmul), or `torch_fp32`
  high-precision mode
- BF16 GEMM: `bf16_gemm_nt/nn/tn/tt` (native tensor cores)
- M-grouped GEMMs: contiguous (`grouped_layout`) and masked (`masked_m`)
  layouts, FP8 and BF16 sides, with upstream alias names
- Einsum: the four hardcoded expressions (`bmk,bnk->mn`, `bhr,hdr->bhd`,
  `bhd,hdr->bhr`, `bhd,bhr->hdr`) + `fp8_einsum`
- MQA logits (lightning indexer scoring, weighted-ReLU semantics): prefill
  and paged forms, FP8/BF16/INT8 operand formats; scheduling workspace APIs
  (incl. `workers_per_sm`); INT8 paged-sparse form (schedule format defined
  by this port, round-trip invariant verified)
- `tf32_hc_prenorm_gemm`: error-compensated TF32 prenorm GEMM (FP32-level
  accuracy with TF32 on or off), split-K form
- Quantization/layout utilities: per-token/per-channel/per-block/
  per-custom-dims FP8 quantization, FP4 E2M1 software quantization, UE8M0
  rounding/packing, cast-back dequantization, no-TMA layout helpers
- Runtime configuration APIs and backend dispatch: `auto` / `hctlassEx` /
  `torch_bf16` / `torch_fp32` / `deepjit` (optional backends fall back
  automatically when the extension is absent)
- Triton launch-signature compatibility shim for the INT8 paged MQA logits
  kernel (framework callers using Triton launch syntax)

**Not supported** (honest gating — explicit errors with concrete reasons;
full list with causes in [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)):

- FP4 (E2M1) / NVFP4 hardware operands — no FP4 tensor cores on the current
  Mars GPU generation (hardware gap)
- Hardware FP8 tensor-core execution path — FP8 workloads run through the
  exact-dequantization path instead (numerical semantics aligned with the
  upstream FP8 kernels)
- UE8M0 scale format as a kernel execution mode — FLOAT32 scales only
  (matches the vendor integration convention)
- MegaMoE / MegaGate / mega_mhc, k-grouped (split-K wgrad) GEMMs, PSUM
  operand layout, SM100 contiguous-sparse MQA, FP8-output einsum pairs,
  stochastic-rounding epilogues — out of scope, explicit errors

## 3. Functionality

Core capabilities:

1. FP8/BF16 scaled GEMM for LLM weight/activation workloads
   (e.g. DeepSeek-V3/R1-style block-scale FP8 GEMM).
2. Lightning-indexer MQA scoring paths (DeepSeek-V4-style, reached via
   framework integrations).
3. INT8 paged MQA logits for index caching.
4. Error-compensated hyperconnection prenorm GEMM.

**Test coverage** (categories this project covers; per-item lists in
[mars/reports/](mars/reports/), real-card data in [AGENTS.md](AGENTS.md) §7):

- Operators: **21/32 supported, coverage 65.6%** — all GEMM kernel paths
  (FP8/BF16 × orientations × grouped), MQA logits family (FP8/BF16/INT8 ×
  prefill/paged/sparse), HC prenorm GEMM, quantization primitives; unsupported
  items are hardware-gated (FP4) or out-of-scope fused surfaces, each with a
  concrete reason.
- Function API: **78/107 supported, coverage 72.9%** (including 2 entries
  converted to supported after re-verification); all 88 API names referenced
  by the reference integrations (sglang/vllm contract surface) are present
  and exercised.
- Real-card run: 6/6 suites ALL PASS (`mars/tests/`, 2026-12-24), plus
  performance observation bench (absolute values in
  [mars/PERF.md](mars/PERF.md)).

## 4. Prompt

Copy-paste starter prompt (full version: [mars/PROMPT.md](mars/PROMPT.md)):

```text
Port-verify deep-gemm-mars on a Mars HTHPCC machine:
1. Check GPU idle (ht-smi); pick an idle GPU, queue with flock.
2. Build: python setup.py bdist_wheel  (pure Python, no GPU toolchain).
3. Install into an isolated venv: pip install --no-index --no-deps dist/deep_gemm-*.whl
4. Run the full loop: bash mars/tests/run_all.sh --gpu <N> --bench
   (HPCC_PATH is exported automatically; must precede `import torch`).
5. Judge: every suite ends with ALL PASS; gated surfaces must raise with
   concrete reasons; FP8 semantics track vs the FP32 dequantized reference.
```

## 5. Build

```bash
python setup.py bdist_wheel
# artifact: dist/deep_gemm-<version>-py3-none-any.whl
```

Details, isolated-venv layout and optional backends: [mars/QUICK_START.md](mars/QUICK_START.md).

## 6. Verify

```bash
bash mars/tests/run_all.sh --gpu 1          # all suites, GPU lock + logs
bash mars/tests/run_all.sh --gpu 1 --bench  # + performance observation
```

Test conditions and per-item data: [AGENTS.md](AGENTS.md) §7; usage:
[mars/docs/README.md](mars/docs/README.md).

## 7. Run (Demo)

```python
# requires HPCC_PATH exported before `import torch`, and an idle GPU
import torch
import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8, per_block_cast_to_fp8

a = torch.randn((4096, 7168), device='cuda', dtype=torch.bfloat16)
b = torch.randn((7168, 7168), device='cuda', dtype=torch.bfloat16)
a_q, a_sf = per_token_cast_to_fp8(a, use_ue8m0=False)      # 1x128 recipe
b_q, b_sf = per_block_cast_to_fp8(b, use_ue8m0=False)      # 128x128 recipe
d = torch.empty((4096, 7168), device='cuda', dtype=torch.bfloat16)
deep_gemm.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), d,
                      recipe=(1, 128, 128), backend='torch_bf16')
```

The suites under [mars/tests/](mars/tests/) are runnable end-to-end demos
(quantize → GEMM → reference comparison). Usage notes:
[mars/QUICK_START.md](mars/QUICK_START.md).

## 8. Requirements

- **Hardware**: Mars GPU (check idle state before testing; shared machines
  must queue, never preempt).
- **Software**: HTHPCC SDK ≥ 3.10; Mars HTHPCC PyTorch; Python ≥ 3.10.
- **Key dependencies**:

| Dependency | Version | Note |
|---|---|---|
| PyTorch (Mars HTHPCC build, [pytorch-mars](https://github.com/mzyuan-metax/pytorch-mars)) | 2.13.1 | platform stack; runtime dependency only |
| hctlassEx (optional) | — | vendor INT native backend; auto fallback when absent |
| deep_jit (optional, [deepjit-mars](https://github.com/mzyuan-metax/deepjit-mars)) | — | `backend='deepjit'` BF16 GEMM routing |

Dependency file: [mars/requirements.txt](mars/requirements.txt); installer:
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh) (offline-aware).

## 9. Release status

Both released version lines ship as tags with a prebuilt pure-Python wheel
attached; see the [Releases](../../releases) page.

| Tag | Released | Contents |
|---|---|---|
| `v0.5.0` | 2026-12-20 | Baseline port: contract surface + honest gating of gated surfaces |
| `v0.5.1` | 2026-12-22 | Adds the optional DeepJIT backend routing for BF16 GEMM |

Honesty note: in the released `v0.5.0` / `v0.5.1` wheels the FP4-only entry
points are still silent aliases of the FP8 implementation (packed FP4
operands would be misinterpreted — numerically wrong results); the
entry-point-level honest gating (`HardwareGapError`) landed on `main`
afterwards. Details and workaround:
[mars/docs/KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md).

License and citation: see [LICENSE](LICENSE) (MIT, upstream copyright
retained). If this work helps your research, please cite the original work:

```bibtex
@misc{deepgemm2025,
      title={DeepGEMM: clean and efficient BLAS kernel library on GPU},
      author={Chenggang Zhao and Zhean Xu and Liang Zhao and Jiashi Li and Chenhao Xu and Anyi Xu and Shengyu Liu and Kexing Zhou and Kuai Yu},
      year={2025},
      publisher = {GitHub},
      howpublished = {\url{https://github.com/deepseek-ai/DeepGEMM}},
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
