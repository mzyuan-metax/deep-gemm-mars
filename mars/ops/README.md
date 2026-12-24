# mars/ops —— 算子测试脚本与报告（deep-gemm-mars）

> 算子库项目类型专属目录（§6A.9）。本仓算子测试代码与明细的落点：

| 内容 | 落点 |
|---|---|
| 算子测试脚本 | [`../tests/`](../tests/)——test_gemm.py（FP8/BF16 GEMM 双轨）、test_attention.py（MQA logits 家族）、test_hyperconnection.py（prenorm GEMM） |
| 一键运行 | `bash ../tests/run_all.sh --gpu 1` |
| 覆盖率总结清单（四态） | [`../reports/ops-coverage.md`](../reports/ops-coverage.md)（21/32 = 65.6%） |
| 函数 API 清单（四态） | [`../reports/api-coverage.md`](../reports/api-coverage.md)（76/105 = 72.4%） |
| 性能观测 | [`../PERF.md`](../PERF.md) + [`../benchmarks/`](../benchmarks/)（原始 JSON） |
| 逐项明细（用法/判读） | [`../docs/README.md`](../docs/README.md) |

## 算子面速览（明细见 reports/ops-coverage.md）

- **GEMM kernel 路径**：FP8（E4M3/E5M2，软件反量化执行）/ BF16（原生 tensor
  core）× nt/nn/tn/tt × m-grouped（contiguous/masked）+ einsum/fp8_einsum +
  cuBLASLt 命名面 + DeepJIT 可选后端路由；
- **MQA 打分算子**：prefill/paged/paged-sparse × FP8/BF16/INT8 + Triton 启动
  签名 shim；
- **HyperConnection**：tf32_hc_prenorm_gemm（误差补偿，split-K）；
- **门控面**（显式报错）：FP4/NVFP4（硬件）、MegaMoE 家族、k-grouped、
  PSUM、contiguous sparse、FP8 输出对、随机舍入 epilogue、UE8M0 kernel 格式。
