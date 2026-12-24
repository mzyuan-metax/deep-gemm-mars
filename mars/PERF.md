# PERF —— 性能基准与优化台账（deep-gemm-mars）

> 口径：**不强制相对基线**——记录对照口径与真实测得的绝对值 + 测试条件。
> 原始数据：`benchmarks/results-*.json`（脚本 `benchmarks/bench_gemm.py`）。
> 平台特性优化台账见文末（本轮无平台级优化项——定位为契约/功能等价层）。

## 测试条件（2026-12-24 实测）

| 项 | 值 |
|---|---|
| 设备 | Mars GPU（GPU1，空闲窗口，flock 排队） |
| torch | 2.13.1+torch2.13.1-hpcc3.10.2.6 |
| deep_gemm | 0.5.1（main 线 HEAD 树） |
| Python | 3.12.11 |
| 计时 | CUDA events，warmup 3 + median（20 次） |
| 参考口径 | 无官方/CPU 同口径基线——记录绝对值；对照列 = 同机 torch.matmul（hcBLAS backing）参考形态 |

## 实测绝对值（2026-12-24）

### BF16 GEMM（`bf16_gemm_nt`，auto 后端 = torch_bf16 → torch.matmul/hcBLAS）

| 形状 (M×N×K) | 中位时延 | TFLOPS | vs FP32 参考 diff |
|---|---|---|---|
| 4096×7168×7168（LLM 形） | 2.245 ms | **187.5** | 9.25e-09 |
| 4096×4096×4096 | 0.837 ms | **164.2** | 5.86e-09 |
| 8192×8192×8192 | 5.157 ms | **213.2** | 1.04e-08 |

注：同会话早一轮 LLM 形实测 201.3 TFLOPS（时钟波动区间 ~187–201）；
跨运行差异属正常（GPU 时钟/温度状态），以单次运行内一致口径为准。

### FP8 GEMM（`fp8_gemm_nt`，recipe=(1,128,128)）

**硬件门控口径**：当前代 Mars GPU 无 FP8 tensor core——FP8 面经精确反量化 +
BF16/FP32 matmul 执行，**测量时间含反量化开销**；下表为软件执行路径的真实
绝对值（非硬件 FP8 能力——后者在本平台不存在）。

| 形状 | 后端 | 中位时延 | TFLOPS | 语义轨 diff（vs FP32 反量化参考） |
|---|---|---|---|---|
| 4096³ | torch_bf16 | 2.736 ms | **50.2** | 4.54e-06 |
| 4096³ | torch_fp32 | 6.671 ms | **20.6** | **0.00e+00**（bit-exact，同调用形态 FP32 matmul） |
| 4096×7168×7168 | torch_bf16 | 6.626 ms | **63.5** | 4.53e-06 |

观察：FP8 软件路径吞吐为 BF16 原生路径的 ~27–34%（反量化 + 双操作数展开开销）；
`torch_fp32` 高精度轨 ~20.6 TFLOPS（语义轨验证专用，非生产路径）。

### MQA 打分（`fp8_mqa_logits` prefill，weighted-ReLU 语义）

| 配置 | 中位时延 |
|---|---|
| seq=512, kv=4096, heads=32, dim=64（decode 式因果窗口） | **1.559 ms** |

### HyperConnection（`tf32_hc_prenorm_gemm`，误差补偿路径）

| 配置 | 中位时延 | TFLOPS |
|---|---|---|
| m=512, n=7168, k=2048 | 2.046 ms | **7.3** |

注：hi/lo 误差补偿分解（双 matmul + 行平方和）为精度换吞吐形态；TF32 开/关
双环境精度均 1e-13 级（test_hyperconnection）。

## 可选后端对照（deepjit，供决策参考）

`backend='deepjit'` 路由到 deepjit-mars 扩展（本机未安装，运行时回落
torch_bf16）。该扩展的 kernel 路径在 deepjit-mars 仓实测（同机口径）：

| 形状 | hcBLAS（torch.matmul） | hcTriton | DeepGEMM(DeepJIT 版) |
|---|---|---|---|
| 4096³ | 194.5 TFLOPS | 84.9 | **115.2** |
| 8192³ | 225.1 | 88.6 | **121.0** |
| 4096×4096×14336 | 198.1 | 88.7 | **116.5** |

完整三方对比见 deepjit-mars `docs/BENCHMARK.md`。本仓只承担路由语义
（可达条件判定 + 回落），不承担该 kernel 的构建/发布。

## 平台特性性能优化台账

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应技能/提交 |
|---|---|---|---|---|---|---|
| （本轮无） | — | — | — | — | — | — |

说明：本移植定位为**契约/功能等价层**——FP8 面无硬件加速可用（反量化开销 +
BF16 tensor core 上限）；性能调优属后续工作（候选：hcTriton 原生 kernel 路线、
hctlassEx 原生 INT8 后端接入后的调度实测）。DeepJIT 后端路由为已交付的可选
性能通道（上表）。

## 复现

```bash
bash mars/tests/run_all.sh --gpu 1 --bench
# 或单独：
python mars/benchmarks/bench_gemm.py --iters 20   # 原始 JSON 落盘 benchmarks/
```
