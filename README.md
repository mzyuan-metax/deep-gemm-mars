# deep-gemm-mars

## 概述

DeepGEMM 是一个统一的高性能 tensor core 算子库，汇集了现代大语言模型的关键计算原语——
GEMM（FP8、FP4、BF16）、融合 MoE（Mega MoE）、lightning indexer 的 MQA 打分、
HyperConnection（HC）等——于单一 CUDA 代码库中；所有 kernel 通过 DeepJIT 运行时编译，
安装期无需 CUDA 编译。本仓库是 DeepGEMM 面向 Mars HTHPCC 平台的源码移植：保留上游
API 契约（签名、scale factor 约定、epilogue 语义），执行层替换为 Mars GPU tensor core
路径（BF16/FP32 精确反量化语义 + 可选 hctlassEx 原生 INT8 后端）。

> 上游源：[deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)（MIT）。
> **Mars 版本**：`DeepGEMM0.5.0-hpcc3.10.2.6`——本仓发布版本标识；其余版本线信息见
> tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：

- FP8（E4M3/E5M2）缩放 GEMM：`fp8_gemm_nt/nn/tn/tt`（及 `fp8_fp4_gemm_*` 别名面），
  1×128 per-token 与 128×128 block 配方、FLOAT32 scale factor（packed UE8M0 输入
  透明解包）；执行为 FP8 精确反量化 + BF16 tensor core matmul（matmul 内 FP32 累加），
  或 `torch_fp32` 高精度模式
- BF16 GEMM：`bf16_gemm_nt/nn/tn/tt`（原生 BF16 tensor core）
- M-grouped GEMM：contiguous（`grouped_layout`）与 masked（`masked_m`/`expected_m`）
  两种布局，FP8 与 BF16 双面；`fp8_m_grouped_gemm_nt_masked` 等上游别名
- Einsum：`bmk,bnk->mn`、`bhr,hdr->bhd`、`bhd,hdr->bhr`、`bhd,bhr->hdr` 四个硬编码
  表达式（BF16 输入，FP32 求值）+ `fp8_einsum`
- MQA logits（lightning indexer 打分，weighted-ReLU 语义）：prefill 与 paged 两形态，
  FP8/BF16/INT8 三种操作数格式；调度 workspace API（`get_paged_mqa_logits_metadata`，
  含 `workers_per_sm`）；INT8 paged sparse（published blocks）形态（schedule 格式由本
  移植定义，见 AGENTS.md）
- `tf32_hc_prenorm_gemm`：误差补偿 TF32 prenorm GEMM（TF32 开/关两种环境设置下均达
  FP32 级精度），支持 split-K 形态
- 量化/布局工具：per-token / per-channel / per-block / per-custom-dims FP8 量化、
  FP4 E2M1 量化、UE8M0 取整与打包、cast-back 反量化、no-TMA 布局助手（恒等语义）
- 运行时配置 API：`set/get_num_sms`、`tc_util`、`pdl`、deterministic、compile-mode
  状态、contiguous 布局对齐（`get/set_mk_alignment_for_contiguous_layout` 等）
- 后端调度：`auto` / `hctlassEx` / `torch_bf16` / `torch_fp32` / `deepjit`（`hctlassEx`
  安装时承担 INT8 原生调度，FP8 面回落 BF16 路径；`deepjit` 把 BF16 GEMM 路由到
  `deep_jit` HPCC 扩展的 JIT 编译 kernel——来自 deepjit-mars 项目，实测 4096³ 约
  115.2 TFLOPS，明显优于通用 hcTriton 84.9 TFLOPS；未安装扩展或形状不满足 128x128x32
  对齐时自动回落 torch_bf16）
- Triton 启动签名兼容 shim：`deep_gemm.kernels.mqa.int8.triton_paged`
  （INT8 paged MQA logits，供以 Triton 启动语法调用该 kernel 的框架代码无缝使用）

**不支持 / 已知限制**（细节与实测见 [AGENTS.md](AGENTS.md)）：

- FP4（E2M1）硬件操作数与 NVFP4：当前代 Mars GPU 硬件无 FP4 tensor core（显式报错）
- 硬件 FP8 tensor core JIT 执行路径：本栈不存在（离线构建工具链无法翻译 FP8
  tensor-core PTX，且当前代 Mars GPU 无 FP8 tensor core）——FP8 工作负载经精确
  反量化路径执行，数值语义与上游 FP8 kernel 对齐（FP32 累加）
- UE8M0 scale 格式 kernel 执行：仅 FLOAT32 scale（UE8M0 仅作为 packed 输入编码接受）
- MegaMoE / MegaGate / mega_mhc（超连接融合 kernel）：超出移植范围（显式报错）
- k-grouped（split-K wgrad）GEMM：超出移植范围（显式报错；框架集成无消费方）
- grouped GEMM 的 PSUM 操作数布局：使用 `masked_m`/`grouped_layout` 标准布局
- SM100 contiguous sparse MQA 形态、einsum 的 FP8 输出对：门控（显式报错）
- 随机舍入（stochastic rounding）epilogue：门控

**模型量化支持**（真卡实测门控口径，`calc_diff` 归一化差异）：

| 量化形态 | 支持状态 | 实测门控 |
|---|---|---|
| BF16 激活 × BF16 权重 | 原生 tensor core | < 1e-3（vs FP32 参考） |
| FP8 E4M3：1×128 per-token 激活 × 128×128 block 权重 | 精确反量化仿真执行 | 语义轨：`torch_fp32` < 1e-6，`torch_bf16` < 3e-2（vs 反量化 FP32 参考）；量化轨 < 1e-2（vs 原始 BF16 参考） |
| FP8 E5M2 | 同上 | 同上 |
| INT8 per-token（scale 折入权重）MQA logits | 原生 INT8 执行 | < 1e-4（量化噪声级，vs 反量化参考） |
| TF32 prenorm GEMM | 误差补偿路径 | < 1e-8（上游同门控） |
| FP4 / NVFP4 / UE8M0 kernel 格式 | 不支持（硬件/栈缺口，显式报错） | — |

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.5.0 | 当前版本线：GEMM/grouped/einsum/MQA logits/HC prenorm 全契约面 + 诚实门控 |
| `v0.5.0` | 0.5.0 | 与 tag 同版本的发布分支 |

## 编译

前置条件：Python ≥ 3.10 与 Mars HTHPCC 版 PyTorch（含 torch 运行时即可；纯 Python
包，无需 GPU 编译工具链）。

```bash
pip install .                      # 或离线：
python setup.py bdist_wheel        # 产物 dist/*.whl
pip install --no-index --no-deps dist/deep_gemm-*.whl
```

完整构建环境、隔离 venv 口径与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python tests/test_gemm.py
python tests/test_attention.py
python tests/test_utils.py
python tests/test_hyperconnection.py
python tests/test_contract.py
```

测试条件：Mars GPU、装有 Mars HTHPCC 版 torch 的隔离 venv；FP8/INT8 对拍参考为
FP32 反量化参考（语义轨）与原始 BF16 matmul（量化轨）；逐项测试数据见
[AGENTS.md](AGENTS.md) §6。

## 运行

```python
import torch
import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8, per_block_cast_to_fp8

a = torch.randn((4096, 7168), device='cuda', dtype=torch.bfloat16)
b = torch.randn((7168, 7168), device='cuda', dtype=torch.bfloat16)
a_q, a_sf = per_token_cast_to_fp8(a, use_ue8m0=False)          # 1x128 配方
b_q, b_sf = per_block_cast_to_fp8(b, use_ue8m0=False)          # 128x128 配方
d = torch.empty((4096, 7168), device='cuda', dtype=torch.bfloat16)
deep_gemm.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), d,
                      recipe=(1, 128, 128), backend='torch_bf16')
```

- Demo 案例：`tests/` 五个套件即最小可运行 demo（含量化→GEMM→对拍全链路）
- 模型：DeepSeek-V3/R1 系 FP8 block-scale GEMM 工作负载、DeepSeek-V4 lightning
  indexer 打分路径（经框架集成调用）
- 算子性能：FP8 面为反量化仿真执行——性能受 BF16 tensor core 与反量化开销约束
  （当前代硬件无 FP8 加速）；BF16/INT8/TF32 面为原生 tensor core 路径。基线数据见
  [AGENTS.md](AGENTS.md) §6

### DeepJIT 后端性能（BF16 GEMM，真机）

`bf16_gemm_nt/nn/tn/tt(..., backend='deepjit')` 走 deepjit-mars 的 JIT HPCC 后端：

| 形状 (M×N×K) | hcBLAS (`torch.matmul`) | hcTriton | DeepGEMM(DeepJIT 版) |
|---|---|---|---|
| 4096³ | 194.5 TFLOPS | 84.9 | **115.2** |
| 8192³ | 225.1 | 88.6 | **121.0** |
| 4096×4096×14336 | 198.1 | 88.7 | **116.5** |

完整三方对比（含 hctlassEx BF16、±% 与 MMA 峰值基线）见 deepjit-mars 仓库
`docs/BENCHMARK.md`。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT，上游版权保留）；若对您的研究有帮助，请引用
原始工作：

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