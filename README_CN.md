# deep-gemm-mars

[English](README.md)

## 1. 概述

DeepGEMM 是一个统一的高性能 tensor core 内核库，将现代大语言模型的关键计算
原语——GEMM（FP8、FP4、BF16）、融合 MoE（Mega MoE）、闪电索引器（lightning
indexer）的 MQA 打分、超连接（HyperConnection，HC）等——汇聚于单一代码库。

本仓库是 DeepGEMM 面向 **Mars HTHPCC 平台**的源码移植：

1. **契约保持**：保持上游 API 契约——函数签名、scale factor 约定与
   epilogue 语义。
2. **执行模型**：内核经 Mars GPU tensor core 路径执行；由于当前代 Mars GPU
   无 FP8 tensor core，FP8 负载经精确反量化（E4M3/E5M2 无损嵌入
   FP32/BF16）+ BF16/FP32 matmul（matmul 内 FP32 累加）执行。FP8 API 面
   本身在软件上完全可用；FP8 硬件加速为单列的硬件缺口（见第 2 节）。
3. **打包形态**：纯 Python wheel——无 JIT 编译、无 native 扩展。

> 上游：[deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)（MIT）。

> 版本线说明：`0.5.x` 为本移植自有版本线——上游历史中不存在 0.5.0（谱系
> 1.0.0 → 2.x，经全史检索核实）。移植基线 = 厂商栈集成代码所对应的上游
> 功能代际（2.6.x–2.9.x API 面）。详见 [AGENTS.md](AGENTS.md) 与
> [mars/docs/UPSTREAM-TRACK.md](mars/docs/UPSTREAM-TRACK.md)。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `v0.5.0`（tag） | 0.5.0 | 基线移植：GEMM/grouped/einsum/MQA logits/HC prenorm 契约面 + 诚实门控；已发布 wheel |
| `v0.5.1`（tag） | 0.5.1 | 新增 BF16 GEMM 可选 DeepJIT 后端路由（`backend='deepjit'`，deepjit-mars 扩展） |
| `main` | 0.5.1 线 | 当前开发线：完整功能测试闭环（`mars/tests/`，一键 runner）、FP4 入口诚实门控修复、性能观测 bench、`mars/` 文档集 |

## 2. 特性

**支持**（逐项验证见 [mars/reports/](mars/reports/) 与
[AGENTS.md](AGENTS.md)）：

- FP8（E4M3/E5M2）量化 GEMM：`fp8_gemm_nt/nn/tn/tt`，支持 1×128 per-token
  与 128×128 block recipe，FLOAT32 scale factor（packed UE8M0 输入透明
  解包）；执行为精确反量化 + BF16/FP32 matmul（matmul 内 FP32 累加），
  或 `torch_fp32` 高精度模式
- BF16 GEMM：`bf16_gemm_nt/nn/tn/tt`（原生 tensor core）
- M-grouped GEMM：contiguous（`grouped_layout`）与 masked（`masked_m`）
  布局，FP8 与 BF16 两侧，含上游别名
- Einsum：四个硬编码表达式（`bmk,bnk->mn`、`bhr,hdr->bhd`、
  `bhd,hdr->bhr`、`bhd,bhr->hdr`）+ `fp8_einsum`
- MQA logits（闪电索引器打分，weighted-ReLU 语义）：prefill 与 paged
  形态，FP8/BF16/INT8 操作数格式；调度 workspace API（含
  `workers_per_sm`）；INT8 paged-sparse 形态（schedule 格式为本移植
  定义，往返不变量已验证）
- `tf32_hc_prenorm_gemm`：误差补偿 TF32 prenorm GEMM（TF32 开/关均达
  FP32 级精度），split-K 形态
- 量化/布局工具：per-token/per-channel/per-block/per-custom-dims FP8
  量化、FP4 E2M1 软件量化、UE8M0 取整/打包、cast-back 反量化、no-TMA
  布局助手
- 运行时配置 API 与后端调度：`auto` / `hctlassEx` / `torch_bf16` /
  `torch_fp32` / `deepjit`（可选后端扩展缺失时自动回落）
- INT8 paged MQA logits 内核的 Triton 启动签名兼容 shim（使用 Triton
  启动语法的框架调用方）

**不支持**（诚实门控——显式报错 + 具体原因；含原因的完整清单见
[mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)）：

- FP4（E2M1）/ NVFP4 硬件操作数——当前代 Mars GPU 无 FP4 tensor core
  （硬件缺口）
- FP8 硬件 tensor core 执行路径——FP8 负载改经精确反量化路径执行
  （数值语义与上游 FP8 内核对齐）
- UE8M0 scale 格式作为内核执行模式——仅 FLOAT32 scale（与厂商集成
  约定一致）
- MegaMoE / MegaGate / mega_mhc、k-grouped（split-K wgrad）GEMM、PSUM
  操作数布局、SM100 contiguous-sparse MQA、FP8 输出 einsum 对、随机
  舍入 epilogue——超出范围，显式报错

## 3. 功能

核心能力：

1. 面向 LLM 权重/激活负载的 FP8/BF16 量化 GEMM（如 DeepSeek-V3/R1 风格
   的 block-scale FP8 GEMM）。
2. 闪电索引器 MQA 打分路径（DeepSeek-V4 风格，经框架集成触达）。
3. 用于索引缓存的 INT8 paged MQA logits。
4. 误差补偿超连接 prenorm GEMM。

**测试覆盖**（本项目涉及的覆盖类别；逐项清单见
[mars/reports/](mars/reports/)，真卡数据见 [AGENTS.md](AGENTS.md) §7）：

- 算子：**支持 21/32，覆盖率 65.6%**——全部 GEMM 内核路径
  （FP8/BF16 × 方向 × grouped）、MQA logits 家族（FP8/BF16/INT8 ×
  prefill/paged/sparse）、HC prenorm GEMM、量化原语；不支持项为硬件
  门控（FP4）或超范围融合面，逐项附具体原因。
- 函数 API：**支持 78/107，覆盖率 72.9%**（含 2 项复测后转支持）；参考
  集成（sglang/vllm 契约面）引用的全部 88 个 API 名均在位并被演练。
- 真机运行：6/6 套件 ALL PASS（`mars/tests/`，2026-12-24），另有性能
  观测 bench（绝对值见 [mars/PERF.md](mars/PERF.md)）。

## 4. 提示词

可复制入门提示词（完整版：[mars/PROMPT.md](mars/PROMPT.md)）：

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

## 5. 编译

```bash
python setup.py bdist_wheel
# 产物：dist/deep_gemm-<version>-py3-none-any.whl
```

详细步骤、隔离 venv 布局与可选后端：[mars/QUICK_START.md](mars/QUICK_START.md)。

## 6. 验证

```bash
bash mars/tests/run_all.sh --gpu 1          # 全部套件，GPU 排队 + 日志
bash mars/tests/run_all.sh --gpu 1 --bench  # + 性能观测
```

测试条件与逐项数据：[AGENTS.md](AGENTS.md) §7；用法：
[mars/docs/README.md](mars/docs/README.md)。

## 7. 运行（Demo）

```python
# 需 HPCC_PATH 在 `import torch` 前 export，且 GPU 空闲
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

[mars/tests/](mars/tests/) 下的套件即可端到端运行的 demo（量化 → GEMM →
参考对拍）。使用说明：[mars/QUICK_START.md](mars/QUICK_START.md)。

## 8. Requirements

- **硬件**：Mars GPU（测试前查空闲状态；共享机器须排队，勿抢卡）。
- **软件**：HTHPCC SDK ≥ 3.10；Mars HTHPCC PyTorch；Python ≥ 3.10。
- **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| PyTorch（Mars HTHPCC 版，[pytorch-mars](https://github.com/mzyuan-metax/pytorch-mars)） | 2.13.1 | 平台栈；仅运行依赖 |
| hctlassEx（可选） | — | 厂商 INT 原生后端；缺失时 auto 回落 |
| deep_jit（可选，[deepjit-mars](https://github.com/mzyuan-metax/deepjit-mars)） | — | `backend='deepjit'` BF16 GEMM 路由 |

依赖文件：[mars/requirements.txt](mars/requirements.txt)；安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

两个已发布版本线均以 tag 发布并附预编译纯 Python wheel；见
[Releases](../../releases) 页。

| Tag | 发布日期 | 内容 |
|---|---|---|
| `v0.5.0` | 2026-12-20 | 基线移植：契约面 + 门控面诚实报错 |
| `v0.5.1` | 2026-12-22 | 新增 BF16 GEMM 可选 DeepJIT 后端路由 |

诚实性说明：已发布的 `v0.5.0` / `v0.5.1` wheel 中 FP4-only 入口仍为 FP8
实现的静默别名（packed FP4 操作数会被错误解释——数值错误）；入口名级
诚实门控（`HardwareGapError`）在其后的 `main` 落地。详情与规避：
[mars/docs/KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md)。

许可与引用：见 [LICENSE](LICENSE)（MIT，保留上游版权）。若对本工作有帮
助，请引用原始工作：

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
