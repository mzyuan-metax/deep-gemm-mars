# 相对上游差异清单（PORT-DIFF）—— deep-gemm-mars

> 人可读的移植差异清单，便于复盘与向上游回馈。上游：
> [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)（MIT）。
> 本移植为**纯 Python 契约层**路线（A-lite 决策树，见 AGENTS.md §2）：无
> vendor shim 补丁（无 native 代码、无符号替换需求），差异集中在执行层替换
> 与门控面。

## 1. 结构差异（上游 → 本移植）

| 上游形态 | 本移植形态 | 说明 |
|---|---|---|
| JIT CUDA 模板（`deep_gemm/jit/`，nvcc 运行时编译 FP8 MMA kernel） | `deep_gemm/runtime.py`（torch tensor core 执行层 + 后端调度，替代 JIT 引擎） | 上游 JIT 路线在本栈死路（无 FP8 tensor core + 工具链无 PTX 翻译）；compile-mode/compiled_dims 参数面保留为状态记录（API 兼容） |
| `deep_gemm/` 数值 kernel 实现（C++/CUDA 模板实例化） | `deep_gemm/kernels/{gemm,attention,hyperconnection,gated}.py`（torch 原语实现） | 签名/scale factor 约定/epilogue 语义与上游对齐；执行 = 精确反量化 + BF16/FP32 matmul + FP32 累加 |
| 无（上游 API 无 backend 概念） | 全 GEMM/注意力入口接受 `backend=` kwarg（auto/hctlassEx/torch_bf16/torch_fp32/deepjit） | **厂商扩展面**：Mars DeepGEMM 接受 backend 覆盖（上游 API 没有）——sglang deep_gemm_wrapper 契约 |
| 无 INT8/BF16 mqa logits 变体（上游 FP8/FP4 面） | `int8_mqa_logits` / `bf16_mqa_logits` / `int8_paged_mqa_logits` / `int8_paged_sparse_mqa_logits` + `get_paged_sparse_mqa_logits_metadata` | **厂商扩展面**：DSV4 index cache 走 INT8（sglang/vllm 集成契约）；sparse schedule 格式为本移植定义 |
| 无 | `deep_gemm/kernels/mqa/int8/triton_paged.py`（Triton 启动签名 shim） | **厂商扩展面**：vllm-mars 以 Triton 启动语法调用（grid 下标/位置参数/constexpr kwargs 含 `pipeline='cpasync'`/`scenario='storeCoalesce'`）；torch 执行 |
| 上游 `fp8_gemm_nt` 等 FP8-only 命名 | `fp8_fp4_gemm_*` 主实现 + `fp8_gemm_*`/`fp4_gemm_nt` 别名面 | FP4-only 入口在 main 线为显式 HardwareGapError（KNOWN-ISSUES #1） |
| SM100 对称内存 fusion（MegaMoE/MegaGate/mega_mhc）、contiguous sparse、FP8 输出对、随机舍入 epilogue | `deep_gemm/kernels/gated.py` 诚实门控（显式 RuntimeError/NotImplementedError + 可行动原因文案） | 超出移植范围的面一律显式报错，不静默 no-op |
| 上游 A100 legacy Triton kernel（`legacy/`） | 不移植（`__init__.py` try-import 守护） | 本栈全 GPU 世代走 tensor core 路径 |

## 2. 保留/移植的上游组件

- `utils/math.py`（量化原语：per-token/per-channel/per-block/per-custom-dims
  FP8、FP4 E2M1、UE8M0 取整/打包、cast-back）——上游直移；
- `utils/layout.py`（TMA 对齐助手——本平台 no-TMA 恒等语义）、`utils/dist.py`
  （torch.distributed 直通）；
- `testing/`（bench/calc_diff/assert 助手）——上游移植 + Mars 适配；
- epilogue 类面（Identity/Alpha 确定性语义；FP8CastWithClamp/随机舍入门控）；
- locality 域（单域诚实语义）；`experimental` 门控模块。

## 3. 构建系统差异

- 上游：CUDA 扩展 + JIT 运行时依赖；本移植：**纯 Python wheel**
  （`setup.py`/`pyproject.toml`，py3-none-any，无设备编译链）；
- 版本线：`BASE_VERSION`（setup.py）承载厂商自有版本线 0.5.x（上游谱系无
  0.5.0）；本地版本段 = mars 版本标识（PEP 440 `+` 例外）；
- `DG_HPCC_SDK_VERSION` 构建期覆盖（只影响 wheel 本地版本段）。

## 4. 删除/裁剪的上游文件

- JIT 模板全量（`csrc/`、模板实例化、TMA/SM90/SM100 专属路径）——执行层死路；
- A100 legacy Triton kernel；
- SM100 对称内存/barrier 重融合面（以门控占位保留 API 名）。

## 5. 平台守护与约定

- 无编译期守护宏（纯 Python）；运行期平台判定 = `torch.__version__` 含 'hpcc'
  （`runtime.is_hpcc_stack()`）与可选扩展可导入性（hctlassEx/deep_jit）；
- UE8M0/TMA：与厂商集成一致全关（FLOAT32 scale、原生 scale 布局）；packed
  UE8M0 输入编码透明解包。
