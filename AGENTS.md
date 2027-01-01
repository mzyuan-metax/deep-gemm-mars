# AGENTS.md —— deep-gemm-mars

## 1. 仓库概述

- **项目**：DeepGEMM（FP8/BF16 GEMM + MQA 打分算子库）面向 Mars HTHPCC 平台的源码
  移植。上游：[deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)（MIT）。
- **内部版本线**：包版本 `0.5.0` = 厂商参考包的自有版本线（上游仓库历史中不存在
  0.5.0——上游谱系 1.0.0 → 2.x；经 `git log -S"0.5.0"` 全史核实）。移植基线 =
  **厂商栈集成代码所对应的上游功能代际**（2.6.x–2.9.x API 面：`fp8_gemm_nt` recipe
  接口、`fp8_m_grouped_gemm_nt_masked` 别名、mqa logits 家族、`tf32_hc_prenorm_gemm`、
  `transform_sf_into_required_layout`、mega_moe 家族名称）+ 厂商扩展面（backend 调度
  kwarg、`workers_per_sm`、INT8/BF16 mqa logits 变体、INT8 paged sparse schedule）。
- **Mars 版本标识**：`DeepGEMM0.5.0-hpcc3.10.2.6`（0.5.1 起 `DeepGEMM0.5.1-hpcc3.10.2.6`，0.5.2 起 `DeepGEMM0.5.2-hpcc3.10.2.6`）。wheel 本地版本段经 setuptools
  规范化后实测形态：`deep_gemm-0.5.0+deepgemm0.5.0.hpcc3.10.2.6-py3-none-any.whl`
  （大写归一为小写、连字符归一为点；`pip install` 实测可解析，`pip show` 回读一致）；
  0.5.1 线实测：`deep_gemm-0.5.1+deepgemm0.5.1.hpcc3.10.2.6-py3-none-any.whl`
  （2026-12-24 真机构建安装回读一致；`__init__.__version__` 已同步 0.5.1）。
- **目标栈**：Mars GPU（当前代 Mars 架构）。
  执行层 = PyTorch（hcBLAS backing）tensor core 路径；无 JIT 编译、无 native 扩展
  （纯 Python wheel，py3-none-any）。
- **分支布局**：`main`（基线）+ `v0.5.0`（版本分支，与 tag 同名）+ `v0.5.1`（DeepJIT 后端集成）。

## 2. 迁移规则与工具

- 通用方法论见本地技能 `mars-hpcc-offline-build`（§7.2 厂商 wheel 取证四件套 +
  A-lite 路线决策树）与 `mars-hpcc-github`（发布规范）。本包为**纯 Python API 层
  移植**——无源栈→hpcc 符号转换需求（无 native 代码），`mars-hpcc-convert` 不适用。
- **厂商 wheel 取证结论（如实记录）**：厂商 deep_gemm 参考 wheel **不可得**——三查
  记录：(1) 真卡机全盘检索（指定 wheel 目录 31 件全列表无 deep_gemm；全文件系统
  find、各 venv site-packages、vllm-build 各 wheelhouse、SDK deb 目录均无）；
  (2) 厂商运行时镜像探测（sglang-mars 1.0 与 vllm-mars 0.35 镜像内 pip list + find
  双空）；(3) 公开渠道无厂商 DeepGEMM 移植 fork。
- **替代契约蓝图**（取证替代物，本仓 API 面的依据）：厂商栈集成代码——
  - sglang 侧 `deep_gemm_wrapper/`（configurer：hpcc 上 UE8M0 关、TMA 对齐关、
    DSV4 index cache 走 INT8；entrypoint：**"Mars DeepGEMM accepts a backend
    override; the upstream API does not"**，backend = hctlassEx（可导入时）否则
    torch_bf16；`get_paged_mqa_logits_metadata(..., workers_per_sm=8)`）；
  - sglang 侧 DSV4 `index_logits.py` / `candidate_table.py`（`int8_mqa_logits` /
    `int8_paged_mqa_logits` / `int8_paged_sparse_mqa_logits` /
    `get_paged_sparse_mqa_logits_metadata` 调用形态与输出约定）；
  - vllm 侧 `utils/deep_gemm.py`（INT8 paged MQA 的 Triton 启动签名——
    `deep_gemm.kernels.mqa.int8.triton_paged.int8_paged_mqa_logits_kernel[(grid,)]`
    全位置参数 + constexpr kwargs，含 `pipeline="cpasync"`/`scenario="storeCoalesce"`
    hcTriton 后端选项；fused page 布局 `[block_size*D int8][block_size fp32 scales]`；
    注释 **"mars does not support E8M0 for now, so we will always use FLOAT32"**）；
  - 厂商 `hctlassEx` wheel 勘察（W8A8/W8A16/W4A16 INT 量化 GEMM 原生包——厂商
    deep_gemm 的 INT8 原生后端候选；无 FP8 入口）。
- **厂商 FP8 在 Mars 的处理方式定论**（由上述证据链得出）：厂商在 Mars 上**不走
  FP8 硬件 tensor core**——deep_gemm 的 FP8 面经软件路径执行（backend 调度：
  hctlassEx 原生 INT8 / torch_bf16 回落），UE8M0 与 TMA 全关（FLOAT32 scale、原生
  scale 布局），INT8 面保留为 Triton kernel（hcTriton 后端选项实付）。本移植的
  执行语义与此对齐：FP8 = 精确反量化（E4M3/E5M2 ⊂ FP32/BF16）+ BF16/FP32 matmul
  + FP32 累加。
- **路线决策记录**（A-lite 决策树）：上游 JIT CUDA FP8 模板路线 = 死路（当前代 Mars GPU
  无 FP8 tensor core；cu-bridge 无 PTX 指令级翻译，mma.sync e4m3/e5m2
  全拒；SDK cute SM90/SM100 架构性不兼容）→ 选**纯 Python 契约层 + torch 执行后端**
  （与厂商集成代码暴露的 backend 形态一致）；hcTriton 原生 kernel 路线未采用
  （厂商 INT8 Triton kernel 源不可得，torch 执行语义等价且稳健；hcTriton 已知缺口
  见技能清单）。

## 3. 目录结构

```
deep_gemm/
├── __init__.py              # 公共 API 面（上游签名 + backend kwarg）+ 配置状态
├── runtime.py               # 运行时状态/后端调度（替代上游 JIT 引擎）
├── kernels/
│   ├── gemm.py              # FP8/BF16 GEMM、grouped、einsum（核心数值面；FP4-only 入口诚实门控）
│   ├── attention.py         # MQA logits 家族（prefill/paged/sparse，FP8/BF16/INT8）
│   ├── hyperconnection.py   # tf32_hc_prenorm_gemm（误差补偿）+ mega_mhc 门控
│   ├── gated.py             # 诚实门控面（显式报错 + 原因）
│   └── mqa/int8/triton_paged.py  # Triton 启动签名兼容 shim（框架调用方兼容）
├── utils/                   # math（量化原语，上游移植）/ layout（no-TMA 语义）/ dist
└── testing/                 # bench/calc_diff/assert 助手（上游移植 + Mars 适配）
mars/                        # 移植新增文件统一目录（见 mars/README.md）
├── tests/                   # 六个验证套件 + run_all.sh 一键入口（HPCC_PATH 自动 export + flock GPU 排队）
├── reports/                 # 四态覆盖率清单（ops-coverage / api-coverage）
├── benchmarks/              # 性能观测脚本 + 原始结果 JSON
├── docs/                    # PORT-HISTORY / KNOWN-ISSUES / PORT-DIFF / UPSTREAM-TRACK + 索引
├── ops/                     # 算子测试入口（指向 tests/ 与 reports/）
├── scripts/install_deps.sh  # 离线感知依赖安装
└── QUICK_START / ENV / PERF / PROMPT / requirements.txt / README.orig.md
```

## 4. 构建指南

纯 Python 包——**无 GPU 编译工具链依赖**（不需要 cu-bridge/htcc；无 MAX_JOBS 类
并发约束）：

```bash
# 构建（fa-venv 或任意含 setuptools 的 py3.10+ 环境均可；不向环境安装任何东西）
python setup.py bdist_wheel          # 产物 dist/deep_gemm-0.5.0+...-py3-none-any.whl

# 隔离 venv 安装（不动共享环境）
python -m venv ~/venv-deepgemm
~/venv-deepgemm/bin/pip install --no-index --no-deps dist/deep_gemm-*.whl
```

- SDK 版本覆盖：`DG_HPCC_SDK_VERSION=<ver> python setup.py bdist_wheel`
  （默认 3.10.2.6；只影响 wheel 本地版本段）。
- 运行依赖：Mars HTHPCC 版 torch（实测 2.13.1+torch2.13.1-hpcc3.10.2.6）；
  `hctlassEx` 为可选 INT8 原生后端（未安装时 auto 调度回落 torch_bf16）。
- 运行环境口径（真卡）：`LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib`；
  `CUDA_VISIBLE_DEVICES` 选空闲卡（`ht-smi` 查占用）。
- 导入验证（隔离 venv 无 torch 时）：以含 torch 的环境 + `PYTHONPATH=<venv>/lib/python3.12/site-packages`
  运行 `python -c "import deep_gemm"`。

## 5. DeepJIT 后端（`backend='deepjit'`）

- 后端枚举新增 `deepjit`（`deep_gemm/runtime.py`）；`bf16_gemm_nt/nn/tn/tt` 新增
  `backend=` kwarg（其它 GEMM 入口同样接受 backend）。
- 可达条件：`deep_jit` Python 扩展可导入（`deep_jit.bf16_gemm_nt` 存在）、
  BF16 输入输出、M/N 为 128 倍数、K 为 32 倍数、连续 2-D CUDA 张量、
  无 alpha/c/epilogue。**语义口径（2026-12-24 实测澄清）**：显式
  `backend='deepjit'` 且扩展缺失 → `RuntimeError`（与显式 `hctlassEx` 行为
  一致，不静默降级）；`auto`/None 与「扩展在但形状/dtype 不符」→ 自动回落
  `torch_bf16`（不报错，保证 API 兼容）。
- 执行路径：`deep_jit.bf16_gemm_nt` → DeepJIT `Runtime<HPCC>` → htcc 编译/缓存 →
  `hcModuleLaunchKernel`。kernel 源来自 deepjit-mars 仓库 `examples/deepgemm-cpp/`。
- 性能（4096³）：DeepJIT 版 115.2 TFLOPS vs hcBLAS 194.5 vs hcTriton 84.9（详见
  deepjit-mars `docs/BENCHMARK.md`；本仓 mars/PERF.md 同步收录）。
- 已知：`deep_jit` 扩展不在本仓构建/发布（属于 deepjit-mars 仓库），本仓只做
  可选后端路由；扩展缺失时 `auto` 仍选 `hctlassEx`/`torch_bf16`。
  真机当前未安装该扩展（功能测试窗口实测：显式请求报错、auto 回落均实证）。

## 6. 已知问题与规避（实机踩坑）

1. **mars torch `.view(torch.float32)` 保留 size-1 尾维**：`(N, M, 4) int8 →
   .view(torch.float32)` 得 `(N, M, 1)` 而非 `(N, M)`——后续 `[:, None]` 广播产生
   3 维张量（einsum 维度报错）。规避：dtype view 后显式 `.reshape(N, M)`；本仓
   split 路径统一 `contiguous().reshape()`。
2. **mars torch `.view` 对非连续切片宽容**：非连续切片的 `.view` 未报错（标准
   torch 会 raise）——行为不可依赖。规避：一律 `contiguous().reshape()`。
3. **fp32 matmul 跨调用非确定性**（~1e-7 相对级，栈已知行为）：bf16 输出舍入在
   舍入边界翻转个别 ULP → epilogue 类断言门控取 1e-4（语义轨 GEMM 门控 1e-6 仍
   稳过，因对拍参考与 kernel 同调用形态）。
4. **`from .testing import *` 遮蔽 `utils` 包**：testing 命名空间内的 `utils` 子
   模块经星号导入覆盖 `deep_gemm.utils`。规避：`__init__.py` 不星号导入 testing
   （上游同样只 `from . import testing`）。
5. **TF32 环境设置鲁棒性**：`tf32_hc_prenorm_gemm` 的 hi/lo 误差补偿分解在
   `allow_tf32` 开/关两种环境下均达 1e-13 级（开=2x/3x-TF32 补偿；关=纯 FP32），
   调用方无需管理全局 TF32 状态。
6. **fp8 设备张量能力已验证**：mars torch 支持 `float8_e4m3fn`/`float8_e5m2` 设备
   张量、`.to(torch.float32)` 设备内转换、uint8 位视图；`torch._int_mm`（INT8
   matmul）可用——反量化执行路径的安全前提成立。
7. **einsum 表达式维度序**：`bhr,hdr->bhd` 是 per-head 批量 matmul（非单一 bmm），
   实现用 `torch.einsum` 直译表达式而非手工 bmm 重排。

## 7. 验证状态（真卡实测）

环境：Mars GPU×2，GPU0 功能验证；torch 2.13.1+torch2.13.1-hpcc3.10.2.6；
隔离 venv `~/venv-deepgemm`（wheel 安装 + pip 回读验证）；对拍参考 = FP32 反量化
参考（语义轨）+ 原始 BF16 matmul（量化轨）+ 上游移植参考实现（注意力）。

| 套件 | 覆盖面 | 结果 |
|---|---|---|
| test_gemm | FP8 E4M3/E5M2 × nt/nn/tn/tt × 3 shape × 2 backend：语义轨 torch_fp32 < 1e-6、torch_bf16 < 3e-2 全过；量化轨 < 1e-2（最小 shape 实测 4.6e-3）；epilogue bias/alpha/accumulate < 1e-4；BF16 GEMM 4 向 < 1e-3；grouped contiguous/masked（FP8+BF16，含零填充断言）；einsum 4 表达式 diff=0；门控面 5 项显式报错 | ALL PASS |
| test_attention | FP8 prefill MQA logits（2 shape，diff ≤ 9.7e-6）；INT8 prefill（9.5e-6）；FP8 paged（bit-exact 0.00e+00）；INT8 paged 1-D/2-D context（bit-exact）；Triton shim == 包入口（bit-exact）；INT8 paged sparse 往返不变量（sparse == full-at-selected，BF16 容差内） | ALL PASS |
| test_utils | 量化原语往返（per-token/per-block/per-channel < 1e-2；FP4 < 5e-2）；UE8M0 取整/打包往返；no-TMA 布局恒等；对齐助手；运行时配置状态；locality 单域语义 | ALL PASS |
| test_hyperconnection | prenorm GEMM 2 dtype × 3 m × 2 (n,k) × split-K：diff ≤ 1.6e-13（门控 1e-8，上游同门控）；TF32 开/关双环境 1.3e-13 | ALL PASS |
| test_contract | 厂商集成调用形态复现：sglang fp8_gemm_nt(recipe=(1,128,128), backend=...)、masked/contiguous grouped、get_paged_mqa_logits_metadata(workers_per_sm=8)、DSV4 INT8 三入口（位置参数形态）、vllm Triton 启动全参数形态、88 个 API 名存在性 | ALL PASS（终跑数据见交付报告） |

- **oracle 轨说明（如实）**：厂商 deep_gemm wheel 不可得（§2 三查记录）→ 无厂商
  二进制 oracle 对拍；oracle 轨 = 厂商栈集成代码契约语义参考（test_contract 逐
  调用形态复现）+ 上游移植参考实现（注意力对拍）+ FP32 反量化参考（GEMM 语义轨）。
- wheel：`dist/deep_gemm-0.5.0+deepgemm0.5.0.hpcc3.10.2.6-py3-none-any.whl`
  （33,981 B；sha256 见交付报告；隔离 venv `pip install --no-index --no-deps` 实测
  解析成功、`pip show` 回读一致、导入可用）。

### 7.1 功能测试闭环（2026-12-24，规范 v2 口径）

环境：Mars GPU×2，**GPU1**（flock `/home/test/.gpu-test.lock` 排队；GPU0 外部
服务负载勿动）；torch 2.13.1+torch2.13.1-hpcc3.10.2.6；隔离 venv `venv-deepgemm`
重装 main wheel（0.5.1，构建安装日志留真机 /tmp）。一键入口：
`bash mars/tests/run_all.sh --gpu 1 [--bench]`（HPCC_PATH 自动 export + flock +
日志落盘 `mars/tests/logs/<时间戳>/`）。

| 运行 | 结果 |
|---|---|
| **main（6 套件）** | test_gemm / test_attention / test_utils / test_hyperconnection / test_contract / **test_mars_platform（新增）** 全 PASS |
| **v0.5.0（独立树，出厂 5 套件）** | 全 PASS（分支树差异面独立验证） |
| FP4 入口探针 | v0.5.0：`fp4_gemm_nt` 静默别名、数值错误（max-rel 683.8 实证）；main：显式 `HardwareGapError`（修复后） |
| 性能观测 bench | bf16_gemm_nt LLM 形 187.5 / 8192³ 213.2 TFLOPS；fp8_gemm_nt[torch_bf16] 4096³ 50.2（语义轨 4.54e-6）/ LLM 形 63.5；fp8[torch_fp32] 20.6（语义轨 0.00e+00）；fp8_mqa_logits prefill 1.559 ms；tf32_hc_prenorm 7.3 TFLOPS（绝对值与条件见 mars/PERF.md，原始 JSON 入 mars/benchmarks/） |
| dist 单 rank 探针 | 初判窗口 GPU1 外部负载受阻（htkwCreateQueueBlock 超时）→ 卡空闲窗口复测通过：`DIST-PROBE-OK`（world=1，uneven_all_gather 逐位一致）——**转支持 ⬆️**（KNOWN-ISSUES #2 已解决，PORT-HISTORY 转支持记录登记） |

新增套件 test_mars_platform 覆盖面：后端解析语义（auto/显式不可用报错/无效名
ValueError/compute_dtype 映射）、FP8 软件执行诚实性探针（语义轨 < 1e-6 + fp8
设备张量能力）、FP4 入口门控（HardwareGapError + 原因文案）、MegaMoE 家族 11 项、
其它门控面（k-grouped/batched_syrk/symm/contiguous sparse/mega_mhc/三个 epilogue）、
locality 单域语义、运行时状态往返（18 项）。

**测试覆盖明细（§5A 四态清单）**：`mars/reports/ops-coverage.md`（算子 21/32 =
65.6%）、`mars/reports/api-coverage.md`（函数 API 78/107 = 72.9%，含 2 条转支持：
utils.dist）；不支持项逐条含原因（硬件门控/编译器缺口/上游未实现/有意裁剪）；
初判不支持本轮清零（dist 复测转支持）。复现入口：`mars/tests/run_all.sh`；
测试脚本用法：`mars/docs/README.md`。

**分支等价比对（2026-12-24）**：main vs v0.5.1 树不等价——仅 AGENTS.md/README.md
文档差异，**代码树逐字节一致**（main 测试覆盖 v0.5.1 代码）；v0.5.0 vs v0.5.1
不等价（DeepJIT 后端差异 6 文件 +160/−27）→ v0.5.0 独立树分别测试。证据与
逐对 diff 记录：`mars/docs/PORT-HISTORY.md`。

## 8. 已知限制 / 边界（调用方须知）

1. **FP8 = 仿真执行**：当前代 Mars GPU 无 FP8 tensor core，且离线构建工具链无法
   翻译 FP8 tensor-core PTX——FP8 GEMM/logits 经精确反量化（E4M3/E5M2 → FP32/BF16
   无损）+ BF16/FP32 matmul 执行。数值语义与上游 FP8 kernel 对齐（FP32 累加、
   block scale 语义一致）；`torch_fp32` 后端达 FP32 累加级精度（< 1e-6），
   `torch_bf16` 后端为 BF16 级（< 3e-2）。硬件 FP8 需下一代硬件（FP8 MMA 能力）
   + 工具链 PTX 翻译支持。
2. **FP4/NVFP4 门控**：硬件无 FP4——相关入口显式报错（`HardwareGapError`）。
   注意版本差异：main 线 `fp4_gemm_nt`/`m_grouped_fp4_gemm_nt_contiguous`/
   `m_grouped_fp4_gemm_nt_masked` 为诚实门控；**v0.5.0 线为静默别名**（packed
   FP4 操作数被按 FP8 解释、数值错误——2026-12-24 探针实证 max-rel 683.8，
   KNOWN-ISSUES #1）。v0.5.0 已发布不回填；调用方须用 main/v0.5.1+。
3. **UE8M0 kernel 格式不支持**：仅 FLOAT32 scale（与厂商集成一致）；packed UE8M0
   输入编码透明解包。
4. **MegaMoE / MegaGate / mega_mhc / k-grouped / PSUM 布局 / SM100 contiguous
   sparse / einsum FP8 输出对 / 随机舍入 epilogue**：显式报错门控（上游为
   SM100 对称内存/barrier 重融合或本栈无消费方面）。
5. **Triton shim = torch 执行**：`int8_paged_mqa_logits_kernel` 保留 Triton 启动
   签名（grid 下标/位置参数/constexpr kwargs 全兼容）但经 torch 执行——无真实
   Triton kernel 编译；grid/num_warps/pipeline/scenario 参数接受并忽略。功能等价、
   性能非 kernel 级。
6. **sparse schedule 格式为本移植定义**：`get_paged_sparse_mqa_logits_metadata` +
   `int8_paged_sparse_mqa_logits` 自洽闭环（消费者透传 opaque schedule），经
   sparse==full-at-selected 往返不变量验证；无厂商 oracle 逐位核对（格式内部
   约定，跨版本升级时需同版本配套）。
7. **INT8 paged 窗口约定**：1-D context_lens 下行 (b,t) 窗口
   `[0, caps[b] - next_n + t + 1)`（末 token 见全上下文）；2-D 下行窗口
   `[0, ctx[b,t])`——与 vllm-mars 包装层的 q_limits 语义对齐。
8. **nn/tn/tt 量化 SF 方向 = 形状推断 best-effort**：nt 为消费面 exhaustive 验证
   向；转置操作数的 SF 方向按形状兼容性 + 粒度合理性探测（双拟合时保原向）。
9. **grouped GEMM 填充行语义**：contiguous 布局 `ensure_zero_padding=True` 将
   layout=-1 行置零（确定性）；masked 布局超出 masked_m 的行不写（保持原值）。
10. **性能定位**：FP8 面无 FP8 加速（反量化开销 + BF16 tensor core 上限）；本移植
    定位为契约/功能等价层，性能调优属后续工作（hcTriton 原生 kernel 路线候选）。

## 9. 相关技能

- `mars-hpcc-offline-build`——离线真卡机构建/验证方法论（§7.2 取证四件套 + 决策树）
- `mars-hpcc-github`——仓库命名/README/AGENTS/Release 规范（本仓发布遵循）
- `mars-hpcc-gpu-specs`——Mars GPU 规格（INT8/FP16/BF16/TF32 能力矩阵、warp/MMA 口径）
- `mars-hpcc-dev-frameworks`——hcPyTorch/hcTriton 边界（torch.cuda 映射、后端缺口清单）