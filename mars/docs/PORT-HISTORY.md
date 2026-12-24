# 版本移植记录（PORT-HISTORY）—— deep-gemm-mars

> 表格化逐版本记录：日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 |
> 真卡验证结论 | 对应分支/tag。「转支持记录」表见文末（§5A 机制）。

## 版本记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12（发布日核实 12-20） | 厂商参考包自有版本线 **0.5.0**（= 上游功能代际 2.6.x–2.9.x API 面；上游谱系 1.0.0 → 2.x **无 0.5.0**，`git log -S"0.5.0"` 全史核实） | 3.10.2.6 | 纯 Python 契约层移植：JIT CUDA FP8 模板执行层 → torch tensor core 精确反量化路径（E4M3/E5M2 ⊂ FP32/BF16 无损 + FP32 累加）；backend 调度 kwarg（auto/hctlassEx/torch_bf16/torch_fp32）；诚实门控面（FP4 硬件/MegaMoE/k-grouped/PSUM/随机舍入等显式报错）；Triton 启动签名 shim（vllm-mars 调用形态）；量化/布局工具移植 | 无（定位为契约/功能等价层；FP8 面无硬件加速，反量化开销 + BF16 tensor core 上限） | 5 套件 ALL PASS（test_gemm/test_attention/test_utils/test_hyperconnection/test_contract）；wheel `deep_gemm-0.5.0+deepgemm0.5.0.hpcc3.10.2.6-py3-none-any.whl` 隔离 venv 安装实测 | `v0.5.0` + tag `v0.5.0`（Release 已发布） |
| 2026-12-24 | 同上（DeepJIT 后端集成） | 3.10.2.6 | `backend='deepjit'` 枚举 + `bf16_gemm_nt/nn/tn/tt` backend kwarg；可达条件判定（deep_jit 扩展可导入 + BF16 + 128/128/32 对齐 + 连续 2-D CUDA + 无 epilogue）；扩展缺失显式报错、形状不符回落 torch_bf16；kernel 源 = deepjit-mars `examples/deepgemm-cpp/`（本仓只做路由，不构建扩展） | DeepJIT BF16 GEMM 4096³ 115.2 TFLOPS（vs hcTriton 84.9；hcBLAS 194.5——详见 deepjit-mars docs/BENCHMARK.md） | deepjit 路由语义真卡实证（test_gemm 扩展缺失跳过 + test_mars_platform 显式报错/回落断言） | `v0.5.1` 分支 |
| 2026-12-24 | main 基线同步（benchmark 数字） | 3.10.2.6 | README/AGENTS benchmark 数字同步（仅文档） | — | — | `main` |
| 2026-12-24 | **功能测试闭环（本会话）** | 3.10.2.6 | ① `mars/tests/` 测试闭环：五套件自 `tests/` 归入 + 新增 `test_mars_platform.py`（后端调度/门控诚实性/FP8 软件执行探针/locality/运行时状态 7 项）+ `run_all.sh` 一键运行（HPCC_PATH 自动 export + flock GPU 排队 + 日志落盘）；② **FP4 入口诚实门控修复**：`fp4_gemm_nt`/`m_grouped_fp4_gemm_nt_contiguous`/`m_grouped_fp4_gemm_nt_masked` 由静默别名改为显式 `HardwareGapError`（v0.5.0 静默数值错误实证 max-rel 683.8）；③ `__version__` 0.5.0→0.5.1 与 wheel 元数据对齐；④ 性能观测基准 `mars/benchmarks/bench_gemm.py`（真实绝对值） | bench 实测（GPU1，torch 2.13.1+hpcc3.10.2.6）：bf16_gemm_nt LLM 形 187.5 TFLOPS / 8192³ 213.2；fp8_gemm_nt[torch_bf16] 4096³ 50.2（语义轨 4.54e-6）/ LLM 形 63.5；fp8_gemm_nt[torch_fp32] 20.6（语义轨 0.00e+00）；fp8_mqa_logits prefill 1.559 ms；tf32_hc_prenorm 7.3 TFLOPS | **main：6/6 套件 ALL PASS**（含新增平台套件）；**v0.5.0：5/5 套件 ALL PASS**（独立树复跑）；FP4 探针 v0.5.0=静默错误 / main=诚实门控；bench 全过 | `main`（增量提交）；`v0.5.1` 待 cherry-pick 评估 |

## 分支等价性比对（2026-12-24，git fetch 后逐对 diff --stat）

| 分支对 | 树 SHA | 结论 |
|---|---|---|
| `main` vs `origin/v0.5.1` | 86961e57… vs 270d9b4b… | **不等价**：仅 AGENTS.md/README.md 文档差异（main 多 benchmark 数字同步提交）；**代码树逐字节一致**——main 测试覆盖 v0.5.1 代码 |
| `main` vs `v0.5.0` | 86961e57… vs 1d0df388… | **不等价**：v0.5.0 无 DeepJIT 后端（gemm.py/runtime.py/setup.py/tests 差异 6 文件 +160/−27）——分别测试 |
| `v0.5.0` vs `origin/v0.5.1` | 1d0df388… vs 270d9b4b… | **不等价**：v0.5.1 = v0.5.0 + DeepJIT 后端集成 |

测试覆盖结论：main（≡ v0.5.1 代码）跑 6 套件全量 + bench；v0.5.0 独立树跑其
出厂 5 套件 + FP4 入口探针（差异面取证）。

## 转支持记录（§5A 机制）

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| `init_dist` / `uneven_all_gather`（utils.dist 2 条） | 2026-12-24 / main 功能测试闭环窗口 | 2026-12-24 / main | **环境受阻致初判未成立，非能力缺口**：纯 torch.distributed 直通（无平台专有逻辑）；初判探针撞 GPU1 外部负载窗口（htkwCreateQueueBlock 超时） | 卡空闲窗口复测（单 rank 退化场景；多 rank 属 HCCL 框架集成范畴，不在本仓验证面） | `DIST-PROBE-OK`：world=1，uneven_all_gather 输出与输入逐位一致，进程组建立/销毁正常 | 本会话 docs 更新（api-coverage I 节） |

说明：v0.5.0 → main 的 FP4 入口变化为**文档-实现一致性修复**（静默数值错误 →
诚实门控），FP4 硬件缺口本身未变，不构成转支持（KNOWN-ISSUES #1）。

## 反哺去向（§0.10 追溯）

| 类别 | 目标技能 | 经验摘要 | 日期 |
|---|---|---|---|
| ① 项目技能 | `mars-hpcc-deep-gemm` | 功能测试闭环（mars/tests/ 6 套件 + run_all.sh 一键口径）、FP4 静默别名坑（int8 payload 无 FP4 检测时静默误算）、deepjit 显式请求报错语义、分支等价比对方法、bench 真实绝对值 | 2026-12-24 |
| ② 平台技能 | `mars-hpcc-gpu-specs` / `mars-hpcc-transformer-engine`（互证） | FP8 硬件门控双口径：TE 批=契约层显式 is_*_available()=False；本包=API 可用 + 软件反量化执行 + 硬件加速缺口分列登记——「FP8 功能支持」与「FP8 硬件加速不支持」不得混同 | 2026-12-24 |
| ③ 项目规范技能 | `mars-hpcc-github`（只记录） | 纯 Python 契约层项目的四态清单口径：别名入口合并计数、门控面计一条、硬件门控原因分类（硬件门控/编译器缺口/上游未实现/有意裁剪） | 2026-12-24 |

技能更新稿：`/home/yuanmingzhuo/dsh-space/deepgemm-mars-work/skill-update-SKILL.md`
（项目技能 `mars-hpcc-deep-gemm` 完整版更新稿）。

## 审计记录（ledger 摘要）

| 日期 | 场景 | 对象 | 结论 |
|---|---|---|---|
| 2026-12-24 | 全树红线审计（audit.sh） | main 工作树 | 见 PORT-HISTORY 同目录会话记录；推送前门禁结论记入交付报告 |
