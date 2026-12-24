# 函数 API 覆盖率清单（api-coverage）—— deep-gemm-mars

> 四态口径（2026-12-24 规范 v2）：支持 ✅（真卡实测通过）/ 不支持 ❌（已确认缺口，
> 原因具体）/ 初判不支持 ⏳（待深挖，不计入分母）/ 转支持 ⬆️。
> **覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）**。
>
> 计数口径：按**唯一入口**计——同一实现的多名字别名（如 `fp8_gemm_nt` =
> `fp8_fp4_gemm_nt`、`fp8_m_grouped_gemm_nt_masked` = `m_grouped_fp8_gemm_nt_masked`）
> 合并计一条并在条目中注明别名面；模块级门控面（`experimental`）计一条。
> 消费方契约面核对：test_contract 复现厂商栈集成引用的 **88 个 API 名全部存在**
> （sglang deep_gemm_wrapper / DSV4 index-logits / vllm INT8 paged wrapper 三源）。
>
> 验证环境：Mars GPU（GPU1，flock 排队）、torch 2.13.1+torch2.13.1-hpcc3.10.2.6、
> 隔离 venv `venv-deepgemm`（wheel 0.5.1）。复现：`bash mars/tests/run_all.sh --gpu 1`
> （2026-12-24 实跑 6/6 套件 ALL PASS，含 test_mars_platform 门控诚实性 7 项）。

## 总结

| 状态 | 数量 |
|---|---|
| 支持 ✅ | 76 |
| 转支持 ⬆️ | 2 |
| 不支持 ❌ | 29 |
| 初判不支持 ⏳（不计分母） | 0 |
| **覆盖率** | **78/107 = 72.9%** |

## A. GEMM 入口（20/30 支持）

**支持（✅，test_gemm + test_contract 真卡实测）：**

| API（含别名面） | 验证结果 |
|---|---|
| `fp8_fp4_gemm_nt`（别名 `fp8_gemm_nt`） | 4 方向×2 dtype×3 shape×2 backend 语义/量化双轨全过（语义轨 torch_fp32 < 1e-6） |
| `fp8_fp4_gemm_nn`（别名 `fp8_gemm_nn`） | 同上 |
| `fp8_fp4_gemm_tn`（别名 `fp8_gemm_tn`） | 同上 |
| `fp8_fp4_gemm_tt`（别名 `fp8_gemm_tt`） | 同上 |
| `m_grouped_fp8_fp4_gemm_nt_contiguous`（别名 `m_grouped_fp8_gemm_nt_contiguous`） | contiguous 布局 + 零填充断言全过 |
| `m_grouped_fp8_fp4_gemm_nn_contiguous`（别名 `m_grouped_fp8_gemm_nn_contiguous`） | 全过 |
| `m_grouped_fp8_fp4_gemm_nt_masked`（别名 `m_grouped_fp8_gemm_nt_masked` / `fp8_m_grouped_gemm_nt_masked`） | masked 布局全过 |
| `bf16_gemm_nt` / `bf16_gemm_nn` / `bf16_gemm_tn` / `bf16_gemm_tt`（4 条） | < 1e-3（实测 2.3e-10 级）；`backend='deepjit'` 路由语义实证（扩展缺失显式报错/auto 回落） |
| `m_grouped_bf16_gemm_nt_contiguous` | 全过 |
| `m_grouped_bf16_gemm_nn_contiguous` | 全过 |
| `m_grouped_bf16_gemm_nt_masked`（别名 `bf16_m_grouped_gemm_nt_masked`） | 全过 |
| `einsum`（4 表达式） | diff=0 |
| `fp8_einsum`（4 表达式，BF16 输出） | diff=0 |
| `cublaslt_gemm_nt` / `cublaslt_gemm_nn` / `cublaslt_gemm_tn` / `cublaslt_gemm_tt`（4 条） | torch 后端执行、名称契约保留；BF16/量化双态分派正确 |

注：`bf16_gemm_*` 4 条与 deepjit 路由合并表述为 4 条支持入口（deepjit 为可选后端
路由语义，归入 #19 算子条目与 test_mars_platform 验证）。

**不支持（❌）：**

| API | 原因 |
|---|---|
| `fp4_gemm_nt` | 硬件门控：无 FP4 tensor core；main 线显式 `HardwareGapError`（v0.5.0 静默别名缺陷已修，KNOWN-ISSUES #1） |
| `m_grouped_fp4_gemm_nt_contiguous` | 同上 |
| `m_grouped_fp4_gemm_nt_masked` | 同上 |
| `k_grouped_fp4_gemm_nt_contiguous` | 有意裁剪：k-grouped（split-K wgrad）无消费方；显式报错 |
| `k_grouped_fp8_gemm_nt_contiguous` | 同上 |
| `k_grouped_fp8_gemm_tn_contiguous` | 同上 |
| `k_grouped_bf16_gemm_tn_contiguous` | 同上 |
| `cublaslt_nvfp4_gemm_nt` | 硬件门控：NVFP4 无硬件 |
| `batched_syrk` | 有意裁剪：本栈无消费方；显式报错 |
| `batched_symm` | 同上 |

## B. 注意力 / MQA 打分（10/13 支持）

**支持（✅，test_attention + test_contract 真卡实测）：**

| API（含别名面） | 验证结果 |
|---|---|
| `get_mqa_logits_metadata` | 调度 workspace 语义正确 |
| `fp8_fp4_mqa_logits`（别名 `fp8_mqa_logits`） | prefill 2 shape diff ≤ 9.7e-6 |
| `bf16_mqa_logits` | vs 模拟参考全过 |
| `int8_mqa_logits` | diff 9.5e-6 |
| `get_paged_mqa_logits_metadata`（含 `workers_per_sm` kwarg，sglang 契约） | 签名与语义契约复现 |
| `fp8_fp4_paged_mqa_logits`（别名 `fp8_paged_mqa_logits`） | bit-exact 0.00e+00 |
| `bf16_paged_mqa_logits` | 全过 |
| `int8_paged_mqa_logits`（1-D/2-D context 窗口约定，vllm q_limits 语义对齐） | bit-exact（两形态） |
| `get_paged_sparse_mqa_logits_metadata` + `int8_paged_sparse_mqa_logits`（2 条；schedule 格式为本移植定义） | 往返不变量 sparse == full-at-selected（BF16 容差内） |

**不支持（❌）：**

| API | 原因 |
|---|---|
| `get_sparse_mqa_logits_metadata` | 上游 SM100 contiguous sparse 形态，本栈无消费方；paged sparse（INT8）为支持替代 |
| `fp8_fp4_sparse_mqa_logits` | 硬件门控：FP4 无硬件 |
| `fp8_fp4_paged_sparse_mqa_logits` | 硬件门控：FP4 无硬件；INT8 paged sparse 为支持替代 |

## C. HyperConnection（1/2 支持）

| API | 状态 | 验证/原因 |
|---|---|---|
| `tf32_hc_prenorm_gemm` | ✅ | 2 dtype × 3 m × 2 (n,k) × split-K diff ≤ 1.6e-13（门控 1e-8 上游同门控）；TF32 开/关双环境稳健 |
| `mega_mhc` | ❌ | 有意裁剪：SM100 融合面超出范围；显式报错 |

## D. 运行时配置（18/18 支持）

`shutdown`、`set_num_sms`/`get_num_sms`、`set_tc_util`/`get_tc_util`、
`set_pdl`/`get_pdl`、`use_deterministic_algorithms`、`set_ignore_compile_dims`、
`set_block_size_multiple_of`、`set_compile_mode`/`get_compile_mode`、
`resolve_backend`、`get_mk_alignment_for_contiguous_layout`、
`get_m_alignment_for_contiguous_layout`、`get_k_alignment_for_contiguous_layout`、
`get_theoretical_mk_alignment_for_contiguous_layout`、
`set_mk_alignment_for_contiguous_layout` —— 全部 ✅（test_mars_platform +
test_utils：状态往返、对齐默认值 4、后端解析语义含显式不可用报错/auto 回落）。

## E. MegaMoE 家族（0/11 支持）

`get_symm_buffer_for_mega_moe`、`get_symm_buffer_for_mega_moe_inference`、
`transform_weights_for_mega_moe`、`fp8_fp4_mega_moe`、`bf16_mega_moe`、
`fp8_mega_moe`、`mega_moe_pre_dispatch`、`mega_moe_pre_dispatch_sm90`、
`get_block_m_for_mega_moe_inference`、`bf16_mega_gate`、
`MegaMoEInferenceSymmetricBuffer` —— 全部 ❌。
原因：上游 SM100 对称内存/barrier 重融合 kernel，超出移植范围；构造/调用显式
`NotImplementedError`（test_mars_platform 逐条实证）。

## F. Epilogue 模块（3/6 支持）

| API | 状态 | 验证/原因 |
|---|---|---|
| `epilogue.Identity` | ✅ | apply 恒等实证 |
| `epilogue.Alpha` | ✅ | apply 标量乘实证；GEMM epilogue bias/alpha/accumulate < 1e-4（test_gemm） |
| `epilogue.Epilogue`（基类） | ✅ | 类型契约保留 |
| `epilogue.FP8CastWithClamp` | ❌ | SM100-only FP8 输出对；构造显式报错 |
| `epilogue.BF16StochasticRounding` | ❌ | 随机舍入为本栈未定义语义（确定性要求）；显式报错 |
| `epilogue.FP8StochasticRounding` | ❌ | 同上 |

## G. Locality（5/5 支持）

`get_num_locality_domains`（=1）、`is_localization_available`（=False）、
`localize`（恒等）、`is_localized`（=False）、`destroy_localizer`（no-op）——
全部 ✅（单域诚实语义，test_mars_platform + test_utils 实证）。

## H. experimental（0/1 支持）

`experimental.*`（模块级）❌：实验 kernel 面超出移植范围；属性访问显式
`NotImplementedError`（test_mars_platform 实证）。

## I. 工具函数（20/20 支持，含 2 条转支持）

**支持（✅，test_utils 真卡实测往返门控）：**

- `deep_gemm.utils.math`（13）：`ceil_div`、`align`、`ceil_to_ue8m0`、
  `pack_ue8m0_to_int`、`unpack_ue8m0_from_int`、`per_token_cast_to_fp8`、
  `per_channel_cast_to_fp8`、`per_block_cast_to_fp8`、`per_custom_dims_cast_to_fp8`、
  `per_token_cast_to_fp4`、`transpose_packed_fp4`、`cast_back_from_fp4`、
  `cast_back_from_fp8`——FP4 原语为纯软件实现（硬件 FP4 缺口仅影响 GEMM 执行面）。
- `deep_gemm.utils.layout`（5）：`get_tma_aligned_size`、
  `get_mn_major_tma_aligned_tensor`、`get_mn_major_tma_aligned_packed_ue8m0_tensor`、
  `get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor`、
  `transform_sf_into_required_layout`——no-TMA 恒等语义（本平台 TMA 对齐关）。

**转支持（⬆️，2026-12-24 复测通过）：**

- `deep_gemm.utils.dist.init_dist` / `uneven_all_gather`（2 条）：纯
  torch.distributed 直通（backend='nccl' → 平台 HCCL 映射），无平台专有逻辑。
  初判（2026-12-24 功能测试闭环窗口）因 GPU1 外部负载致单 rank 探针
  `htkwCreateQueueBlock` 超时而未能验证；**卡空闲窗口复测通过**：
  单 rank 退化场景 `DIST-PROBE-OK`（world=1，`uneven_all_gather` 输出与
  输入逐位一致）。多 rank 场景属框架集成范畴（HCCL 集合通信，sglang/vllm
  包装层消费）。登记：`../docs/PORT-HISTORY.md` 转支持记录表、
  `../docs/KNOWN-ISSUES.md` #2（已解决）。

## J. testing 助手（1/1 支持）

`deep_gemm.testing`（`calc_diff` / `assert_check` / bench 助手）✅：全部套件的
对拍判据执行路径，随 6 套件实跑实证。

## 交叉引用

- 算子级清单：`ops-coverage.md`
- 逐项明细与用法：`../docs/README.md` 索引
- 已知问题：`../docs/KNOWN-ISSUES.md`
- 版本移植记录：`../docs/PORT-HISTORY.md`
