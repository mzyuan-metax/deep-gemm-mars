# 算子覆盖率清单（ops-coverage）—— deep-gemm-mars

> 四态口径（2026-12-24 规范 v2）：支持 ✅（真卡实测通过）/ 不支持 ❌（已确认缺口，
> 原因具体）/ 初判不支持 ⏳（待深挖，不计入分母）/ 转支持 ⬆️（原初判不支持经适配转支持）。
> **覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）**。
>
> 计数口径：按**算子能力条目**计（同一 kernel 的多方向/多 dtype 变体计一条，
> 逐方向实测结果在验证方式中说明）；别名入口（如 `fp8_gemm_nt` = `fp8_fp4_gemm_nt`）
> 不重复计。函数级 API 清单见 `api-coverage.md`。
>
> 验证环境：Mars GPU（GPU1，flock 排队）、torch 2.13.1+torch2.13.1-hpcc3.10.2.6、
> 隔离 venv `venv-deepgemm`（wheel `deep_gemm-0.5.1+deepgemm0.5.1.hpcc3.10.2.6-py3-none-any.whl`）。
> 复现入口：`bash mars/tests/run_all.sh --gpu 1`（2026-12-24 实跑 6/6 套件 ALL PASS）。
>
> **FP8 硬件门控口径（与 transformer-engine 批互证）**：当前代 Mars GPU 无 FP8
> tensor core（htcore1600 世代能力），且离线构建工具链无法翻译 FP8 tensor-core
> PTX——与 TE 批「FP8 家族显式门控不可用」不同，本包的 FP8 **API 面可用**：
> 经精确反量化（E4M3/E5M2 ⊂ FP32/BF16 无损）+ BF16/FP32 matmul + FP32 累加执行，
> 数值语义与上游 FP8 kernel 对齐（block scale 语义一致）。即：**FP8 功能支持、
> FP8 硬件加速不支持**——后者作为硬件缺口在下表如实登记（#22/#23），不与
> 「FP8 GEMM 算子支持」混同。

## 总结

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 21 | — |
| 不支持 ❌ | 11 | — |
| 初判不支持 ⏳ | 0 | — |
| 转支持 ⬆️ | 0 | — |
| **覆盖率** | **21/32 = 65.6%** | （支持+转支持）/（支持+转支持+不支持） |

## 支持清单（✅，真卡实测）

对拍参考轨说明：语义轨 = 反量化 FP32 参考（上游 FP8 kernel 所计算的量）；
量化轨 = 原始 BF16 操作数 FP32 matmul（上游对齐门控）。oracle 轨 = 厂商栈集成
代码契约语义（厂商 wheel 不可得，三查记录见 AGENTS.md §2）。

| # | 算子 | 验证方式与结果（2026-12-24 真卡） |
|---|---|---|
| 1 | FP8 GEMM（`fp8_gemm_nt/nn/tn/tt`，E4M3/E5M2 × 1×128/128×128 recipe） | test_gemm：4 方向 × 2 dtype × 3 shape × 2 backend 全过——语义轨 `torch_fp32` < 1e-6、`torch_bf16` < 3e-2；量化轨 < 1e-2（最小 shape 4.6e-3）；执行=精确反量化软件路径（硬件 FP8 缺口见 #22） |
| 2 | BF16 GEMM（`bf16_gemm_nt/nn/tn/tt`，原生 tensor core） | test_gemm：4 向 < 1e-3（实测 2.3e-10 级）；性能见 PERF.md（8192³ 213.2 TFLOPS） |
| 3 | FP8 m-grouped contiguous GEMM | test_gemm：contiguous 布局（含 `ensure_zero_padding` 零填充断言）全过 |
| 4 | FP8 m-grouped masked GEMM（含 `fp8_m_grouped_gemm_nt_masked` 别名） | test_gemm：masked 布局全过 |
| 5 | BF16 m-grouped contiguous GEMM | test_gemm：全过 |
| 6 | BF16 m-grouped masked GEMM（含 `bf16_m_grouped_gemm_nt_masked` 别名） | test_gemm：全过 |
| 7 | einsum（4 硬编码表达式 `bmk,bnk->mn` / `bhr,hdr->bhd` / `bhd,hdr->bhr` / `bhd,bhr->hdr`） | test_gemm：diff=0（FP32 求值，严格严于上游 BF16 tensor core） |
| 8 | fp8_einsum（同表达式集，FP8 操作数） | test_gemm：diff=0；FP8 输出对形态门控（#30） |
| 9 | cuBLASLt 命名 GEMM（`cublaslt_gemm_nt/nn/tn/tt`，torch 后端执行、名称契约保留） | test_contract + test_gemm 路径覆盖；BF16/量化双态分派正确 |
| 10 | FP8 prefill MQA logits（`fp8_mqa_logits`，lightning indexer 打分，weighted-ReLU 语义） | test_attention：2 shape diff ≤ 9.7e-6（vs 上游移植参考实现）；bench 1.559 ms（seq=512/kv=4096/h=32/d=64） |
| 11 | BF16 prefill MQA logits（`bf16_mqa_logits`） | test_attention：vs 同一模拟参考全过 |
| 12 | INT8 prefill MQA logits（`int8_mqa_logits`，q scale 折入 weights） | test_attention：diff 9.5e-6 |
| 13 | FP8 paged MQA logits（`fp8_paged_mqa_logits`，fused page cache） | test_attention：bit-exact 0.00e+00 |
| 14 | BF16 paged MQA logits（`bf16_paged_mqa_logits`） | test_attention：全过 |
| 15 | INT8 paged MQA logits（`int8_paged_mqa_logits`，1-D/2-D context 窗口约定） | test_attention：bit-exact（两形态） |
| 16 | INT8 paged sparse MQA logits（`int8_paged_sparse_mqa_logits` + `get_paged_sparse_mqa_logits_metadata`，schedule 格式为本移植定义） | test_attention：往返不变量（sparse == full-at-selected，BF16 容差内）；无厂商 oracle 逐位核对（格式内部约定，AGENTS.md §8.6） |
| 17 | Triton 启动签名 shim（`deep_gemm.kernels.mqa.int8.triton_paged.int8_paged_mqa_logits_kernel`，vllm-mars 调用形态） | test_attention/test_contract：shim == 包入口 bit-exact；grid/位置参数/constexpr kwargs（含 `pipeline='cpasync'`/`scenario='storeCoalesce'`）全兼容；torch 执行（#注：无真实 Triton kernel 编译，功能等价、性能非 kernel 级） |
| 18 | `tf32_hc_prenorm_gemm`（误差补偿 TF32 prenorm，split-K 形态） | test_hyperconnection：2 dtype × 3 m × 2 (n,k) × split-K diff ≤ 1.6e-13（门控 1e-8，上游同门控）；TF32 开/关双环境 1.3e-13 |
| 19 | BF16 GEMM DeepJIT 后端路由（`backend='deepjit'` → deep_jit HPCC 扩展） | 路由语义真卡实证：扩展缺失时显式请求报 RuntimeError、auto/形状不符自动回落 torch_bf16（test_mars_platform）；kernel 执行路径在 deepjit-mars 仓实证（4096³ 115.2 TFLOPS，见其 docs/BENCHMARK.md）——本机扩展未安装，运行时回落 torch_bf16 |
| 20 | 量化原语（per-token/per-channel/per-block/per-custom-dims FP8 + FP4 E2M1 软件量化 + UE8M0 取整/打包/解包 + cast-back 反量化） | test_utils：往返门控全过（per-token/per-block/per-channel < 1e-2；FP4 < 5e-2）；FP4 原语为纯软件（硬件 FP4 缺口仅影响 GEMM 执行面 #22） |
| 21 | scale 布局变换（`transform_sf_into_required_layout` + TMA 对齐助手 `get_mn_major_tma_aligned_*`，no-TMA 恒等语义） | test_utils：布局恒等全过（本平台 TMA 对齐关，与厂商集成一致） |

## 不支持清单（❌，原因具体）

| # | 算子/面 | 不支持原因 |
|---|---|---|
| 22 | FP8 硬件 tensor core 加速路径 | **硬件门控**：当前代 Mars GPU 无 FP8 tensor core（htcore1600 世代能力）+ 离线构建工具链无 PTX 指令级翻译（mma.sync e4m3/e5m2 全拒）。FP8 API 面经软件路径执行（#1），硬件加速需下一代硬件 + 工具链支持 |
| 23 | FP4（E2M1）/ NVFP4 GEMM（`fp4_gemm_nt`、`m_grouped_fp4_gemm_nt_contiguous/masked`、`cublaslt_nvfp4_gemm_nt`） | **硬件门控**：无 FP4 tensor core 硬件。main 线入口显式 `HardwareGapError`（v0.5.0 线为静默别名、数值错误——max-rel 683.8 实证，见 KNOWN-ISSUES #1，main 已修复为诚实门控） |
| 24 | k-grouped（split-K wgrad）GEMM（`k_grouped_*` 4 入口） | **有意裁剪**：本栈框架集成无消费方；保留为显式报错而非静默 no-op |
| 25 | batched_syrk / batched_symm | **有意裁剪**：上游 SM90/SM100 融合面，本栈无消费方；显式报错 |
| 26 | grouped GEMM PSUM 操作数布局（`use_psum_layout=True`） | **编译器/内核缺口**：packed-prefix-sum 为 CUDA-kernel 特定优化；标准 `masked_m`/`grouped_layout` 布局全支持（#3–#6） |
| 27 | MegaMoE 融合算子家族（10 入口 + `MegaMoEInferenceSymmetricBuffer`） | **上游未实现于本栈**：SM100 对称内存/barrier 重融合 kernel，超出移植范围；显式报错 |
| 28 | mega_mhc（hyperconnection 融合 kernel） | **有意裁剪**：SM100 融合面超出范围；`tf32_hc_prenorm_gemm`（#18）为 HC 面支持形态 |
| 29 | contiguous sparse MQA（`get_sparse_mqa_logits_metadata` / `fp8_fp4_sparse_mqa_logits`） | **上游 SM100 形态 + 无消费方**：paged sparse 形态（#16 INT8）为支持替代 |
| 30 | einsum FP8 输出对（`(d, sfd)` tuple 输出） | **上游 SM100-only**：本栈不支持量化输出 einsum；传普通 BF16/FP32 输出 |
| 31 | 随机舍入 epilogue（`BF16StochasticRounding` / `FP8StochasticRounding`）+ FP8 输出 cast epilogue（`FP8CastWithClamp`） | **门控**：随机舍入为本栈未定义语义（确定性要求）；FP8 输出对为 SM100-only。确定性 epilogue（Identity/Alpha）支持 |
| 32 | UE8M0 scale **kernel 执行格式** | **栈约定**：厂商集成在 Mars 上一律 FLOAT32 scale（"mars does not support E8M0 for now"）；UE8M0 仅作为 packed 输入编码接受（透明解包），不作 kernel 执行模式 |

## 初判不支持（⏳，待深挖）

本轮无。`init_dist` / `uneven_all_gather`（分布式工具，纯 torch.distributed 直通）
初判窗口曾受 GPU1 外部负载阻碍（`htkwCreateQueueBlock` 超时），**2026-12-24 卡空闲
窗口复测通过**（单 rank 退化场景逐位一致）→ 已按转支持机制移入函数 API 支持清单
（见 `api-coverage.md` I 节与 `docs/PORT-HISTORY.md` 转支持记录）。

## 转支持记录（⬆️）

本轮无（v0.5.0 → main 的 FP4 入口修复为「文档-实现一致性修复」而非转支持：
FP4 硬件缺口本身未变，变化的是静默错误 → 诚实门控，见 PORT-HISTORY）。
