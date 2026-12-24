# 已知问题与规避（KNOWN-ISSUES）—— deep-gemm-mars

> 集中记录「现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态」。
> 与"不支持项"（能力缺口，见 `../reports/`）分开。

## #1 FP4 入口静默别名（v0.5.0 线）→ main 已修复为诚实门控

- **现象**：v0.5.0 线 `fp4_gemm_nt` / `m_grouped_fp4_gemm_nt_contiguous` /
  `m_grouped_fp4_gemm_nt_masked` 为 FP8 实现的静默别名；传入 packed FP4 操作数
  （int8 payload）时**不报错**，把 FP4 字节流按 FP8 数值解释——输出有限但数值
  完全错误（2026-12-24 真卡探针：max-rel vs BF16 参考 = **683.8**）。
- **根因**：上游 `fp8_fp4_gemm_*` 为 FP8×FP4 混合入口；移植时以操作数类型分派
  合并为单一实现，FP4-only 入口名未做入口级检测（`check_not_fp4` 对 plain int8
  放行——INT8 本身硬件支持，无法从 payload dtype 区分 FP4）。
- **规避/修复**：main 线将三个 FP4-only 入口改为显式 `HardwareGapError`
  （与 AGENTS.md/README 文档契约一致）；需要 FP4 语义的调用方应使用
  `cast_back_from_fp4`（软件反量化）+ BF16 GEMM 组合。
- **影响版本**：v0.5.0（含 tag/Release）；main/v0.5.1 已修复。
- **是否上游缺陷**：否（上游 FP4 面依赖 SM100+ 硬件与专属 kernel；本移植的
  合并实现遗漏了入口级门控）。
- **状态**：**已解决（main，fix 提交）**；v0.5.0 线保持发布原样（不回填——
  已发布 tag 的重写式修复需单独决策）。

## #2 `init_dist` / `uneven_all_gather` 单 rank 探针受阻 → 复测通过（已解决/转支持）

- **现象**：单 rank 退化探针（world_size=1）在功能测试闭环窗口触发
  `htkwCreateQueueBlock ioctl ... timeout` 重试循环——GPU1 当时被外部负载
  （vllm 服务进程）占用，队列创建挂起（工作区纪律：不抢卡）。
- **根因**：外部 GPU 负载（非本包缺陷）；`init_dist` 为纯 torch.distributed
  直通（backend='nccl' → 平台 HCCL 映射），无平台专有逻辑。
- **规避/解决**：延迟探针（等卡空闲自动执行）首次运行仍撞负载切换窗口超时；
  **2026-12-24 卡空闲窗口复测通过**：`DIST-PROBE-OK`（world=1，
  `uneven_all_gather` 输出与输入逐位一致，进程组正常建立/销毁）。
  多 rank 场景属框架集成范畴（sglang/vllm 包装层消费）。
- **影响版本**：无（验证缺口，非功能缺口）。
- **是否上游缺陷**：否。
- **状态**：**已解决（转支持 ⬆️）**——按 §5A 机制移入 api-coverage 支持清单
  （PORT-HISTORY 转支持记录表登记）。

## #3 mars torch `.view(torch.float32)` 保留 size-1 尾维（平台栈行为）

- **现象**：`(N, M, 4) int8 → .view(torch.float32)` 得 `(N, M, 1)` 而非
  `(N, M)`——后续 `[:, None]` 广播产生 3 维张量（einsum 维度报错）。
- **根因**：平台 torch 的 dtype-view 尺寸推断与标准 torch 不同。
- **规避**：dtype view 后显式 `.reshape(N, M)`；本仓 split 路径统一
  `contiguous().reshape()`。
- **影响版本**：全版本（平台栈级行为）。
- **是否上游缺陷**：否（上游不跑在本栈）。
- **状态**：**已规避**（仓内统一口径）。

## #4 mars torch `.view` 对非连续切片宽容（平台栈行为）

- **现象**：非连续切片的 `.view` 未报错（标准 torch 会 raise）——行为不可依赖。
- **规避**：一律 `contiguous().reshape()`。
- **影响版本**：全版本（平台栈级）。
- **是否上游缺陷**：否。
- **状态**：**已规避**。

## #5 fp32 matmul 跨调用非确定性（~1e-7 相对级，平台栈已知行为）

- **现象**：bf16 输出舍入在舍入边界翻转个别 ULP → epilogue 类断言若取
  1e-6 级门控可能偶发失败。
- **规避**：epilogue 类断言门控取 1e-4；语义轨 GEMM 门控 1e-6 仍稳过
  （对拍参考与 kernel 同调用形态）。
- **影响版本**：全版本。
- **是否上游缺陷**：否（栈已知行为）。
- **状态**：**已规避**（门控口径固化在测试中）。

## #6 厂商 deep_gemm 参考 wheel 不可得（oracle 轨限制）

- **现象**：无厂商二进制 oracle 可对拍。
- **根因**：三查记录（全盘检索/运行时镜像探测/公开渠道）均无（AGENTS.md §2）。
- **规避**：oracle 轨 = 厂商栈集成代码契约语义参考（test_contract 逐调用形态
  复现，88 API 名）+ 上游移植参考实现（注意力对拍）+ FP32 反量化参考
  （GEMM 语义轨）。
- **影响版本**：全版本。
- **是否上游缺陷**：不适用（取证限制）。
- **状态**：**已定界**（如实记录，非缺口）。

## #7 sparse schedule 格式为本移植定义（无厂商逐位核对）

- **现象**：`get_paged_sparse_mqa_logits_metadata` + `int8_paged_sparse_mqa_logits`
  的 schedule 格式为内部约定，经 sparse==full-at-selected 往返不变量验证，但无
  厂商 oracle 逐位核对。
- **规避**：消费者透传 opaque schedule（生产/消费同版本配套）；跨版本升级需
  同版本配套。
- **影响版本**：全版本。
- **是否上游缺陷**：否（上游 contiguous sparse 形态在本栈门控，paged sparse
  为替代形态）。
- **状态**：**已定界**（AGENTS.md §8.6）。
