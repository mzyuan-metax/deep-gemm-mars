# 上游同步追踪（UPSTREAM-TRACK）—— deep-gemm-mars

> 记录官方上游 main / tag 的新版本追踪：日期 | 上游 commit/tag | 本次同步/取舍 |
> 对拍结论 | 对应分支。服务 main 跟官方 main 的长期迭代与版本分支的 tag 移植决策。

## 版本线考证结论（重要前提）

**0.5.0 = 厂商参考包的自有版本线**：上游仓库（deepseek-ai/DeepGEMM）历史中
**不存在 0.5.0**——上游谱系 1.0.0 → 2.x（经 `git log -S"0.5.0"` 全史核实）。
移植版本线以厂商参照包为准，**不可想当然按上游 tag 对齐**。本仓 tag/分支
`v0.5.0`/`v0.5.1` 承载厂商版本线；与上游 tag 无对应关系。

## 移植基线（功能代际）

| 日期 | 上游基线 | 说明 | 对应分支 |
|---|---|---|---|
| 2026-12（v0.5.0 发布） | 上游功能代际 **2.6.x–2.9.x API 面**（非 tag 对齐） | `fp8_gemm_nt` recipe 接口、`fp8_m_grouped_gemm_nt_masked` 别名、mqa logits 家族、`tf32_hc_prenorm_gemm`、`transform_sf_into_required_layout`、mega_moe 家族名称 + 厂商扩展面（backend 调度 kwarg、`workers_per_sm`、INT8/BF16 mqa logits 变体、INT8 paged sparse schedule） | `v0.5.0` |
| 2026-12-24 | 同上（DeepJIT 后端集成） | `backend='deepjit'` 路由（deepjit-mars 扩展可选） | `v0.5.1` |

## 追踪记录

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-24 | （本会话）上游无新版本触发 | 无同步动作；功能测试闭环 + FP4 门控修复 + mars/ 目录规范扩展 | main 6/6 + v0.5.0 5/5 真卡 ALL PASS | `main` |

## 后续追踪约定

- 上游发布新 tag（2.x 线）时：评估 API 面增量（本移植契约面 = 2.6.x–2.9.x
  代际），新增面按四态清单登记；**不自动移植 tag 分支**（需用户指明目标）；
- 上游 main 结构性变化（如 API 重命名/新增消费面）：记录取舍并更新
  `../reports/api-coverage.md`；
- 厂商参照包更新（如出现新参考 wheel）：更新 oracle 轨（当前厂商 wheel 不可得，
  KNOWN-ISSUES #6）。
