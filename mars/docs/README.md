# mars/docs 文档索引 —— deep-gemm-mars

| 文档 | 内容 |
|---|---|
| [PORT-HISTORY.md](PORT-HISTORY.md) | 版本移植记录（表格化：日期/基线/SDK/适配改动/性能/验证/分支）+ 分支等价性比对 + 转支持记录 + 反哺去向 |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | 已知问题与规避（现象→根因→规避→影响版本→状态），含 FP4 静默别名（已修）、dist 探针待复测、平台栈行为 4 条 |
| [PORT-DIFF.md](PORT-DIFF.md) | 相对上游差异清单（结构差异/保留组件/构建差异/裁剪面/平台守护） |
| [UPSTREAM-TRACK.md](UPSTREAM-TRACK.md) | 上游同步追踪 + 版本线考证结论（0.5.0 = 厂商自有线）+ 移植基线（2.6.x–2.9.x 功能代际） |

## 逐项支持/不支持清单（四态）

- 算子级：[`../reports/ops-coverage.md`](../reports/ops-coverage.md)（21/32 = 65.6%）
- 函数 API 级：[`../reports/api-coverage.md`](../reports/api-coverage.md)（76/105 = 72.4% + 2 初判待复测）

## 测试脚本用法

- 一键运行：`bash mars/tests/run_all.sh [--bench] [--gpu N] [--python PATH]`
  （HPCC_PATH 自动 export + flock GPU 排队 + 日志落盘 `mars/tests/logs/<时间戳>/`）
- 单套件：`python mars/tests/test_gemm.py`（五个数值/契约套件）+
  `python mars/tests/test_mars_platform.py`（平台调度/门控诚实性，本仓新增）
- 条件：Mars GPU 可见 + Mars HTHPCC torch + `deep_gemm` 可导入（隔离 venv
  PYTHONPATH 口径见 [`../QUICK_START.md`](../QUICK_START.md)）
- 判读：每套件尾行 `ALL PASS`；门控面断言「显式报错类型 + 原因文案」；
  数值轨门控见各套件头部注释（语义轨/量化轨双轨）
