# mars/ 目录说明 —— deep-gemm-mars

本目录存放 deep-gemm-mars 移植项目的**全部新增文件**（上游源码原始结构不动，
见根目录 `AGENTS.md` §3）。

## 子目录与文件职责

| 路径 | 职责 |
|---|---|
| `README.md`（本文件） | 目录总说明 |
| `QUICK_START.md` | 详细编译/验证/运行步骤（根目录 README 三节只留代码块） |
| `ENV.md` | 离线真机环境快照（SDK/驱动/toolchain/venv/环境变量口径；无 IP/凭据） |
| `PERF.md` | 性能基准与优化台账（对照口径 + 真实绝对值，不强制基线） |
| `PROMPT.md` | 完整提示词（根目录 README「提示词」节入口；结构化文档，不命名"技能"） |
| `README.orig.md` | 上游 README 备份（禁串核验锚点） |
| `requirements.txt` | 运行依赖单一事实源（精确版本） |
| `docs/` | 项目文档：PORT-HISTORY / KNOWN-ISSUES / PORT-DIFF / UPSTREAM-TRACK + 索引（见 `docs/README.md`） |
| `reports/` | 测试覆盖率总结清单（四态：ops-coverage / api-coverage） |
| `ops/` | 算子测试脚本与报告入口（算子库项目类型专属目录；明细指向 tests/ 与 reports/） |
| `tests/` | 功能测试代码（六个套件 + `run_all.sh` 一键入口；日志落盘 `tests/logs/`，不入库） |
| `benchmarks/` | 性能基准脚本与原始结果数据（`results-*.json`） |
| `scripts/` | `install_deps.sh`（离线感知依赖安装） |

## 与根目录 README / AGENTS.md 的分工

- **根目录 README.md**：仓库主入口（十节规范）——重要内容与入口命令；
  编译/验证/运行三节只留可复制代码块。
- **AGENTS.md**：约束、条件、过程描述的标准载体——构建细节、踩坑、验证状态
  （真卡数据）、已知限制、mars 版本标识（仓内唯一载体）。
- **本目录**：可复现测试代码、覆盖率清单、逐项文档、环境/性能快照。

## 维护技能（本地，不随仓推送）

- `mars-hpcc-github`——目录结构/README/测试报告/发布规范（总规范）
- `mars-hpcc-offline-build`——离线真机编译验证方法论
- `mars-hpcc-deep-gemm`——项目专属约定（版本线考据/契约蓝图/取证记录）
- `mars-hpcc-audit`——推送前红线审计门禁
