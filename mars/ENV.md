# ENV —— 离线真机环境快照（deep-gemm-mars）

> 真机环境事实记录（无 IP/凭据/SSH 信息——运维口径只留本地技能）。
> 与 AGENTS.md 的分工：本文件记环境事实，AGENTS.md 记约束/踩坑/过程。

## 硬件

| 项 | 值 |
|---|---|
| GPU | Mars GPU ×2（ht-smi 报告口径） |
| 显存 | 64 GB/卡（65536 MiB） |
| SM 数 | 104（`multi_processor_count` 实测） |
| 测试卡口径 | GPU1（`CUDA_VISIBLE_DEVICES=1`，flock `/home/test/.gpu-test.lock` 排队；GPU0 常有外部服务负载，勿动） |

## 软件栈

| 项 | 版本 |
|---|---|
| HTHPCC SDK | 3.10.2.6（ht-smi 报告：HPCC Version 3.10.2.6；Kernel Mode Driver 3.100.2） |
| PyTorch（平台栈） | 2.13.1+torch2.13.1-hpcc3.10.2.6（`/home/test/fa-venv`，Python 3.12.11） |
| deep_gemm（本仓 wheel） | 0.5.1+deepgemm0.5.1.hpcc3.10.2.6（隔离 venv `/home/test/venv-deepgemm`，py3-none-any） |
| hctlassEx | 未安装（auto 调度回落 torch_bf16；显式请求报 RuntimeError——预期行为） |
| deep_jit（deepjit-mars 扩展） | 未安装（`backend='deepjit'` 显式请求报 RuntimeError；auto 不选中） |

## 运行环境口径

```bash
export HPCC_PATH=/opt/hpcc          # 必须先于 import torch（平台 torch import 期判定）
export CUDA_VISIBLE_DEVICES=1       # 空闲卡（ht-smi 查占用；flock 排队）
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
# 测试解释器 = 平台 torch 环境；deep_gemm 经 PYTHONPATH 暴露隔离 venv：
export PYTHONPATH=/home/test/venv-deepgemm/lib/python3.12/site-packages
```

## 依赖安装来源

- 纯 Python wheel，无 wheelhouse 依赖（运行依赖 = 平台栈 torch，不声明进
  install_requires 之外的额外包）；
- 安装一律 `pip install --no-index --no-deps <wheel路径>`（离线口径）；
- 依赖文件单一事实源：`mars/requirements.txt`；安装脚本：`mars/scripts/install_deps.sh`
  （离线感知）。

## 工作目录口径（真机）

| 目录 | 用途 |
|---|---|
| `/home/test/venv-deepgemm` | 隔离 venv（deep_gemm wheel 安装 + pip 回读） |
| `/home/test/fa-venv` | 平台 torch 环境（测试解释器来源） |
| `/home/test/dgemm-func-test/{main,v050}` | 功能测试分支树（git archive/tar 同步） |
| `/home/test/dgemm-func-test/main/dist` | wheel 构建产物 |
| `/tmp/dgemm-*.log` | 测试/bench 运行日志（会话级，不入库） |
