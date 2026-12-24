# QUICK_START —— deep-gemm-mars（Mars HTHPCC）

> 详细编译/验证/运行步骤。根目录 README 对应三节只留可复制代码块；本文件
> 含完整命令、环境参数、注意事项与排错。

## 0. 前置条件

- Mars GPU（`ht-smi` 查空闲；共享机按卡排队，勿抢卡——队列创建可能无限挂起）；
- Mars HTHPCC 版 PyTorch（实测 2.13.1+torch2.13.1-hpcc3.10.2.6）；
- Python ≥ 3.10（实测 3.12.11）；
- **HPCC_PATH 先于 `import torch`**：平台 torch 在 import 时依据
  `HPCC_PATH` 环境变量判定设备后端（`USE_HPCC = bool(os.getenv("HPCC_PATH"))`）——
  测试脚本头部 `os.environ.setdefault("HPCC_PATH", "/opt/hpcc")` 必须在 import torch 之前。

## 1. 编译（纯 Python，无 GPU 工具链依赖）

```bash
# 构建 wheel（任意含 setuptools 的 py3.10+ 环境；不向环境安装任何东西）
python setup.py bdist_wheel
# 产物：dist/deep_gemm-<ver>+deepgemm<ver>.hpcc<SDK>-py3-none-any.whl

# SDK 版本覆盖（只影响 wheel 本地版本段）
DG_HPCC_SDK_VERSION=<ver> python setup.py bdist_wheel
```

## 2. 安装（隔离 venv 口径，不动共享环境）

```bash
python -m venv ~/venv-deepgemm
~/venv-deepgemm/bin/pip install --no-index --no-deps dist/deep_gemm-*.whl

# 回读核验
~/venv-deepgemm/bin/pip show deep_gemm
```

运行形态二选一：

```bash
# A) 平台 torch 环境 + PYTHONPATH 暴露隔离 venv 的包（真机实测口径）
PYTHONPATH=~/venv-deepgemm/lib/python3.12/site-packages \
  <平台torch环境>/bin/python -c "import deep_gemm, torch; print(deep_gemm.__version__, torch.__version__)"

# B) 含 torch 的环境直接安装 wheel（pip install <wheel路径>）后直接 import
```

可选后端（未安装时 auto 回落 torch_bf16，显式请求报错）：

- `hctlassEx`：厂商 INT 量化 GEMM 原生包（可导入时承担 INT8 原生调度；FP8 面回落 BF16）；
- `deep_jit`（deepjit-mars 扩展）：`backend='deepjit'` 把 BF16 GEMM 路由到
  JIT 编译 kernel（M/N 128 倍数、K 32 倍数、连续 2-D CUDA、无 epilogue 时可达；
  扩展缺失时显式请求报 RuntimeError、auto/形状不符自动回落）。

## 3. 验证（一键）

```bash
# 一键运行全部套件（HPCC_PATH 自动 export + flock GPU 排队 + 日志落盘）
bash mars/tests/run_all.sh --gpu 1

# 含性能观测基准
bash mars/tests/run_all.sh --gpu 1 --bench

# 指定解释器（平台 torch 环境）
DG_TEST_PYTHON=/path/to/platform/python bash mars/tests/run_all.sh --gpu 1
```

单套件运行（需自行保证 HPCC_PATH/CUDA_VISIBLE_DEVICES/PYTHONPATH）：

```bash
python mars/tests/test_gemm.py              # FP8/BF16 GEMM 双轨对拍 + 门控面
python mars/tests/test_attention.py         # MQA logits 家族（FP8/BF16/INT8 × prefill/paged/sparse）
python mars/tests/test_utils.py             # 量化原语/布局/运行时配置/locality
python mars/tests/test_hyperconnection.py   # tf32_hc_prenorm_gemm（TF32 开/关双环境）
python mars/tests/test_contract.py          # 厂商集成调用形态复现 + 88 API 名存在性
python mars/tests/test_mars_platform.py     # 后端调度/门控诚实性/FP8 软件执行探针
```

判读：每套件尾行 `ALL PASS`；日志在 `mars/tests/logs/<时间戳>/`。
数值门控口径（语义轨/量化轨）见各套件头部注释与 `AGENTS.md` §7。

## 4. 运行（最小 demo）

```python
# 前提：HPCC_PATH 已 export、GPU 可见
import torch
import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8, per_block_cast_to_fp8

a = torch.randn((4096, 7168), device='cuda', dtype=torch.bfloat16)
b = torch.randn((7168, 7168), device='cuda', dtype=torch.bfloat16)
a_q, a_sf = per_token_cast_to_fp8(a, use_ue8m0=False)          # 1x128 配方
b_q, b_sf = per_block_cast_to_fp8(b, use_ue8m0=False)          # 128x128 配方
d = torch.empty((4096, 7168), device='cuda', dtype=torch.bfloat16)
deep_gemm.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), d,
                      recipe=(1, 128, 128), backend='torch_bf16')
```

FP8 说明：当前代 Mars GPU 无 FP8 tensor core——FP8 面经精确反量化 + BF16/FP32
matmul 执行（数值语义与上游 FP8 kernel 对齐）；`backend='torch_fp32'` 为高精度
语义轨。BF16/INT8/TF32 面为原生 tensor core 路径。

## 5. 排错

| 症状 | 处置 |
|---|---|
| `htkwCreateQueueBlock ioctl ... timeout` 重试循环 | 目标卡被外部负载占用——**排队等待**（轮询 `ht-smi` Process 段），勿抢卡 |
| `import torch` 后设备后端判定失败 | HPCC_PATH 未在 import torch 前 export（见 §0） |
| `Backend 'deepjit' ... not installed` | 显式请求了未安装扩展——预期行为；用 auto/None 回落或安装 deepjit-mars 扩展 |
| einsum 维度报错（3 维张量） | 平台 torch dtype-view 保留 size-1 尾维——`contiguous().reshape()`（AGENTS.md §6.1） |
| epilogue 断言偶发 1 ULP 级失败 | fp32 matmul 跨调用非确定（~1e-7）——epilogue 门控 1e-4 口径（AGENTS.md §6.3） |
