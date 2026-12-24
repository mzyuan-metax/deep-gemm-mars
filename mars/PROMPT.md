# PROMPT —— deep-gemm-mars 完整提示词

> 根目录 README「提示词」节的完整版（结构化文档，不命名"技能"）。
> 用途：让 agent/工程师按统一口径完成本仓的构建、验证、运行与迭代。

## 环境与门禁

1. 真机（air-gapped Mars GPU 机器）执行一切编译/运行/测试；本地只做编辑/git/文档。
2. `HPCC_PATH` 必须先于 `import torch`（平台 torch import 期判定设备后端）。
3. GPU 纪律：`ht-smi` 查空闲 → 空闲卡 + `flock` 排队 → 测毕复核释放；
   外部负载在卡上时**排队等待，勿抢卡**（队列创建可能无限挂起）；禁 `pkill -f`。
4. 长任务 nohup+detached+轮询（防 ssh 长连接中断）；ssh 命令短小。
5. torch 原生算子 oracle 对拍注意 TF32 伪差（~1e-3 级）——关 `allow_tf32`
   或按 dtype 容差区分参考侧伪差与实现缺陷，必要时 fp64 取证。

## 构建与安装

```bash
python setup.py bdist_wheel                    # 纯 Python，无 GPU 工具链依赖
python -m venv ~/venv-deepgemm
~/venv-deepgemm/bin/pip install --no-index --no-deps dist/deep_gemm-*.whl
~/venv-deepgemm/bin/pip show deep_gemm         # 回读核验
```

## 功能验证（一键）

```bash
bash mars/tests/run_all.sh --gpu 1             # 六套件 + flock + 日志落盘
bash mars/tests/run_all.sh --gpu 1 --bench     # 含性能观测
```

判据口径：
- 语义轨 = 反量化 FP32 参考（`torch_fp32` < 1e-6、`torch_bf16` < 3e-2）；
- 量化轨 = 原始 BF16 操作数 FP32 matmul（< 1e-2，E4M3 block 量化噪声底）；
- 注意力 = 上游移植参考实现对拍（prefill < 1e-5、paged bit-exact）；
- 门控面 = 显式报错类型 + 原因文案（禁静默）；
- epilogue 类断言门控 1e-4（fp32 matmul 跨调用非确定 ~1e-7 口径）。

## 运行约束（调用方须知）

- FP8 = 精确反量化软件执行（无 FP8 tensor core 硬件）；FP4/NVFP4 显式
  HardwareGapError；UE8M0 仅 FLOAT32 scale（packed 输入透明解包）；
- MegaMoE/MegaGate/mega_mhc/k-grouped/PSUM/contiguous sparse/FP8 输出对/
  随机舍入 epilogue：显式报错门控；
- Triton shim = torch 执行（签名兼容、性能非 kernel 级）；
- sparse schedule 格式为本移植定义（跨版本同版本配套）。

## 迭代规范

- 提交：Conventional Commits（test:/docs:/fix:，无版本号、无厂商标识、无 GPU 型号）；
- 推送前：`audit.sh` 全树红线审计（误报人工定性）；
- 文档：README 十节（编译/验证/运行只留代码块）+ AGENTS.md 八节；
  覆盖率清单入 `mars/reports/`、测试代码入 `mars/tests/`；
- 四态口径：支持✅/不支持❌（原因具体）/初判不支持⏳（不计分母）/转支持⬆️；
- 一切写入回写 GitHub Projects 三跟踪 issue；Gitee 镜像只代码/tag/Release。
