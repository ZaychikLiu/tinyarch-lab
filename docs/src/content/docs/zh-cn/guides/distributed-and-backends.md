---
title: 分布式训练与后端配置
description: 使用 site.local.json 配置目录，并在 CPU、DDP、FSDP2 与 TPU/XLA 上运行及自动重启。
---

## 站点路径配置（`site.example.json`）

复制 `site.example.json` 为 `site.local.json`（已被 `.gitignore` 忽略），即可自定义持久化存储、Hugging Face 缓存、Triton/Inductor 编译缓存与运行输出目录：

```bash
cp site.example.json site.local.json
python3 -m tinyarch_lab train --preset dense_gqa --site-config site.local.json --output runs/local
```

优先级：**CLI 参数 > `--site-config` > `TINYARCH_LAB_*` 环境变量 > 默认值**。

## 后端矩阵（`tinyarch-lab train --backend`）

| 后端 | 启动入口 | 检查点与恢复机制 |
|---|---|---|
| `cpu` | `python3 -m tinyarch_lab train` | 确定性单线程 CPU，原子 `.pt` 与 JSONL 日志 |
| `ddp` | `launch/train_ddp.sh`（`torchrun`） | 支持 CPU/CUDA、中间微步 `no_sync()`、`all_reduce` 验证、每卡 RNG/数据游标保存 |
| `fsdp2` | `launch/train_fsdp2.sh` | 基于 CUDA FSDP2（`apply_fsdp2`），写入共享 DCP 分片与每卡状态（需完整归档全部 rank 与共享分片；用于 `--init-from` 迁移前须先合并为完整权重） |
| `tpu_xla` | `tinyarch_lab/backends/tpu_xla.py` | SPMD 控制器与可选 `torch-xla` 张量切分 |

## 看门狗与断点续训

`launch/watchdog.sh` 在遭遇瞬态中断时自动使用 `--resume auto` 重启，并在触及平滑墙钟预算退出（exit code `3`，已保存完整检查点）时干净终止；Stage-2 上下文扩展可通过 `load_weights_for_transfer`（或 `tinyarch-lab train --init-from`）仅放行 `seq_len` / `rope_base` / `yarn_scale` 等受控字段迁移。

## 注意力与 TPU 算子分发层（`tinyarch_lab/backends/`）

- **`tinyarch_lab/backends/kernels.py`**：`detect_kernel_capabilities()`、`dispatch_attention`（支持 `t_q != t_k` 矩形因果对齐及 `FakeTensorMode` 强制参照回退）与 `dispatch_sparse_attention_hook`（映射已注册 51 种线性混合器中的 30 个 Triton 内核条目 `FLA_TRITON_MAP`，以及 12 个稀疏 `FlexAttention` 钩子 `SPARSE_FLEX_MIXERS`）。
- **`tinyarch_lab/backends/tpu_kernels.py`**：`tpu_splash_attention`（矩形因果对齐）与面向静态 XLA 图编译的 `pad_to_xla_bucket`。

## 可选加速模式与 Megatron-Core 桥接

- **`--speedups {none,exact,fast}`（`tinyarch_lab/backends/speedups.py`）**：`--speedups exact` 启用与断点游标严格对齐的单步 `AsyncBatchPrefetcher` 与锁页内存优化（`--mode formal` 仅放行 `none`/`exact` 并拒绝 `fast`），可通过 `python3 -m tinyarch_lab check-speedups --preset dense_gqa --mode exact` 验证数值一致。
- **`tinyarch-lab megatron-export`（`tinyarch_lab/scaling/megatron_bridge.py`）**：静态校验 `TP`/`PP`/`EP`/`CP` 整除条件并导出 Megatron-Core `TransformerConfig` 与 `pretrain_gpt.py` 参数（非标准线性/循环/残差轴显式标注为 `requires_custom_layer_spec`）。
- **多机扩展脚本（`launch/scaling/`）**：提供 `node.sh`、`benchmark.sh` 与 `s3_sync.sh` 用于多节点 `T2-50B`/`T3` 启动与检查点异步同步。
