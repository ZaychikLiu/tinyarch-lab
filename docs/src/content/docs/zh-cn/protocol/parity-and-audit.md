---
title: 一致性检验、源码指纹与审计
description: FP32 分块/递归等价性、执行轨迹指纹、事后累计审计与公开仓库防泄露门禁。
---

## 训推数值一致性（`tinyarch_lab/optim/parity.py`）

- **`chunk_vs_recurrent`**：线性注意力与快权重模型在相同输入下，在 `--mode formal` 与 `python3 -m tinyarch_lab parity` 中强制满足 FP32 分块并行与单步递归最大绝对误差 **`< 1e-4`**。
- **教师强迫对数分布一致性（`compute_logit_parity`）**：在条件 `top20_kl` 与按参考裕度分桶的 `top1_flip_rate` 之外，额外输出全词表粗粒化下界 `top20_plus_other_kl`（将第 21 名至词表末尾归并为单个尾桶）、`ref_topk_mass` 与 `topk_overlap`，避免候选排序从第 21 名跃升第 1 名时仅看条件 `top20_kl` 失盲。
- **BF16 内核黄金基准对拍（`check_bf16_kernel_gold_parity`）**：将候选算子与 FP32 参考输出在 FP64 聚合口径下比较总量相对误差（`rel_avg`）及逐元素最大相对误差（`rel_max`，分母带 `eps` 保护）。
- **`batch_invariance`**：验证批内样本独立性与顺序无关稳定性。
- **低精度模拟**：量化评估 `bf16` / `mxfp8` / `fp4` 舍入误差与状态累积漂移。

```bash
python3 -m tinyarch_lab parity --preset stable_gdn2
```

## 单方法源码指纹（`tinyarch_lab/protocol/fingerprint.py`）

除全局配置指纹 `LMConfig.fingerprint` 外，`method_source_fingerprint(config)` 通过 `sys.settrace` 追踪特定模型在算力审计中实际访问与依赖的模块文件（包含 `tinyarch_lab/methods/<name>/` 插件代码），实现单方法粒度的证据防篡改绑定。只读前向探针（`tinyarch_lab/diagnostics/hooks.py`）仅在开启采样时挂载外部 hook，完全不改动模型源码或序列化指纹。

## 运行审计、只读诊断与仓库防泄露

- `python3 -m tinyarch_lab audit-run --run-dir <run_dir> [--output <audit.json>]`：校验步数单调递增、总 Token 数、实际累计 FLOPs（相对误差 `<= 2%`）与指纹一致性。
- `python3 -m tinyarch_lab diagnose-run <run_dir> [--rank N] [--policy default] [--verify-audit]`：只读离线诊断命令（`tinyarch-lab-run-diagnostics-v1`），解析已完成或运行中的 `metrics.jsonl`（兼容历史扁平键、多 rank、TPU 稀疏采样步与末尾未闭合半行，严格拒绝非有限 JSON 与损坏制品），在不修改磁盘制品的前提下生成覆盖率汇总与上下文告警；配合 `diagnose_monitor_plan(...)`（`tinyarch_lab/checks/doctor.py`）可在训练前审计采样边界与后端可见性。
- `python3 -m tinyarch_lab export-run --run-dir <run_dir> --run-id <id> --title <title> --method-id <method> --audit-path <audit.json> [--tier T0]` / `--check`：在 `results/runs/` 生成不可变运行记录，并校验 `results/` 与 `evidence/` 中全部已提交账本。
- `python3 -m tinyarch_lab check-public`：扫描全仓路径、私密主机名、密钥与受限内部词汇。
