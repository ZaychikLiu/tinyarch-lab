---
title: 可运行示例与基准测试套件
description: examples/ 下的开箱即用 CPU 示例脚本与 benchmarks/ 下的可复现吞吐、长上下文及 compile 对齐脚本。
---

仓库根目录下的 `examples/` 与 `benchmarks/` 脚本均在 CI 中按单步门禁执行验证，不依赖外部大型数据集或专门的 GPU 环境。

## 开箱即用示例脚本（`examples/`）

| 脚本文件名 | 演示核心能力 | 运行命令 |
| --- | --- | --- |
| `01_compose_and_audit.py` | 五轴 `LMConfig` 组合、`ModularLM` 构建与 `FakeTensorMode` 算力/角色审计 | `OMP_NUM_THREADS=1 python3 examples/01_compose_and_audit.py` |
| `02_fair_isoflop_comparison.py` | 基于 `calibrate_to_anchor` 与 `admit_config` 的 `±1%` 等 FLOPs 准入标定 | `OMP_NUM_THREADS=1 python3 examples/02_fair_isoflop_comparison.py` |
| `03_save_load_safetensors_and_generate.py` | 原子化 `safetensors` 存档、SHA-256 校验加载与确定性 `generate()` | `OMP_NUM_THREADS=1 python3 examples/03_save_load_safetensors_and_generate.py` |
| `04_mechanistic_lenses_and_monitors.py` | `MonitorSuite` 在线健康监控与 `probe_logit_lens` 逐层概率追踪 | `OMP_NUM_THREADS=1 python3 examples/04_mechanistic_lenses_and_monitors.py` |
| `05_custom_plugin_and_verify.py` | 零改核心文件插件发现、外部模板构建与前反向因果契约核验 | `OMP_NUM_THREADS=1 python3 examples/05_custom_plugin_and_verify.py` |
| `06_lm_eval_harness_bridge.py` | `TinyArchEvalAdapter` 评测接口与 HuggingFace 风格配置导出 | `OMP_NUM_THREADS=1 python3 examples/06_lm_eval_harness_bridge.py` |

## 外部 PEP 621 插件包模版

```bash
pip install -e examples/external_plugin_template
python3 -m tinyarch_lab plugins --audit --check-unknown-ops
```

## 可复现性能与编译对齐基准（`benchmarks/`）

```bash
# 跨架构家族前向/反向吞吐、算力与内存对比表
OMP_NUM_THREADS=1 python3 benchmarks/bench_architectures.py --fast --markdown

# 序列长度扫描：对比稠密 KV 缓存与 MLA / 固定状态 GDN / KDA
OMP_NUM_THREADS=1 python3 benchmarks/bench_context_scaling.py --fast

# Eager 与 torch.compile 数值误差及编译路径探针
OMP_NUM_THREADS=1 python3 benchmarks/bench_compile_parity.py --fast
```
