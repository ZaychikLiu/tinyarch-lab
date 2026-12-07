---
title: CLI 命令参考手册
description: 从 tinyarch_lab.cli.commands.build_parser() 自动提取的全部子命令、分组与完整参数选项说明。
---

所有子命令均支持 `python3 -m tinyarch_lab <command>` 或已安装的 `tinyarch-lab <command>`，在终端默认渲染人类可读表格并在管道重定向时自动输出 JSON（可通过 `--json` / `--format` 显式控制）。

## 全局与通用标志

```bash
tinyarch-lab --help
tinyarch-lab --version
tinyarch-lab <command> --help
```

## 全部子命令索引

| 命令 | 说明 | 位置参数与主要选项 |
|---|---|---|
| `tinyarch-lab ablate` | 运行 CPU 消融实验套件 | `--suite`, `--all`, `--list`, `--include-extended`, `--strict-triple-alignment`, `--per-arm-hpo` ([全量 8 项 ↓](#cmd-ablate)) |
| `tinyarch-lab audit` | 审计模型 FLOPs、参数量与 KV/状态显存占用 | `--preset`, `--seq-len`, `--verbose`, `--format`, `--json` ([参数详情 ↓](#cmd-audit)) |
| `tinyarch-lab audit-run` | 只读核验已完成的训练运行目录（不修改原目录） | `[run_dir]`, `--run-dir`, `--output` ([参数详情 ↓](#cmd-audit-run)) |
| `tinyarch-lab backends` | 探测可选算子内核与加速器后端能力 | — |
| `tinyarch-lab bench` | 运行全部 6 项确定性微型基准测试套件 | `--fast`, `--workers`, `--out` ([参数详情 ↓](#cmd-bench)) |
| `tinyarch-lab calibrate` | 校准预设宽度或深度以匹配锚点单 Token FLOPs | `--preset`, `--anchor`, `--tol` ([参数详情 ↓](#cmd-calibrate)) |
| `tinyarch-lab check-public` | 检查仓库文件是否包含私有信息或本地路径 | `--root` ([参数详情 ↓](#cmd-check-public)) |
| `tinyarch-lab check-speedups` | 验证 `--speedups` 加速模式的确定性数值一致性 | `--preset`, `--mode`, `--steps`, `--seed` ([参数详情 ↓](#cmd-check-speedups)) |
| `tinyarch-lab conjectures` | 运行 CPU 假设验证实验室 | `--lab`, `--all`, `--list`, `--fast`, `--workers` ([参数详情 ↓](#cmd-conjectures)) |
| `tinyarch-lab core-eval` | 运行 CORE-22 评测或合成冒烟验证 | `--preset`, `--checkpoint`, `--tasks-dir`, `--smoke`, `--long-context`, `--long-context-mode` ([全量 9 项 ↓](#cmd-core-eval)) |
| `tinyarch-lab diagnose-run` | 检查训练遥测日志与健康诊断历史 | `<run_dir>`, `--rank`, `--policy`, `--verify-audit` ([参数详情 ↓](#cmd-diagnose-run)) |
| `tinyarch-lab diff` | 对比 2 到 3 个预设的架构轴、修饰算子与审计成本 | `<preset_a>`, `<preset_b>`, `[preset_c]`, `--seq-len`, `--format`, `--json` ([参数详情 ↓](#cmd-diff)) |
| `tinyarch-lab dlm-demo` | 运行多轮 AR 与扩散语言模型（DLM）对照实验 | `--fast` ([参数详情 ↓](#cmd-dlm-demo)) |
| `tinyarch-lab doctor` | 诊断配置陷阱、运行环境与公开仓库合规性 | `--preset`, `--config`, `--all`, `--determinism`, `--determinism-suite`, `--presets` ([全量 10 项 ↓](#cmd-doctor)) |
| `tinyarch-lab eval` | 评测已校验的模型检查点 | `--checkpoint`, `--dataset`, `--data-dir`, `--batch-size`, `--seed`, `--probes` ([全量 9 项 ↓](#cmd-eval)) |
| `tinyarch-lab export-run` | 创建或核验不可变公开实验结果账本 | `--check`, `--run-dir`, `--root`, `--run-id`, `--title`, `--method-id` ([全量 10 项 ↓](#cmd-export-run)) |
| `tinyarch-lab export-site` | 导出基准评测与架构图谱 JSON 数据 | `--fast`, `--workers`, `--out-dir` ([参数详情 ↓](#cmd-export-site)) |
| `tinyarch-lab generate` | 使用参考解码器生成 Token ID 序列 | `--checkpoint`, `--preset`, `--prompt`, `--tokens`, `--max-new-tokens`, `--temperature` ([全量 7 项 ↓](#cmd-generate)) |
| `tinyarch-lab gym-demo` | 提交受限微型运行并核验签名证据回执 | — |
| `tinyarch-lab gym-serve` | 启动 TinyArch Lab Arena 的 MCP stdio 或 HTTP 服务端 | `--transport`, `--host`, `--port`, `--db`, `--profile`, `--resources` ([全量 9 项 ↓](#cmd-gym-serve)) |
| `tinyarch-lab gym-trial` | 基于 TOML 会话配置启动端到端 Agent Arena 实验 | `--config`, `--dry-run`, `--profile`, `--resources`, `--data-dir`, `--output-dir` ([全量 7 项 ↓](#cmd-gym-trial)) |
| `tinyarch-lab gym-verify-submission` | 离线校验导出的 Arena 提交包、轨迹回放与条目卡 | `<path>`, `--secret-key` ([参数详情 ↓](#cmd-gym-verify-submission)) |
| `tinyarch-lab lenses` | 运行四合一机理探针（LogitLens、TunedLens、CodaLens、JLens） | `--preset`, `--checkpoint`, `--mode`, `--seq-len`, `--top-k`, `--fit-steps` ([全量 11 项 ↓](#cmd-lenses)) |
| `tinyarch-lab list` | 列出已注册架构预设 | `--family`, `--format`, `--json` ([参数详情 ↓](#cmd-list)) |
| `tinyarch-lab megatron-export` | 为预设或配置导出 Megatron-Core TransformerConfig 配方 | `--preset`, `--config`, `--tp`, `--pp`, `--ep`, `--cp` ([全量 9 项 ↓](#cmd-megatron-export)) |
| `tinyarch-lab merge-checkpoints` | 使用 WSMCheckpointMerger 合并已校验检查点 | `--checkpoints`, `--weights`, `--out` ([参数详情 ↓](#cmd-merge-checkpoints)) |
| `tinyarch-lab model` | 模型预设、对比、插件与脚手架子命令组 | — |
| `tinyarch-lab monitor` | 运行可插拔专家监控组件或检查训练运行目录 | `--preset`, `--checkpoint`, `--run-dir`, `--components`, `--seq-len`, `--seed` ([全量 11 项 ↓](#cmd-monitor)) |
| `tinyarch-lab multimodal-demo` | 运行轻量多模态前缀嵌入验证 | `--preset`, `--fast`, `--seed` ([参数详情 ↓](#cmd-multimodal-demo)) |
| `tinyarch-lab mup-check` | 运行 μP / 标准参数化（SP）宽度缩放坐标检查 | `--preset` ([参数详情 ↓](#cmd-mup-check)) |
| `tinyarch-lab new-method` | 生成零侵入式方法插件脚手架 | `<slug>`, `--family`, `--hook`, `--out-dir`, `--with-test` ([参数详情 ↓](#cmd-new-method)) |
| `tinyarch-lab parallelism` | 解析式 TP/PP/EP/CP/FSDP 多维并行规划器 | `--preset`, `--params-total`, `--params-active`, `--n-gpus`, `--gpus-per-node`, `--n-layers` ([全量 20 项 ↓](#cmd-parallelism)) |
| `tinyarch-lab parity` | 验证 FP32 分块与递归前向及批次不变性数值一致 | `--preset` ([参数详情 ↓](#cmd-parity)) |
| `tinyarch-lab plugins` | 列出方法插件元数据 | `--audit`, `--name`, `--check-unknown-ops`, `--format`, `--json` ([参数详情 ↓](#cmd-plugins)) |
| `tinyarch-lab prepare` | 生成合成分片、校验本地数据或输出锁定 Climbmix 清单 | `--source`, `--out-dir`, `--data-dir`, `--num-tokens`, `--vocab-size`, `--seed` ([全量 10 项 ↓](#cmd-prepare)) |
| `tinyarch-lab rl-demo` | 运行 RLVR 训练-推理对齐对照实验 | `--algorithm`, `--mismatch-noise` ([参数详情 ↓](#cmd-rl-demo)) |
| `tinyarch-lab roofline` | 解析式推理 Roofline 性能建模（非实测基准） | `--preset`, `--hw`, `--arch`, `--seq-len`, `--params-total`, `--params-active` ([全量 12 项 ↓](#cmd-roofline)) |
| `tinyarch-lab systems` | 系统 Roofline、并行规划、缩放与后端子命令组 | — |
| `tinyarch-lab throughput` | 测量本机合成微吞吐量（不代表集群实测耗时） | `--preset`, `--batch-size`, `--seq-len`, `--steps`, `--no-backward` ([参数详情 ↓](#cmd-throughput)) |
| `tinyarch-lab train` | 运行可断点续训的模型训练 | `--config`, `--preset`, `--init-from`, `--seq-len`, `--width`, `--rope-base` ([全量 58 项 ↓](#cmd-train)) |
| `tinyarch-lab transfer-diag` | 针对 T1-Bridge/T2 遥测的严格闭环（n>=5）跨尺度 Spearman 秩反转诊断 | `--input`, `--min-spearman`, `--higher-is-better` ([参数详情 ↓](#cmd-transfer-diag)) |
| `tinyarch-lab universal-fit` | 拟合通用缩放律坍缩轨迹与配套步长 LR/WD 缩放规则 | `--input`, `--demo`, `--schedule`, `--horizon-rule` ([参数详情 ↓](#cmd-universal-fit)) |

## 分组命令入口（`model` / `systems`）

| 分组入口 | 等价直达命令 | 说明 |
|---|---|---|
| `tinyarch-lab model list` | `tinyarch-lab list` | 列出已注册架构预设 |
| `tinyarch-lab model diff` | `tinyarch-lab diff` | 对比 2 到 3 个预设的架构轴、修饰算子与审计成本 |
| `tinyarch-lab model plugins` | `tinyarch-lab plugins` | 列出方法插件元数据 |
| `tinyarch-lab model new` | `tinyarch-lab new-method` | 生成零侵入式方法插件脚手架 |
| `tinyarch-lab systems roofline` | `tinyarch-lab roofline` | 解析式推理 Roofline 性能建模（非实测基准） |
| `tinyarch-lab systems parallelism` | `tinyarch-lab parallelism` | 解析式 TP/PP/EP/CP/FSDP 多维并行规划器 |
| `tinyarch-lab systems mup` | `tinyarch-lab mup-check` | 运行 μP / 标准参数化（SP）宽度缩放坐标检查 |
| `tinyarch-lab systems scaling-fit` | `tinyarch-lab universal-fit` | 拟合通用缩放律坍缩轨迹与配套步长 LR/WD 缩放规则 |
| `tinyarch-lab systems transfer` | `tinyarch-lab transfer-diag` | 针对 T1-Bridge/T2 遥测的严格闭环（n>=5）跨尺度 Spearman 秩反转诊断 |
| `tinyarch-lab systems megatron-export` | `tinyarch-lab megatron-export` | 为预设或配置导出 Megatron-Core TransformerConfig 配方 |
| `tinyarch-lab systems backends` | `tinyarch-lab backends` | 探测可选算子内核与加速器后端能力 |

## 完整参数参考

<details id="cmd-ablate">
<summary><code>tinyarch-lab ablate</code> — 展开全部 8 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--suite` | — | — | 按 ID 运行单个消融套件 |
| `--all` | — | `False` | 运行全部已注册消融实验套件 |
| `--list` | — | `False` | 列出核心及扩展消融实验套件名称 |
| `--include-extended` | — | `False` | 配合 `--all` 一并运行扩展消融套件 |
| `--strict-triple-alignment` | — | `False` | 强制要求严格三重对齐 |
| `--per-arm-hpo` | — | `False` | 启用受限单臂超参数搜索 |
| `--fast` | — | `False` | 使用快速微步数配置 |
| `--workers` | — | `1` | 并行工作进程数 |

</details>

<details id="cmd-audit">
<summary><code>tinyarch-lab audit</code> — 展开全部 5 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | 已注册预设或插件名称（默认：dense_gqa） |
| `--seq-len` | — | — | 覆盖算力追踪使用的序列长度 |
| `--verbose` | — | `False` | 在表格模式下输出完整优化器与 ATen 算子分解 |
| `--format` | `auto`, `table`, `json` | `auto` | 输出格式（auto：终端与 list 默认表格，管道自动 JSON） |
| `--json` | — | `False` | 输出机器可读 JSON（`--format json` 简写） |

</details>

<details id="cmd-audit-run">
<summary><code>tinyarch-lab audit-run</code> — 展开全部 3 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `[run_dir]` | — | — | 训练运行目录 |
| `--run-dir` | — | — | 训练运行目录（参数选项形式） |
| `--output` | — | — | 可选写入审计报告 JSON 的输出路径 |

</details>

<details id="cmd-bench">
<summary><code>tinyarch-lab bench</code> — 展开全部 3 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--fast` | — | `False` | 运行精简步数冒烟基准测试 |
| `--workers` | — | `1` | 并行工作进程数 |
| `--out` | — | `results/bench.json` | 输出 JSON 文件路径 |

</details>

<details id="cmd-calibrate">
<summary><code>tinyarch-lab calibrate</code> — 展开全部 3 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | 已注册预设或插件名称（默认：dense_gqa） |
| `--anchor` | — | `dense_gqa` | 参考锚点预设（默认：dense_gqa） |
| `--tol` | — | `0.01` | 单 Token FLOPs 相对校准容差 |

</details>

<details id="cmd-check-public">
<summary><code>tinyarch-lab check-public</code> — 展开全部 1 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--root` | — | `.` | 仓库根目录路径 |

</details>

<details id="cmd-check-speedups">
<summary><code>tinyarch-lab check-speedups</code> — 展开全部 4 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | 预设名称 |
| `--mode` | `exact`, `fast` | `exact` | 待校验的算子加速模式 |
| `--steps` | — | `2` | 验证步数 |
| `--seed` | — | `42` | 伪随机种子 |

</details>

<details id="cmd-conjectures">
<summary><code>tinyarch-lab conjectures</code> — 展开全部 5 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--lab` | — | — | 按 ID 运行单个验证实验室 |
| `--all` | — | `False` | 运行全部已注册假设验证实验室 |
| `--list` | — | `False` | 列出核心与前沿假设验证实验室 ID |
| `--fast` | — | `False` | 使用快速微步数配置 |
| `--workers` | — | `1` | 并行工作进程数 |

</details>

<details id="cmd-core-eval">
<summary><code>tinyarch-lab core-eval</code> — 展开全部 9 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | 预设名称 |
| `--checkpoint` | — | — | 已校验的检查点路径 |
| `--tasks-dir` | — | — | 包含 CORE-22 任务文件的目录 |
| `--smoke` | — | `False` | 运行快速合成冒烟评测 |
| `--long-context` | — | `False` | 运行长上下文大海捞针/多键检索评测 |
| `--long-context-mode` | `random`, `natural_multikey` | `random` | 长上下文探测模式 |
| `--strict-length` | — | `False` | 强制要求按完整配置序列长度评测 |
| `--generative-em` | — | `False` | 运行生成式精确匹配（EM）评测 |
| `--seed` | — | `42` | 伪随机种子 |

</details>

<details id="cmd-diagnose-run">
<summary><code>tinyarch-lab diagnose-run</code> — 展开全部 4 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `<run_dir>` | — | — | 训练运行目录 |
| `--rank` | — | — | 指定待检查的分布式进程号（rank） |
| `--policy` | `default` | `default` | 健康告警策略 |
| `--verify-audit` | — | `False` | 同时校验训练运行审计完整性 |

</details>

<details id="cmd-diff">
<summary><code>tinyarch-lab diff</code> — 展开全部 6 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `<preset_a>` | — | — | 参考锚点预设名称 |
| `<preset_b>` | — | — | 第二个待对比预设名称 |
| `[preset_c]` | — | — | 可选的第三个待对比预设名称 |
| `--seq-len` | — | — | 覆盖用于成本对比的序列长度 |
| `--format` | `auto`, `table`, `json` | `auto` | 输出格式（auto：终端与 list 默认表格，管道自动 JSON） |
| `--json` | — | `False` | 输出机器可读 JSON（`--format json` 简写） |

</details>

<details id="cmd-dlm-demo">
<summary><code>tinyarch-lab dlm-demo</code> — 展开全部 1 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--fast` | — | `False` | 运行精简步数冒烟演示 |

</details>

<details id="cmd-doctor">
<summary><code>tinyarch-lab doctor</code> — 展开全部 10 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | — | 待诊断的预设名称 |
| `--config` | — | — | 待诊断的配置 JSON 文件路径 |
| `--all` | — | `False` | 诊断所有已注册预设 |
| `--determinism` | — | `False` | 校验固定随机种子的前向/反向确定性及检查点往返一致性 |
| `--determinism-suite` | — | `False` | 在代表性稠密、线性、MoE 与循环预设上运行确定性检查 |
| `--presets` | — | — | 供 `--determinism-suite` 或多预设 `--determinism` 使用的预设列表 |
| `--require-safetensors` | — | `False` | 若未安装 `safetensors` 则令确定性检查失败 |
| `--seed` | — | `2026` | 配合 `--determinism` 使用的随机种子 |
| `--format` | `auto`, `table`, `json` | `auto` | 输出格式（auto：终端与 list 默认表格，管道自动 JSON） |
| `--json` | — | `False` | 输出机器可读 JSON（`--format json` 简写） |

</details>

<details id="cmd-eval">
<summary><code>tinyarch-lab eval</code> — 展开全部 9 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--checkpoint` | — | — | 检查点目录或文件路径 |
| `--dataset` | `synthetic`, `shards` | `synthetic` | 评测数据源 |
| `--data-dir` | — | — | 包含二进制 Token 分片的目录 |
| `--batch-size` | — | `8` | 评测批大小 |
| `--seed` | — | `42` | 评测伪随机种子 |
| `--probes` | — | `False` | 运行 MQAR 召回与归纳探针 |
| `--run-audits` | — | `False` | 运行诊断性评测审计 |
| `--max-docs` | — | `256` | 最大评测分片文档数 |
| `--output` | — | — | 可选输出 JSON 文件路径 |

</details>

<details id="cmd-export-run">
<summary><code>tinyarch-lab export-run</code> — 展开全部 10 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--check` | — | `False` | 校验全部已提交的公开证据账本 |
| `--run-dir` | — | — | 待导出为封装账本的训练运行目录 |
| `--root` | — | `.` | 执行 `--check` 校验的仓库根目录 |
| `--run-id` | — | — | 不可变运行账本唯一标识 ID |
| `--title` | — | — | 人类可读的结果账本标题 |
| `--method-id` | — | — | 已注册方法或预设 ID |
| `--audit-path` | — | — | `audit-run` 输出的 JSON 报告路径 |
| `--out-dir` | — | `results/runs` | 运行结果账本输出目录 |
| `--tier` | — | — | 基准层级标签（例如 T0） |
| `--integrity-only` | — | `False` | 仅校验账本封装签名与 Schema 完整性，不重跑模型算力追踪 |

</details>

<details id="cmd-export-site">
<summary><code>tinyarch-lab export-site</code> — 展开全部 3 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--fast` | — | `False` | 运行精简步数快速导出 |
| `--workers` | — | — | 并行工作进程数 |
| `--out-dir` | — | `website/src/data` | 输出目录 |

</details>

<details id="cmd-generate">
<summary><code>tinyarch-lab generate</code> — 展开全部 7 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--checkpoint` | — | — | 已校验的检查点路径 |
| `--preset` | — | `dense_gqa` | 未提供检查点时使用的预设名称 |
| `--prompt` | — | `""` | 字节级生成的 UTF-8 提示词字符串 |
| `--tokens` | — | — | 逗号分隔的输入 Token ID 列表 |
| `--max-new-tokens` | — | `16` | 最多生成的 Token 数 |
| `--temperature` | — | `0.0` | 采样温度（0 表示贪心解码） |
| `--seed` | — | `42` | 采样伪随机种子 |

</details>

<details id="cmd-gym-serve">
<summary><code>tinyarch-lab gym-serve</code> — 展开全部 9 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--transport` | `stdio`, `http` | `stdio` | 服务端传输模式（stdio 或 http） |
| `--host` | — | `127.0.0.1` | 回环 HTTP 监听地址 |
| `--port` | — | `0` | HTTP 监听端口（0 表示自动分配临时端口） |
| `--db` | — | `:memory:` | SQLite 账本与竞技场状态库路径 |
| `--profile` | — | `micro_synthetic` | 默认竞技场执行档位 |
| `--resources` | — | — | 可选的 GPU 或 TPU 资源清单 JSON 文件 |
| `--data-dir` | — | — | 可选的已分词分片数据集目录 |
| `--auth-token` | — | — | 可选的显式 HTTP Bearer 认证令牌 |
| `--isolation` | `auto`, `subprocess_rlimit`, `bwrap`, `docker`, `none` | `auto` | 沙箱隔离后端模式 |

</details>

<details id="cmd-gym-trial">
<summary><code>tinyarch-lab gym-trial</code> — 展开全部 7 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--config` | — | — | TOML 会话配置文件路径 |
| `--dry-run` | — | `False` | 仅预览解析后的试验配置但不实际启动执行 |
| `--profile` | — | — | 覆盖默认的执行档位 |
| `--resources` | — | — | 可选的 GPU 或 TPU 资源清单 JSON 文件 |
| `--data-dir` | — | — | 可选的已分词分片数据集目录 |
| `--output-dir` | — | — | 保存试验账本与产物的输出目录 |
| `--agent-cmd` | — | — | 覆盖配置中的 Coding Agent 启动命令 |

</details>

<details id="cmd-gym-verify-submission">
<summary><code>tinyarch-lab gym-verify-submission</code> — 展开全部 2 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `<path>` | — | — | 待校验的提交包、轨迹或条目卡 JSON 路径 |
| `--secret-key` | — | — | 用于签名校验的可选 HMAC 密钥 |

</details>

<details id="cmd-lenses">
<summary><code>tinyarch-lab lenses</code> — 展开全部 11 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | `loop_prc` | 预设名称 |
| `--checkpoint` | — | — | 已校验的检查点路径 |
| `--mode` | `logit`, `tuned`, `coda`, `jlens`, `all` | `all` | 探针模式 |
| `--seq-len` | — | `16` | 探测序列长度 |
| `--top-k` | — | `5` | 每层返回的 Top-k 预测 Token 数 |
| `--fit-steps` | — | `15` | TunedLens 拟合训练步数 |
| `--position` | — | `-1` | JLens Jacobian 探针的目标 Token 位置 |
| `--seed` | — | `42` | 伪随机种子 |
| `--output` | — | — | 可选输出 JSON 文件路径 |
| `--format` | `auto`, `table`, `json` | `auto` | 输出格式（auto：终端与 list 默认表格，管道自动 JSON） |
| `--json` | — | `False` | 输出机器可读 JSON（`--format json` 简写） |

</details>

<details id="cmd-list">
<summary><code>tinyarch-lab list</code> — 展开全部 3 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--family` | `baseline`, `linear`, `sparse`, `kv_friendly`, `hybrid`, `residual`, `moe`, `looped`, `memory`, `others` | — | 按架构家族过滤预设列表 |
| `--format` | `auto`, `table`, `json` | `auto` | 输出格式（auto：终端与 list 默认表格，管道自动 JSON） |
| `--json` | — | `False` | 输出机器可读 JSON（`--format json` 简写） |

</details>

<details id="cmd-megatron-export">
<summary><code>tinyarch-lab megatron-export</code> — 展开全部 9 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | `t3_moe_relu2` | 待导出的预设名称 |
| `--config` | — | — | 待导出的序列化 LMConfig JSON 路径 |
| `--tp` | — | `1` | 张量并行（TP）度 |
| `--pp` | — | `1` | 流水线并行（PP）度 |
| `--ep` | — | `1` | 专家并行（EP）度 |
| `--cp` | — | `1` | 上下文并行（CP）度 |
| `--global-batch-tokens` | — | `1048576` | 全局批大小（按 Token 数计） |
| `--seq-len` | — | — | 覆盖序列长度 |
| `--fp32` | — | `False` | 导出 FP32 配方而非 bf16 |

</details>

<details id="cmd-merge-checkpoints">
<summary><code>tinyarch-lab merge-checkpoints</code> — 展开全部 3 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--checkpoints` | — | — | 待合并的检查点路径列表 |
| `--weights` | — | — | 可选各检查点的正权重 |
| `--out` | — | — | 合并后检查点的输出文件或目录 |

</details>

<details id="cmd-monitor">
<summary><code>tinyarch-lab monitor</code> — 展开全部 11 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | — | 用于实时前向监控的预设名称 |
| `--checkpoint` | — | — | 已校验的检查点路径 |
| `--run-dir` | — | — | 待检查的已有训练运行目录 |
| `--components` | — | `all` | 逗号分隔的监控组件名（moe、loop、depth_residual、mixers、precision_rlvr）或 'all' |
| `--seq-len` | — | `16` | 序列长度 |
| `--seed` | — | `42` | 伪随机种子 |
| `--depthbench` | — | `False` | 包含真实 DepthBench 深度探测 |
| `--rank` | — | — | 用于检查 `--run-dir` 的分布式进程号（rank） |
| `--output` | — | — | 可选输出 JSON 文件路径 |
| `--format` | `auto`, `table`, `json` | `auto` | 输出格式（auto：终端与 list 默认表格，管道自动 JSON） |
| `--json` | — | `False` | 输出机器可读 JSON（`--format json` 简写） |

</details>

<details id="cmd-multimodal-demo">
<summary><code>tinyarch-lab multimodal-demo</code> — 展开全部 3 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | 预设名称 |
| `--fast` | — | `False` | 运行精简步数演示 |
| `--seed` | — | `42` | 伪随机种子 |

</details>

<details id="cmd-mup-check">
<summary><code>tinyarch-lab mup-check</code> — 展开全部 1 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | 用于 μP/SP 坐标检查的预设名称 |

</details>

<details id="cmd-new-method">
<summary><code>tinyarch-lab new-method</code> — 展开全部 5 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `<slug>` | — | — | 小写 snake_case 格式的插件标识符 |
| `--family` | `baseline`, `linear`, `sparse`, `kv_friendly`, `hybrid`, `residual`, `moe`, `looped`, `memory`, `others` | — | 目标架构家族 |
| `--hook` | `mixer`, `ffn`, `block`, `model`, `config_overrides` | — | 插件扩展钩子类型 |
| `--out-dir` | — | `tinyarch_lab/methods` | 插件包的父目录路径 |
| `--with-test` | — | `False` | 同步生成插件契约与算力审计 pytest 冒烟测试 |

</details>

<details id="cmd-parallelism">
<summary><code>tinyarch-lab parallelism</code> — 展开全部 20 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | — | 从已注册预设填充模型维度参数 |
| `--params-total` | — | — | 总参数量（单位：十亿 / B） |
| `--params-active` | — | — | 激活参数量（单位：十亿 / B） |
| `--n-gpus` | — | — | 覆盖总 GPU 数 |
| `--gpus-per-node` | — | — | 覆盖单节点 GPU 数 |
| `--n-layers` | — | — | 覆盖模型层数 |
| `--d-model` | — | — | 覆盖模型隐藏维度 d-model |
| `--n-heads` | — | — | 覆盖 Query 头数 |
| `--n-kv-heads` | — | — | 覆盖 KV 头数 |
| `--seq-len` | — | — | 覆盖序列长度 seq-len |
| `--global-batch-tokens` | — | — | 覆盖全局批 Token 数 |
| `--tp` | — | — | 覆盖张量并行度 tp |
| `--pp` | — | — | 覆盖流水线并行度 pp |
| `--ep` | — | — | 覆盖专家并行度 ep |
| `--cp` | — | — | 覆盖上下文并行度 cp |
| `--hw` | `a100_80gb`, `apple_m3_ultra`, `apple_m4_max`, `b200_sxm`, `gb200_nvl72`, `gb300_nvl144`, `h100_sxm`, `h200_sxm`, `h20_96gb`, `mi300x`, `mi355x`, `rtx_5090`, `tpu_v5p`, `tpu_v6e`, `tpu_v7_ironwood`, `vera_rubin_nvl72` | `h100_sxm` | 硬件规格配置 ID |
| `--cp-mode` | `ring`, `ulysses` | `ring` | 上下文并行通信模式 |
| `--optimizer` | `muon_hybrid`, `adamw`, `adam`, `sgd` | `muon_hybrid` | 优化器状态显存模型档案 |
| `--activation-checkpointing / --no-activation-checkpointing` | — | `True` | 在显存估算中计入激活重计算开销 |
| `--dualpipe` | — | `False` | 使用 DualPipe 双向流水线调度 |

</details>

<details id="cmd-parity">
<summary><code>tinyarch-lab parity</code> — 展开全部 1 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | 已注册预设或插件名称（默认：dense_gqa） |

</details>

<details id="cmd-plugins">
<summary><code>tinyarch-lab plugins</code> — 展开全部 5 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--audit` | — | `False` | 校验全部插件契约规范 |
| `--name` | — | — | 按精确插件名过滤插件列表 |
| `--check-unknown-ops` | — | `False` | 在 `--audit` 算力追踪期间强制要求 `unknown_ops == {}` |
| `--format` | `auto`, `table`, `json` | `auto` | 输出格式（auto：终端与 list 默认表格，管道自动 JSON） |
| `--json` | — | `False` | 输出机器可读 JSON（`--format json` 简写） |

</details>

<details id="cmd-prepare">
<summary><code>tinyarch-lab prepare</code> — 展开全部 10 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--source` | `synthetic`, `local`, `climbmix` | `synthetic` | 数据集来源 |
| `--out-dir` | — | `data/prepared` | 输出目录 |
| `--data-dir` | — | — | 本地数据校验输入目录 |
| `--num-tokens` | — | `4096` | 合成分片的 Token 总数 |
| `--vocab-size` | — | `256` | 合成分片词表大小 |
| `--seed` | — | `42` | 伪随机种子 |
| `--binary-dtype` | `uint16`, `uint32` | `uint16` | 分片二进制整数数据类型 |
| `--layout` | `flat`, `split` | `split` | 分片目录布局方式 |
| `--max-tokens` | — | — | 可选 Token 总数上限 |
| `--dry-run` | — | `False` | 仅校验与规划，不写出分片文件 |

</details>

<details id="cmd-rl-demo">
<summary><code>tinyarch-lab rl-demo</code> — 展开全部 2 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--algorithm` | `grpo`, `dapo`, `reinforce_pp`, `rloo`, `maxrl`, `gspo`, `cispo`, `sapo`, `reinforce_zero`, `vimco`, `dr_grpo`, `gmpo` | `grpo` | RLVR 策略优化算法 |
| `--mismatch-noise` | — | `0.0` | 合成 rollout 与策略分布失配噪声强度 |

</details>

<details id="cmd-roofline">
<summary><code>tinyarch-lab roofline</code> — 展开全部 12 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | — | 从已注册预设填充架构几何参数 |
| `--hw` | `a100_80gb`, `apple_m3_ultra`, `apple_m4_max`, `b200_sxm`, `gb200_nvl72`, `gb300_nvl144`, `h100_sxm`, `h200_sxm`, `h20_96gb`, `mi300x`, `mi355x`, `rtx_5090`, `tpu_v5p`, `tpu_v6e`, `tpu_v7_ironwood`, `vera_rubin_nvl72` | `h100_sxm` | 硬件规格配置 ID |
| `--arch` | `mha`, `gqa`, `mqa`, `mla`, `gva_kv`, `swa`, `gdn`, `kda`, `hybrid_3_1_gdn_full`, `hybrid_3_1_kda_mla`, `hybrid_5_1_swa_full`, `yoco` | `gqa` | 注意力 / KV 缓存布局家族 |
| `--seq-len` | — | — | 覆盖序列长度 |
| `--params-total` | — | `7` | 总参数量（单位：十亿 / B） |
| `--params-active` | — | `7` | 激活参数量（单位：十亿 / B） |
| `--n-layers` | — | `32` | Transformer 层数 |
| `--n-heads` | — | `32` | Query 头数 |
| `--n-kv-heads` | — | `8` | KV 头数 |
| `--head-dim` | — | `128` | 注意力头维度 |
| `--batch-size` | — | `1` | 推理批大小 |
| `--precision` | `bf16`, `fp16`, `fp8`, `fp4` | `bf16` | 计算数值精度 |

</details>

<details id="cmd-throughput">
<summary><code>tinyarch-lab throughput</code> — 展开全部 5 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | 预设名称 |
| `--batch-size` | — | `2` | 微批大小 |
| `--seq-len` | — | — | 覆盖序列长度 |
| `--steps` | — | `3` | 计时步数 |
| `--no-backward` | — | `False` | 仅测量前向传播耗时 |

</details>

<details id="cmd-train">
<summary><code>tinyarch-lab train</code> — 展开全部 58 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--config` | — | — | 序列化的 LMConfig JSON 配置文件路径 |
| `--preset` | — | `dense_gqa` | 已注册预设或插件名称（默认：dense_gqa） |
| `--init-from` | — | — | 从已有检查点初始化模型权重 |
| `--seq-len` | — | — | 覆盖预设序列长度 |
| `--width` | — | — | 覆盖预设模型宽度（d_model） |
| `--rope-base` | — | — | 覆盖 RoPE 基础频率 theta |
| `--yarn-scale` | — | — | 覆盖 YaRN 上下文缩放因子 |
| `--meta-init` | — | `False` | 在分片前先于 meta 设备构建模型 |
| `--dataset` | `synthetic`, `shards` | `synthetic` | 训练数据源（默认：synthetic） |
| `--data-dir` | — | — | 包含二进制 Token 分片的目录 |
| `--data-mix` | — | — | 多源数据配比 JSON 清单路径 |
| `--tokenizer` | — | `byte` | 分片准备使用的分词器模式（默认：byte） |
| `--binary-dtype` | `uint16`, `uint32` | — | 二进制分片的 Token 数据类型（省略时自动探测） |
| `--pack-mode` | `concat`, `varlen` | `concat` | 跨文档序列打包模式（默认：concat） |
| `--eos-id` | — | — | 用于变长文档边界隔离的结束符 Token ID |
| `--doc-mask-ratio` | — | `0.0` | 使用文档内因果掩码的批次比例 |
| `--batch-size` | — | `8` | 单卡微批大小（默认：8） |
| `--grad-accum` | — | `1` | 每次优化器更新的梯度累积微步数（默认：1） |
| `--steps` | — | `60` | 执行的总优化器更新步数（默认：60） |
| `--optimizer` | `adamw`, `muon_hybrid`, `normuon_hybrid`, `anvil_hybrid`, `streaming_muon`, `cautious_adamw`, `hyperball_hybrid`, `soap_hybrid`, `dion_hybrid`, `mars_hybrid`, `sso_hybrid`, `galore_hybrid`, `lion`, `schedule_free`, `contra_soft_muon`, `transport_muon`, `muonr_hybrid`, `polar_adamw`, `scion_hybrid`, `echelon_hybrid`, `adam_atan2`, `muon_clip`, `cautious_muon`, `ademamix`, `psgd_kron`, `shampoo_hybrid`, `polar_express_hybrid`, `newton_muon`, `muonh`, `pion`, `muonc`, `muonc_hybrid`, `stiefel_muon`, `muont`, `adamt`, `muon_soda`, `kl_psgd`, `feature_newton_muon`, `conic_lifting`, `spectral_sphere_muon`, `row_spectral_muon`, `dion3`, `auon`, `magma`, `kl_shampoo`, `kl_soap`, `okls`, `independent_wd`, `amuse`, `low_bit_muon_momentum`, `muloco`, `aurora`, `unormuon`, `aro`, `bam`, `conda`, `adamuon`, `pisa`, `nexus_sgd`, `dimuon`, `feature_newton_muon_cov`, `spectral_switch_muonr` | `adamw` | 优化器家族或矩阵/AdamW 混合拆分方案（覆盖 41 核心 + 21 前沿优化器，默认：adamw） |
| `--muon-scale-mode` | `moonlight`, `spectral_mup`, `annealed_mup` | — | 矩阵优化器的宽度/纵横比缩放规则 |
| `--lr` | — | `0.001` | 主参数/矩阵参数峰值学习率（默认：1e-3） |
| `--adam-lr` | — | — | 为 AdamW 保护参数角色单独指定学习率 |
| `--min-lr-ratio` | — | — | 衰减结束时的最小学习率比例 |
| `--lr-schedule` | `cosine`, `wsd`, `wsd_cosine`, `wsd_linear`, `wsd_1sqrt`, `constant`, `air`, `variational_wn`, `reciprocal_wd`, `adam_elr`, `scheduleless` | `cosine` | 学习率衰减调度策略（默认：cosine） |
| `--warmup-steps` | — | `5` | 线性预热步数（默认：5） |
| `--decay-steps` | — | — | WSD 学习率调度的显式衰减阶段步数 |
| `--weight-decay` | — | `0.01` | 解耦权重衰减系数（默认：0.01） |
| `--grad-clip` | — | `1.0` | 全局梯度 L2 范数裁剪阈值（默认：1.0） |
| `--z-loss-coef` | — | `0.0` | 输出 log-Z 稳定辅助损失权重（默认：0.0） |
| `--qk-clip-tau` | — | `0.0` | MuonClip 注意力 Logit 阈值 tau；0 表示关闭（默认：0.0） |
| `--wsm-merge-window` | — | `0` | WSM 尾部检查点合并窗口；0 表示关闭（默认：0） |
| `--seed` | — | `42` | 模型初始化与合成数据伪随机种子（默认：42） |
| `--backend` | `auto`, `cpu`, `ddp`, `fsdp2`, `tpu_xla` | — | 执行后端（默认：自动探测） |
| `--mode` | `research`, `formal` | `research` | 运行准入模式：research 允许诊断；formal 强制完整审计（默认：research） |
| `--speedups` | `none`, `exact`, `fast` | `none` | 算子加速模式（默认：none） |
| `--bf16` | — | `False` | 启用 bfloat16 混合精度计算 |
| `--activation-checkpointing / --no-activation-checkpointing` | — | `False` | 启用 Transformer 块激活重计算（默认：False） |
| `--tpu-fsdp` | — | `0` | TPU FSDP 分片度；0 表示禁用（默认：0） |
| `--tpu-chip-type` | — | `v6e` | 用于 XLA 编译的目标 TPU 芯片型号（默认：v6e） |
| `--xla-cache-dir` | — | `""` | 持久化 XLA 编译缓存目录 |
| `--tpu-profile-dir` | — | — | TPU XProf 性能剖析输出目录 |
| `--tpu-profile-steps` | — | `""` | 逗号分隔的从 1 开始的 TPU 追踪步数或闭区间（默认：all） |
| `--site-config` | — | — | 本地站点配置 JSON 路径（运行时/缓存根目录） |
| `--output` | — | — | 检查点、指标与审计溯源输出目录 |
| `--run-name` | — | — | 实验追踪器显示的可读运行名称 |
| `--resume` | — | `auto` | 断点续训策略：auto、never 或指定检查点路径（默认：auto） |
| `--save-every` | — | `10` | 检查点保存间隔步数（默认：10） |
| `--save-checkpoints / --no-save-checkpoints` | — | `True` | 将步级检查点持久化到磁盘（默认：True） |
| `--eval-every` | — | `10` | 验证集评测间隔步数（默认：10） |
| `--log-every` | — | `1` | 指标日志记录间隔步数（默认：1） |
| `--telemetry-every` | — | `0` | 内部健康遥测采样间隔；0 表示关闭（默认：0） |
| `--telemetry-profile` | `core`, `full` | `core` | 内部遥测采集细粒度档案（默认：core） |
| `--max-wall-hours` | — | — | 用于平滑抢占暂停的软运行时长上限（小时） |
| `--trackers` | — | — | 逗号分隔的实验追踪后端 |
| `--tracker-project` | — | `tinyarch-lab` | 实验追踪器项目名（默认：tinyarch-lab） |
| `--wandb-mode` | `disabled`, `offline`, `online` | — | Weights & Biases 同步模式 |
| `--swanlab-mode` | `disabled`, `local`, `offline`, `cloud` | — | SwanLab 追踪模式 |

</details>

<details id="cmd-transfer-diag">
<summary><code>tinyarch-lab transfer-diag</code> — 展开全部 3 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--input` | — | — | 包含跨尺度源/目标得分的 JSON 文件路径 |
| `--min-spearman` | — | `0.7` | 最小 Spearman 等级相关系数阈值 |
| `--higher-is-better` | — | `False` | 按指标值从高到低排序 |

</details>

<details id="cmd-universal-fit">
<summary><code>tinyarch-lab universal-fit</code> — 展开全部 4 项参数与选项</summary>

| 参数 / 选项 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--input` | — | — | 输入的缩放律轨迹 JSON 文件路径 |
| `--demo` | — | `False` | 运行内置合成缩放律族演示 |
| `--schedule` | — | `cosine` | 轨迹拟合假定的学习率衰减调度 |
| `--horizon-rule` | `wd_only`, `sqrt_t`, `completep` | `wd_only` | 配套训练时程的 LR/WD 缩放规则 |

</details>
