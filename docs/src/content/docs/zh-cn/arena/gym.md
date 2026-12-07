---
title: 签名研究竞技场与 Gym
description: 面向 Agent 的 MCP/HTTP 隔离实验台、多后端执行档位（CPU/GPU/TPU）、轨迹回放、SQLite 账本与 HMAC 验签。
---

`tinyarch_lab/gym/` 向研究 Agent（如 `Claude Code`、`Codex CLI`、`OpenAI-compatible` 客户端或自定义 Python 脚本）暴露本地 JSON-RPC / MCP 与 HTTP 服务（`GymController`），支持探索设计空间、iso-FLOP 报价、隔离沙箱或真机 GPU/TPU 训练、多轮轨迹记录与可验签提交。

## 工具接口（共 `18` 项 MCP / HTTP 工具）

| 工具名称 | 职责 |
|---|---|
| `describe_space` | 查看协议指纹、执行档位（`micro_synthetic`、`local_shards`、`gpu_host`、`tpu_xla_host`）与流程规范 |
| `get_resources` | 探查沙箱隔离能力、并发槽位与已校验的 GPU/TPU 资源清单 |
| `read_reference` | 读取白名单保护的任务指令（`instruction`）、`task`、`protocol`、`presets` 或 `preset:<name>` |
| `quote_experiment` | 按目标档位相对 `dense_gqa` 校准宽度（`<= 1%`）并返回精确整数 FLOPs 报价，不扣减预算 |
| `run_experiment` | 以幂等键（`idempotency_key`）预留预算并运行沙箱或真机试验，评估开发集 `dev_bpb`、签名并记录轨迹 |
| `get_job` / `get_result` | 轮询任务状态并读取完成后指标与 HMAC-SHA256 签名收据 |
| `cancel_job` | 终止排队中或运行中的试验进程并按保守原则结算算力预算 |
| `finalize` / `get_submission` | 冻结优胜 `job_id`、噪声检验与 `L0–L3` 披露信息，生成签名提交包、条目卡与轨迹回放 JSON |
| `list_methods` | 枚举内置预设与通过 `TINYARCH_LAB_METHOD_PATHS` 发现的插件 |
| `audit_candidate` | 运行失败即阻断的 `FakeTensorMode` FLOPs 核算 |
| `calibrate_candidate` | 将 FFN/MoE 宽度相对 `dense_gqa` 校准至 `<= 1%` 误差内 |
| `submit_candidate_run` | 兼容旧版的 1–8 步 CPU 沙箱直接提交与 `BudgetLedger` 即时结算 |
| `get_budget` / `list_runs` | 查询 `BudgetLedger` 剩余配额与已记录实验列表 |
| `compare_against_noise_floor` | 按可配置 z-阈值将候选分数与基线噪声底限进行对比 |
| `verify_evidence` | 通过 HMAC-SHA256 校验 `tinyarch-lab-gym-evidence-v1` 或 `tinyarch-lab-arena-submission-v1` 凭据 |

```bash
# 使用零密钥参考 Agent 运行完整端到端试验闭环
python3 -m tinyarch_lab gym-trial \
  --config tinyarch_lab/gym/examples/openai_compatible.toml \
  --agent-cmd "python3 tinyarch_lab/gym/examples/run_reference_agent.py"

# 离线核验导出的竞技场轨迹回放或提交包
python3 -m tinyarch_lab gym-verify-submission results/arena/trajectories/tpu_v5p_fineweb_arena_v1.json
```

## 多后端执行与容器隔离

`tinyarch_lab/gym/isolation.py` 提供 `probe_isolation_capabilities()`、`build_docker_command()`、`validate_gpu_resources()` 与 `validate_tpu_resources()`，不跨隔离等级静默降级：

- `subprocess_rlimit`：面向受信任本地代码的跨平台 CPU/文件/FD 上限隔离（Linux 含 `RLIMIT_AS`）。
- `bwrap`：Linux Bubblewrap 非特权命名空间与只读运行时挂载隔离。
- `docker`：基于 `tinyarch_lab/gym/Dockerfile` 构建的非 root 加固容器（`--network=none`、`--read-only`、`--cap-drop=ALL`）。
- `gpu_host` 与 `tpu_xla_host`：配合 `tinyarch_lab/gym/examples/resources.gpu.json` 与 `resources.tpu.json`，在真实分片语料上调度单机多卡 CUDA 或 PyTorch/XLA GSPMD 训练。

签名回执与轨迹回放用于核验算力契约、实验真实性与公开卫生规范，具体性能结论严格限定于所披露的数据集、训练步数与硬件档位。
