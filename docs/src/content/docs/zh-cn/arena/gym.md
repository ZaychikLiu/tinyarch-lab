---
title: 签名研究 Gym
description: 面向 Agent 的 MCP/HTTP 隔离实验台、插件安全加载、SQLite 账本与 HMAC 验签。
---

`tinyarch_lab/gym/` 向研究 Agent 暴露本地 JSON-RPC / MCP 与 HTTP 服务（`GymController`），在隔离环境内完成预设查询、算力核验、FLOPs 校准、受限训练试验与签名回执生成。

## 工具接口

| 工具名称 | 职责 |
|---|---|
| `list_methods` | 枚举内置预设与通过 `TINYARCH_LAB_METHOD_PATHS` 发现的插件 |
| `audit_candidate` | 运行失败即阻断的 `FakeTensorMode` FLOPs 核算 |
| `calibrate_candidate` | 将 FFN/MoE 宽度相对 `dense_gqa` 校准至 `<= 1%` 误差内（覆盖全部受支持优化器） |
| `submit_candidate_run` | 预留 FLOPs 预算、校验配置与可选隔离插件包（确定性子进程沙盒训练 + `dev_bpb` 检查）、签发回执并结算账本 |
| `get_budget` | 查询 `total_flops`、`reserved_flops`、`spent_flops`、`available_flops` 与剩余运行次数 |
| `list_runs` | 按状态与数量上限列出已记录的候选运行 |
| `compare_against_noise_floor` | 按可配置 z-阈值将候选分数与基线噪声底限进行对比 |
| `verify_evidence` | 通过 HMAC-SHA256 校验 `tinyarch-lab-gym-evidence-v1` 凭据完整性 |

```bash
python3 -m tinyarch_lab gym-demo
```

## 容器隔离与内核能力

`tinyarch_lab/gym/isolation.py` 提供 `probe_isolation_capabilities()`（探查 Linux Landlock ABI、`bwrap` 与 Docker 可用性且绝不静默降级）、`build_docker_command()` 与 `validate_gpu_resources()`：

- `subprocess_rlimit`：面向受信任本地代码的跨平台 CPU/文件/FD 上限隔离（Linux 含 `RLIMIT_AS`）。
- `bwrap`：Linux Bubblewrap 非特权命名空间与只读运行时挂载隔离。
- `docker`：基于 `tinyarch_lab/gym/Dockerfile` 构建的非 root 加固容器（`--network=none`、`--read-only`、`--cap-drop=ALL`、`--security-opt=no-new-privileges:true`、`--user 65532:65532`），并在 `tinyarch_lab/gym/examples/` 提供会话模板与多卡资源清单。

```bash
docker build -f tinyarch_lab/gym/Dockerfile --target worker -t tinyarch-lab-gym-worker:local .
docker build -f tinyarch_lab/gym/Dockerfile --target verifier -t tinyarch-lab-gym-verifier:local .
```

Gym 试验是有预算上限的本地验证。签名凭据用于验证已记录证据的完整性，不能据此认定 T3 已完成或取得了加速器实测性能。
