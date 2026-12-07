---
title: 快速上手
description: 执行算力审计、分块/递归一致性校验、可断点续训运行、验证实验室与观测台数据导出。
---

## 1. 算力审计、Diff、Doctor 与一致性检查

```bash
python3 -m tinyarch_lab list
python3 -m tinyarch_lab audit --preset kda
python3 -m tinyarch_lab diff dense_gqa mla
python3 -m tinyarch_lab doctor --preset dense_gqa
python3 -m tinyarch_lab calibrate --preset moe_aux_free --anchor dense_gqa --tol 0.01
python3 -m tinyarch_lab parity --preset stable_gdn2
python3 -m tinyarch_lab new-method my_method --family others \
  --hook mixer --out-dir tinyarch_lab/methods --with-test
python3 -m tinyarch_lab plugins --audit
```

## 2. 确定性微基准、消融矩阵与验证实验室

```bash
# 45 项确定性 CPU 验证实验
python3 -m tinyarch_lab conjectures --all --fast
python3 -m tinyarch_lab conjectures --lab polar_express_vs_ns_and_psgd_shampoo

# 24 组受控消融实验
python3 -m tinyarch_lab ablate --suite residual_highways --fast

# T0 / T0-v2 微基准冒烟测试（110 个 IsoFLOP 候选；去掉 --fast 运行完整基准）
python3 -m tinyarch_lab bench --fast --out results/bench.json
```

## 3. 可断点续训训练、评估与生成

```bash
OMP_NUM_THREADS=1 python3 -m tinyarch_lab train \
  --preset dense_gqa --backend cpu --width 32 --seq-len 32 --steps 60 \
  --output runs/example

python3 -m tinyarch_lab eval --checkpoint runs/example/checkpoints/step-60 --probes
python3 -m tinyarch_lab generate --checkpoint runs/example/checkpoints/step-60 \
  --tokens 1,2,3 --max-new-tokens 16
```

多卡训练启动示例：

```bash
NPROC_PER_NODE=2 bash launch/train_ddp.sh --preset dense_gqa --output runs/ddp
NPROC_PER_NODE=2 bash launch/train_fsdp2.sh --preset dense_gqa --output runs/fsdp
bash launch/watchdog.sh --preset dense_gqa --output runs/restartable
```

## 4. 分析系统边界与垂直赛道

```bash
python3 -m tinyarch_lab roofline --hw h100_sxm --arch mla --seq-len 32768
python3 -m tinyarch_lab parallelism --n-gpus 64 --params-total 671 \
  --params-active 37 --ep 8
python3 -m tinyarch_lab mup-check --preset dense_gqa
python3 -m tinyarch_lab universal-fit --demo --schedule cosine \
  --horizon-rule sqrt_t
python3 -m tinyarch_lab throughput --preset dense_gqa --batch-size 1 \
  --seq-len 8 --steps 1 --no-backward
python3 -m tinyarch_lab check-speedups --preset dense_gqa --mode exact
python3 -m tinyarch_lab megatron-export --preset t3_moe_relu2 --tp 2 --ep 8
python3 -m tinyarch_lab dlm-demo --fast
python3 -m tinyarch_lab rl-demo --algorithm grpo
python3 -m tinyarch_lab gym-demo
```

## 5. 合规检查与观测台导出

```bash
python3 -m tinyarch_lab check-public
python3 -m tinyarch_lab export-run --check
python3 -m tinyarch_lab export-site --out-dir website/src/data
```
