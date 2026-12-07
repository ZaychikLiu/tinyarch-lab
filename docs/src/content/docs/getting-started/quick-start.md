---
title: Quick Start
description: Audit costs, check chunk/recurrent parity, run resumable training, inspect verification labs, and export the Observatory.
---

## 1. Cost Audits, Diff, Doctor & Parity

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

## 2. Deterministic Micro Benchmarks, Ablations & Labs

```bash
# 45 CPU-verifiable hypothesis labs
python3 -m tinyarch_lab conjectures --all --fast
python3 -m tinyarch_lab conjectures --lab polar_express_vs_ns_and_psgd_shampoo

# 24 single-axis & factorial controlled ablation suites
python3 -m tinyarch_lab ablate --suite residual_highways --fast

# Smoke T0 / T0-v2 sweep (110 IsoFLOP candidates; omit --fast for full runs)
python3 -m tinyarch_lab bench --fast --out results/bench.json
```

## 3. Resumable Training, Evaluation & Generation

```bash
OMP_NUM_THREADS=1 python3 -m tinyarch_lab train \
  --preset dense_gqa --backend cpu --width 32 --seq-len 32 --steps 60 \
  --output runs/example

python3 -m tinyarch_lab eval --checkpoint runs/example/checkpoints/step-60 --probes
python3 -m tinyarch_lab generate --checkpoint runs/example/checkpoints/step-60 \
  --tokens 1,2,3 --max-new-tokens 16
```

For multi-GPU runs:

```bash
NPROC_PER_NODE=2 bash launch/train_ddp.sh --preset dense_gqa --output runs/ddp
NPROC_PER_NODE=2 bash launch/train_fsdp2.sh --preset dense_gqa --output runs/fsdp
bash launch/watchdog.sh --preset dense_gqa --output runs/restartable
```

## 4. Analytical Systems & Scaling Tools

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

## 5. Verify Hygiene & Export Observatory

```bash
python3 -m tinyarch_lab check-public
python3 -m tinyarch_lab export-run --check
python3 -m tinyarch_lab export-site --out-dir website/src/data
```
