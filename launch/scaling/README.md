# Multi-Node Scaling Launchers (`launch/scaling/`)

Operational scripts for `T2-50B` (`configs/scaling/t2_50b.json`) and `T3` (`10^20` FLOPs, `configs/scaling/t3.json`) runs:

- `node.sh` — Per-node `torchrun` launcher (`NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`, `GPUS_PER_NODE`) configured for `--backend fsdp2`, `--speedups exact`, and `--mode formal`.
- `benchmark.sh` — Short `--steps 5 --mode research` micro-batch throughput sweep across candidate batch sizes before committing full cluster budgets.
- `s3_sync.sh` — Atomic checkpoint and ledger mirror supporting `aws s3 sync`, `gcloud storage rsync`, or `rclone copy` via `TINYARCH_LAB_RUN_DIR` and `TINYARCH_LAB_REMOTE_URI`.
- `python3 -m tinyarch_lab megatron-export --preset t3_moe_relu2 --tp 2 --ep 8` — Emits a validated `TransformerConfig` + `pretrain_gpt.py` CLI recipe when mapping compatible architectures onto Megatron-Core.
