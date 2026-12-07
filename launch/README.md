# Distributed Training Launchers (`launch/`)

Shell, Accelerate, and Slurm entry points wired directly to `python3 -m tinyarch_lab train`.

- `train_ddp.sh`: Multi-GPU DDP training via `torchrun` (`--backend ddp`, supports `--resume auto`).
- `train_fsdp2.sh`: PyTorch FSDP2 sharded training (`--backend fsdp2`).
- `accelerate.yaml`: Multi-GPU / multi-node Accelerate config template.
- `slurm.sbatch`: Slurm cluster `srun` + `launch/train_fsdp2.sh` (`torchrun`) job script.
- `watchdog.sh`: Automatic segment-restart wrapper halting cleanly on completion (exit `0`), wall-budget pause (exit `3`), invalid arguments (exit `2`), and non-finite numerical failures (`FloatingPointError` / exit `4`), while restarting transient failures up to `MAX_RESTARTS`.
- `train_tpu.sh`: TPU / XLA SPMD launch helper wired to `--backend tpu_xla`.
- `scaling/`: Multi-node `T2-50B` & `T3` launchers (`node.sh`, `benchmark.sh`, `s3_sync.sh`) paired with `tinyarch-lab megatron-export`.

Always verify single-node cost admission (`python3 -m tinyarch_lab audit --preset ...`) and site storage paths (`site.example.json` → `site.local.json`) before submitting cluster jobs.
