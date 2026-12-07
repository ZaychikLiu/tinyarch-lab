---
title: 安装与环境配置
description: 在 CPU 开发机、GPU DDP/FSDP2、TPU XLA 及 Web 交互式实验台环境中安装 TinyArch Lab。
---

TinyArch Lab 0.1.0 支持 **Python 3.10–3.13** 与 **PyTorch >= 2.5**，前端实验台与文档站点构建需要 **Node.js 22.13+**。

## 基础 CPU 安装

```bash
git clone https://github.com/ZaychikLiu/tinyarch-lab.git
cd tinyarch-lab
# 在 Linux 上可先安装 CPU 版 PyTorch wheel，避免拉取数 GB 的 CUDA 依赖：
# pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0"
pip install -e ".[dev]"
```

安装完成后运行自检：

```bash
python3 -m pytest -q
python3 -m tinyarch_lab list
python3 -m tinyarch_lab plugins --audit
```

## 可选依赖分组

| 分组 | 用途 |
|---|---|
| `.[gpu]` | PyTorch CUDA（`>=2.6.0`）与 `triton>=3.0`（Linux）内核兼容扩展 |
| `.[distributed]` | `torch>=2.6.0` 与 `accelerate>=1.0` 多节点启动支持 |
| `.[tpu]` | `torch-xla>=2.6` SPMD 控制器（Linux / Cloud TPU） |
| `.[data]` | `pyarrow`、`datasets`、`tiktoken` 与 `transformers` 语料分片读写支持 |
| `.[interop]` | `safetensors>=0.4.3` 与 `transformers>=4.40`，用于 `save_pretrained` 与 `lm-evaluation-harness` 评测衔接 |
| `.[tracking]` | `wandb`、`swanlab` 与 `tensorboard` 实验记录集成 |
| `.[dev]` | 本地验证与打包工具链（`pytest`、`pytest-xdist`、`pytest-cov`、`ruff`、`mypy`、`build`、`twine`、`safetensors`） |

## 站点路径配置（`site.local.json`）

复制 `site.example.json` 为 `site.local.json`（已被 `.gitignore` 忽略），即可将本地存储与缓存目录置于 git 追踪之外：

```bash
cp site.example.json site.local.json
```

优先级为：**CLI 参数 > `--site-config` > `TINYARCH_LAB_*` 环境变量 > 默认值**，并在后端初始化前自动重定向模型缓存、编译缓存与 `TMPDIR`。

## 前端与文档站构建

```bash
cd website && npm ci && npm test && npm run typecheck && npm run build
cd ../docs && npm ci && npm run build
```
