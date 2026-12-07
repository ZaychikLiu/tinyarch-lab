"""Regenerate synchronized Starlight docs, SVG result charts, and README summary blocks.

python3 docs/scripts/generate.py           # write generated files & sync READMEs
python3 docs/scripts/generate.py --check   # exit 1 if anything is out of date or EN/ZH parity drifts
"""

from __future__ import annotations

import argparse
import ast
import html
import json
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/src/data"
DOCS = ROOT / "docs/src/content/docs"
ASSETS = ROOT / "docs/public/charts"
OBSERVATORY_URL = "https://zaychikliu.github.io/tinyarch-lab/"
SITE = OBSERVATORY_URL
DOCS_SITE = "https://zaychikliu.github.io/tinyarch-lab/docs/"

FAMILY_ORDER = [
    "baseline",
    "linear",
    "kv_friendly",
    "sparse",
    "hybrid",
    "moe",
    "looped",
    "residual",
    "memory",
    "others",
]

FAMILY_TITLES = {
    "baseline": ("Baseline", "稠密基线", "#1C5B9E"),
    "linear": ("Linear / SSM", "线性 / 状态空间", "#157056"),
    "kv_friendly": ("KV-Friendly", "KV 高效", "#0E6B7B"),
    "sparse": ("Sparse", "稀疏注意力", "#6448B5"),
    "hybrid": ("Hybrid", "混合架构", "#9A4523"),
    "moe": ("MoE", "混合专家", "#A12E6C"),
    "looped": ("Looped", "循环深度", "#8E4B0C"),
    "residual": ("Residual", "残差通道", "#5A4A42"),
    "memory": ("Memory", "外部记忆", "#9E3149"),
    "others": ("Modifiers & PE", "位置与修饰算子", "#4F6314"),
}

FAMILY_DARK_COLORS = {
    "baseline": "#69B1F8",
    "linear": "#4CD4AA",
    "kv_friendly": "#4BCBE0",
    "sparse": "#AD95FA",
    "hybrid": "#F3946C",
    "moe": "#EB85BC",
    "looped": "#E8A94E",
    "residual": "#C5B0A4",
    "memory": "#E97C93",
    "others": "#A9CE55",
}


SUITE_ZH_DESCRIPTIONS = {
    "short_conv_placement": "在同一 GDN 骨架上仅改变短卷积位置或算子（Q/K/V/输出投影与动态门控）。",
    "hybrid_ratio": "固定 8 层全使用 NoPE，使 7:1 混合比例精确落地。",
    "attention_modifiers": "每次仅加入单一注意力修饰包；Smear+Backout 作为联合包测试。",
    "residual_highways": "固定稠密骨架与归一化，对比不同深度残差通道机制。",
    "attnres_2x2x2_factorial": "8 个析因单元与 12 条单因子边；相对锚点差值不等同于主效应因果。",
    "moe_balancing": "固定专家容量；在 Aux-Loss 基线上切换无辅助损失与共享专家池。",
    "loop_depth_triple_aligned": "固定 4 物理层参数预算，沿等效深度 R 与三重对齐维度扫描循环策略。",
    "optimizer_comparison": "固定 Dense GQA 骨架，在等预算下对照核心矩阵与一阶优化器。",
    "linear_families_isoflop": "在等 FLOPs 约束下横向比较主要线性注意力与状态空间家族。",
    "sparse_and_kv_families": "在等算力约束下横向比较稀疏注意力、MLA（统一 NoPE 与关闭 QK-Norm 骨架）与跨层 KV 共享机制。",
    "looped_moe_design_space": "探索循环深度与混合专家正交组合的设计空间及三重对齐边界。",
    "loop_moe_2x2_factorial": "循环步数、MoE 路由共享与激活参数的 2x2 析因对照。",
    "residual_highways_x_looped_moe": "在循环 MoE 骨架上交叉测试残差通道机制。",
    "cross_axis_hybrid_and_memory_loop_moe": "跨轴测试混合层比例、外部记忆与循环 MoE 的协同与干扰效应。",
    "moe_residual_240tpp": "在 T0-v2 微尺度与等 MoE 算力下对比 Grug MoE 骨架上的 PreNorm、HC、mHC、SimpleHC 与 iHC 残差通道（高 Token 比例 240 TPP 目标位于 T2/T3 集群）。",
    "canon_shortconv_ablation": "对照位置化 Canon ABCD 卷积与短卷积（包括输出投影卷积及动态门控）对线性/注意力的收益。",
    "pe_longctx_ablation": "在共享 GQA + QK-Norm 骨架下对比 RoPE、NoPE、Partial-RoPE、YaRN、FoPE、ALiBi、DRoPE、Half-Trunc-RoPE 与 PoPE 的 2 倍上下文长度外推表现。",
    "norm_ffn_ablation": "在等 FLOPs 约束下对比 RMSNorm、LayerNorm、Zero-Centered RMSNorm、DyT、Derf、Param-Free RMSNorm 与 SwiGLU、ReLU²、SiTU-GLU、PowLU、ConvSwiGLU 等归一化与前馈组合。",
    "precision_kv_quant_ablation": "对照 FP32、FP8、MXFP8、MXFP4+RHT、NVFP4 与因果 KV 量化对输出失真、饱和率及困惑度的影响。",
    "optimizer_pion_horizon_ablation": "在等步数与不同训练时程下对比 Pion 保谱正交优化器与 MuonH、Muon 及 AdamW 的收敛与权重范数轨迹。",
    "looped_r4_and_looptitan_ablation": "固定微型稀疏专家骨架，以单次前向为对照，测试 PRC 重复两次或四次、嵌入注入和各层独立的 Block-AttnRes 查询。",
    "molt_alf_and_loop_branching_ablation": "固定两次循环，对比 MoLT-R、MoLT-KV、U-MoLT 的跨循环注意力读出、多分支末端混合、滑窗 LoopRes 与 ALF。",
    "loom_olmicro_and_sparse_frontier_ablation": "在同一 NoPE 骨架上比较 QKV 分离的 Block-AttnRes、Loomformer 超连接、线性深度记忆、时序残差、EFLA、Ellipsoid GDN-2、M2RNN、HLA-2 与 Cumulant Sparse。",
    "air_muonc_and_relu2_geometry_ablation": "在等 FLOPs 下比较 AIR、无调度衰减、MuonC、StiefelMuon、Toner、Muon-SODA、KL-PSGD、FeatureNewtonMuon、ConicLifting、SpectralSphere 与 RowSpectralMuon 的优化器和学习率策略。",
    "horizon_tpp_and_repeat_ablation": "对比 1×、2×、4× 训练时程下 wd_only、sqrt_t 与 completep 缩放规则及多轮数据重复的收敛影响。",
    "linear_state_size_and_norm_ablation": "在等状态空间下对比 GDN/KDA 头数与头维拆分、值向量扩展及线性 QK/输出归一化策略。",
    "hybrid_ratio_and_placement_ablation": "在 12 层骨架上对比 5:1、4:1 与 3:1 混合比例、GQA/MLA/DSA 全局层、位置编码拆分及 SSSL/LSSS/LSSL 滑窗调度。",
    "sparse_indexer_and_budget_ablation": "对比 DSA 索引器激活函数与头数、IndexCache 共享、梯度分离，以及 DOSA、CAT-Attn、InfLLM-v2 与 Twilight 剪枝预算。",
    "loop_structure_and_optimizer_ablation": "在严格三重对齐下拆解 Prelude/Core/Coda 分割、输入注入、末端 KV 共享、块粗化、PreNorm/LOOM 路由及 LoopTitan 优化器配对。",
    "depth_scaling_and_residual_ablation": "交叉对比 4 层/8 层深度扩展与 PreNorm、PeriNorm、Post-LN Revival、DeepNorm、mHC/iHC、Block-AttnRes 及单因子注意力修饰。",
}

SUITE_DISPLAY_TITLES = {
    "short_conv_placement": ("Short-Conv Placement & Gating", "短卷积位置与门控消融"),
    "hybrid_ratio": ("Hybrid Layer Ratio (NoPE 8L)", "混合层比例（8 层全 NoPE）"),
    "attention_modifiers": ("Attention Modifiers", "注意力修饰算子"),
    "residual_highways": ("Residual Highways", "深度残差通道"),
    "attnres_2x2x2_factorial": ("AttnRes 2×2×2 Factorial", "AttnRes 2×2×2 析因对照"),
    "moe_balancing": ("MoE Load Balancing", "MoE 负载均衡策略"),
    "loop_depth_triple_aligned": ("Loop Depth (Triple-Aligned)", "循环深度与三重对齐"),
    "optimizer_comparison": ("Optimizer Comparison", "优化器等预算对照"),
    "linear_families_isoflop": ("Linear & SSM Families", "线性与状态空间家族"),
    "sparse_and_kv_families": ("Sparse, MLA & KV-Sharing", "稀疏、MLA 与 KV 共享"),
    "loop_moe_2x2_factorial": ("Loop × MoE 2×2 Factorial", "循环 × MoE 2×2 析因"),
    "looped_moe_design_space": ("Looped MoE Design Space", "循环 MoE 设计空间"),
    "residual_highways_x_looped_moe": ("Residual Highways × Looped MoE", "残差通道 × 循环 MoE"),
    "cross_axis_hybrid_and_memory_loop_moe": ("Cross-Axis Hybrid & Memory × Loop MoE", "跨轴混合与记忆 × 循环 MoE"),
    "moe_residual_240tpp": ("MoE Residuals (Grug 240 TPP)", "MoE 残差通道（Grug 240 TPP）"),
    "canon_shortconv_ablation": ("Canon ABCD & Short-Conv", "Canon ABCD 与短卷积"),
    "pe_longctx_ablation": ("Positional Encoding & 2× Context", "位置编码与 2 倍长上下文外推"),
    "norm_ffn_ablation": ("Normalization & FFN Variants", "归一化与前馈网络变体"),
    "precision_kv_quant_ablation": ("Precision & Causal KV Quantization", "数值精度与因果 KV 量化"),
    "optimizer_pion_horizon_ablation": ("Pion, MuonH & Horizon Scaling", "Pion、MuonH 与训练时程缩放"),
    "looped_r4_and_looptitan_ablation": ("Looped R=4 & LoopTitan", "四次循环 R=4 与 LoopTitan"),
    "molt_alf_and_loop_branching_ablation": ("MoLT, ALF & Loop Branching", "MoLT、ALF 与循环分支"),
    "loom_olmicro_and_sparse_frontier_ablation": ("Loomformer, EFLA & Sparse Frontier", "Loomformer、EFLA 与稀疏前沿"),
    "air_muonc_and_relu2_geometry_ablation": ("AIR, MuonC & Spectral Geometry", "AIR、MuonC 与谱几何优化器"),
    "horizon_tpp_and_repeat_ablation": ("Horizon TPP & Multi-Epoch Repeat", "训练时程 TPP 与多轮数据重复"),
    "linear_state_size_and_norm_ablation": ("Linear State Size & Normalization", "线性状态几何与内部归一化"),
    "hybrid_ratio_and_placement_ablation": ("Hybrid Ratio, Placement & SWA", "混合层比例、位置编码拆分与滑窗"),
    "sparse_indexer_and_budget_ablation": ("Sparse Indexer & Pruning Budgets", "稀疏索引器设计与剪枝预算"),
    "loop_structure_and_optimizer_ablation": (
        "Loop Structure & LoopTitan Optimizer",
        "循环结构、路由归一化与 LoopTitan",
    ),
    "depth_scaling_and_residual_ablation": ("Depth Scaling, Residuals & Modifiers", "深度扩展、残差通道与修饰算子"),
}

VERDICT_ZH = {
    "verified": "已验证",
    "falsified": "已否证",
    "mechanism_demonstrated": "已演示机制",
    "mixed": "结果分化",
    "inconclusive": "尚无定论",
    "refuted": "已证伪",
}

LAB_CATEGORY_ZH = {
    "causality": "因果隔离",
    "compute": "算力核算",
    "depth": "循环与深度",
    "diagnostics": "诊断遥测",
    "diffusion": "扩散语言模型",
    "hybrid": "混合架构",
    "kv_friendly": "KV 高效",
    "memory": "记忆与卷积",
    "numerics": "数值稳定性",
    "optimizer": "优化器",
    "oracles": "参考基准校验",
    "position": "位置编码",
    "precision": "精度与量化",
    "representation": "表示与对齐",
    "rl": "强化学习",
    "routing": "路由机制",
    "scaling": "规模扩展",
    "tokenization": "分词审计",
}


def observatory_link(*, zh: bool, hash_fragment: str = "") -> str:
    return f"{OBSERVATORY_URL}?lang=zh{hash_fragment}" if zh else f"{OBSERVATORY_URL}{hash_fragment}"


def load_json(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def clean_cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def zoo_page(atlas: dict, *, zh: bool) -> str:
    presets = atlas["presets"]
    by_family: dict[str, list[dict]] = {f: [] for f in FAMILY_ORDER}
    for p in presets:
        by_family.setdefault(p["family"], []).append(p)

    sections: list[str] = []
    for fam in FAMILY_ORDER:
        items = sorted(by_family.get(fam, []), key=lambda x: x["name"])
        if not items:
            continue
        en_name, zh_name, _ = FAMILY_TITLES.get(fam, (fam.replace("_", " ").title(), fam, "#525B68"))
        heading = f"{zh_name} (`{fam}`, {len(items)})" if zh else f"{en_name} (`{fam}`, {len(items)})"
        if zh:
            lines = [
                f"## {heading}\n",
                "| 预设 (`id`) | 层级 | 五个架构轴 (`mixer` / `pe` / `residual` / `norm` / `ffn`) | 循环模式 | 关键机制 | arXiv |",
                "|---|---|---|---|---|---|",
            ]
        else:
            lines = [
                f"## {heading}\n",
                "| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `norm` / `ffn`) | Loop Mode | Key Mechanism | arXiv |",
                "|---|---|---|---|---|---|",
            ]
        for p in items:
            cs = p["config_summary"]
            tier = clean_cell(p.get("tier") or "study")
            axes = (
                f"`{cs['mixer']}` / `{cs['pe']}` / `{cs['residual']}` / `{cs.get('norm') or 'rmsnorm'}` / `{cs['ffn']}`"
            )
            raw_id = str(p["arxiv_id"]).removeprefix("arXiv:").strip() if p.get("arxiv_id") else ""
            ref = f"[arXiv:{raw_id}](https://arxiv.org/abs/{raw_id})" if raw_id else "—"
            preset_url = observatory_link(zh=zh, hash_fragment=f"#atlas?preset={p['name']}")
            lines.append(
                f"| [`{p['name']}`]({preset_url}) ({clean_cell(p['title'])}) | `{tier}` | {axes} | `{cs['loop_mode']}` | {clean_cell(p['tagline'])} | {ref} |"
            )
        sections.append("\n".join(lines))

    if zh:
        header = f"""---
title: 模型预设目录（{len(presets)} 个架构）
description: 按 {len(by_family)} 大家族分类的 {len(presets)} 个规范五轴架构预设清单。
---

本页由 `website/src/data/research_atlas.json` 自动生成，覆盖全部 **{len(by_family)} 个架构家族、{len(presets)} 个规范预设**。在[交互式图谱]({observatory_link(zh=True, hash_fragment="#atlas")})可按家族筛选、预览架构图或载入五轴设计器。

:::note[注意]
层级标签（`flagship`、`reference`、`study`、`archive`）、五轴配置标识符与机制摘要保留规范英文原文，以便与 CLI 参数及交互图谱精确对齐。
:::

"""
    else:
        header = f"""---
title: Model Zoo ({len(presets)} Presets)
description: Complete catalog of {len(presets)} five-axis architecture presets across {len(by_family)} families.
---

Auto-generated from `website/src/data/research_atlas.json`, covering all **{len(by_family)} architecture families and {len(presets)} canonical presets**. Inspect diagrams, cost audits, and side-by-side curves in the [Interactive Atlas]({SITE}#atlas).

"""
    return header + "\n\n".join(sections) + "\n"


def run_settings(bench: dict, *, zh: bool) -> str:
    isoflop = bench["isoflop"]
    steps = ", ".join(str(n) for n in sorted({r["steps"] for r in isoflop["results"]}))
    seeds = ", ".join(map(str, isoflop["crn_seeds"]))
    return f"{steps} 步，配对种子 {seeds}" if zh else f"{steps} steps, paired seeds {seeds}"


def leaderboard_page(bench: dict, atlas: dict, *, zh: bool) -> str:
    runs = sorted(bench["isoflop"]["results"], key=lambda r: (r["val_bpb"], r["preset"]))
    preset_family = {p["name"]: p["family"] for p in atlas["presets"]}
    base = next(r for r in runs if r["preset"] == "dense_gqa")
    has_fairness = any(isinstance(r.get("fairness"), dict) for r in runs)

    if zh:
        cols = "| 排名 | 预设 | 家族 | Val BPB ↓ | Δ BPB | MQAR 召回 ↑ | 归纳 ↑ | 激活参数 | 状态/KV/tok | 算力误差 |"
        sep = "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"
        if has_fairness:
            cols += " 公平准入 |"
            sep += "---|"
        rows = [cols, sep]
    else:
        cols = "| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ | Active Params | State/KV/tok | FLOPs Err |"
        sep = "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"
        if has_fairness:
            cols += " Fairness |"
            sep += "---|"
        rows = [cols, sep]
    for rank, r in enumerate(runs, 1):
        fam = preset_family.get(r["preset"], "others")
        d_bpb = r["val_bpb"] - base["val_bpb"]
        state_str = f"{int(r['kv_or_state_bytes_per_token'])} B/tok · {int(r['fixed_state_bytes'])} B"
        run_url = observatory_link(zh=zh, hash_fragment=f"#results?run={r['preset']}")
        row = (
            f"| {rank} | [`{r['preset']}`]({run_url}) | `{fam}` | {r['val_bpb']:.3f} | {d_bpb:+.3f} | "
            f"{100 * r['mqar_acc']:.1f}% | {100 * r['induction_acc']:.1f}% | "
            f"{int(r['params_active']):,} | {state_str} | {100 * r['rel_flops_err']:.2f}% |"
        )
        if has_fairness:
            f_verdict = clean_cell((r.get("fairness") or {}).get("badge", "—"))
            row += f" `{f_verdict}` |"
        rows.append(row)

    if zh:
        return f"""---
title: T0-v2 IsoFLOP 参考运行汇总（{len(runs)} 条运行）
description: 同构计算预算、统一数据与双指标（Val BPB + MQAR）的 T0-v2 微型基准参考运行结果。
---

:::note
以下全部运行属于 **T0-v2 Micro-CPU Reference（{run_settings(bench, zh=True)}，合成序列，非大规模 GPU 50B 训练结果）**，仅用于在同一算力锚点下对比结构机制表现与数值稳定性。
:::

所有运行以 `dense_gqa` 为算力锚点（`{round(bench["isoflop"]["anchor_flops_per_token"]):,}` FLOPs/tok），预检误差均小于 1%、累计误差小于 2%，并同步报告三维度对齐参数。交互回放见[实验台基准结果页]({observatory_link(zh=True, hash_fragment="#leaderboard")})，完整 {len(runs)} 条运行矢量图见 [110 条完整 SVG 图表](/tinyarch-lab/docs/charts/isoflop-results-zh.svg)（[浅色版](/tinyarch-lab/docs/charts/isoflop-results-zh-light.svg) / [深色版](/tinyarch-lab/docs/charts/isoflop-results-zh-dark.svg)）。

<img class="theme-img-light" src="/tinyarch-lab/docs/charts/isoflop-top20-zh-light.svg" alt="T0-v2 IsoFLOP Top-20 与锚点基线对比（浅色主题）" />
<img class="theme-img-dark" src="/tinyarch-lab/docs/charts/isoflop-top20-zh-dark.svg" alt="T0-v2 IsoFLOP Top-20 与锚点基线对比（深色主题）" />

{chr(10).join(rows)}
"""
    return f"""---
title: T0-v2 IsoFLOP Reference Runs ({len(runs)} Runs)
description: Compute-matched T0-v2 Micro-CPU reference runs combining Val BPB, MQAR recall, induction, and triple alignment.
---

:::note
**Tier disclosure:** All runs below belong to the **T0-v2 Micro-CPU Reference suite ({run_settings(bench, zh=False)}, synthetic byte-token tasks)** and demonstrate protocol fairness and architectural mechanism behavior—not large-scale GPU pretraining.
:::

Every run is calibrated against `dense_gqa` (`{round(bench["isoflop"]["anchor_flops_per_token"]):,}` FLOPs/token, &lt; 1% preflight, &lt; 2% cumulative FLOPs error). See the [full {len(runs)}-run SVG chart](/tinyarch-lab/docs/charts/isoflop-results-en.svg) ([light](/tinyarch-lab/docs/charts/isoflop-results-en-light.svg) / [dark](/tinyarch-lab/docs/charts/isoflop-results-en-dark.svg)) and [interactive results & replay]({SITE}#leaderboard).

<img class="theme-img-light" src="/tinyarch-lab/docs/charts/isoflop-top20-en-light.svg" alt="T0-v2 IsoFLOP Top-20 and anchor comparison (light theme)" />
<img class="theme-img-dark" src="/tinyarch-lab/docs/charts/isoflop-top20-en-dark.svg" alt="T0-v2 IsoFLOP Top-20 and anchor comparison (dark theme)" />

{chr(10).join(rows)}
"""


def labs_page(bench: dict, *, zh: bool) -> str:
    raw = bench["conjectures"]["labs"]
    labs = list(raw.values()) if isinstance(raw, dict) else list(raw)

    if zh:
        rows = [
            "| 编号 | 分类 | 标题 | 结论 |",
            "|---|---|---|---|",
        ]
    else:
        rows = [
            "| ID | Category | Title | Verdict |",
            "|---|---|---|---|",
        ]
    for lab in labs:
        title_text = clean_cell(lab["zh_title"]) if zh else clean_cell(lab["title"])
        raw_cat = str(lab["category"])
        cat_text = clean_cell(LAB_CATEGORY_ZH.get(raw_cat, raw_cat)) if zh else f"`{clean_cell(raw_cat)}`"
        raw_verdict = str(lab["verdict"])
        verdict_text = clean_cell(VERDICT_ZH.get(raw_verdict, raw_verdict)) if zh else clean_cell(raw_verdict)
        lab_url = observatory_link(zh=zh, hash_fragment=f"#ablations?lab={lab['id']}")
        rows.append(f"| [`{lab['id']}`]({lab_url}) | {cat_text} | {title_text} | {verdict_text} |")

    if zh:
        return f"""---
title: 假设验证实验室（{len(labs)} 项）
description: 可由 CLI 单独触发并复现的 {len(labs)} 项控制变量验证实验。
---

所有实验均可在本地 CPU 秒级确定性复现（详见[交互实验室视图]({observatory_link(zh=True, hash_fragment="#ablations?sub=labs")})）：

```bash
python3 -m tinyarch_lab conjectures --all
python3 -m tinyarch_lab conjectures --lab <lab_id>   # 使用下表“编号”单独运行某一项实验室
```

{chr(10).join(rows)}
"""
    return f"""---
title: Verification Labs ({len(labs)} Labs)
description: Complete index of {len(labs)} deterministic hypothesis-testing labs runnable individually via CLI.
---

Run all {len(labs)} labs deterministically on CPU (or target any `ID` below with `--lab`), and inspect interactive visualizations in the [Workbench Ablations & Labs view]({SITE}#ablations?sub=labs):

```bash
python3 -m tinyarch_lab conjectures --all
python3 -m tinyarch_lab conjectures --lab <lab_id>   # run a single lab from the ID column
```

{chr(10).join(rows)}
"""


def ablations_page(bench: dict, *, zh: bool) -> str:
    raw = bench["ablations"]["suites"]
    suites = list(raw.values()) if isinstance(raw, dict) else list(raw)
    title = f"消融实验（{len(suites)} 组）" if zh else f"Ablation Suites ({len(suites)} Suites)"
    intro = (
        "本页直接读取导出的基准数据。合成任务用于机制验证；宽度校准属于需记录的干扰变量，不能据此推断规模训练排名。"
        if zh
        else "Generated directly from the benchmark export. Synthetic tasks probe mechanisms; width calibration is a recorded nuisance adjustment and does not establish rankings at scale."
    )
    sections = [f"---\ntitle: {title}\ndescription: {title}\n---\n\n{intro}\n"]
    for suite in suites:
        sid = suite["suite"]
        en_heading, zh_heading = SUITE_DISPLAY_TITLES.get(sid, (sid.replace("_", " ").title(), sid.replace("_", " ")))
        heading_text = zh_heading if zh else en_heading
        desc = (
            (suite.get("zh_description") or SUITE_ZH_DESCRIPTIONS.get(sid) or suite.get("description", sid))
            if zh
            else suite.get("description", sid)
        )
        rows = [
            f"## [{heading_text}]({observatory_link(zh=zh, hash_fragment=f'#ablations?suite={sid}')})\n",
            clean_cell(desc),
            "",
            f"`axis={suite['axis']}` · `anchor={suite['anchor_arm']}` · `comparison={suite['comparison_basis']}`",
            f"`steps={suite['steps']}` · `seed={suite['seed']}` · `preflight={suite['preflight_tolerance']:.1%}` · `cumulative={suite['cumulative_tolerance']:.1%}`",
            "",
            "| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |"
            if zh
            else "| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for row in suite["results"]:
            admitted_text = ("是" if row["admitted"] else "否") if zh else str(row["admitted"])
            rows.append(
                f"| `{clean_cell(row['arm'])}` | {row['val_bpb']:.4f} | {row['mqar_acc']:.2%} | {row['rel_flops_err']:.2%} | {row['cumulative_flops_err']:.2%} | {admitted_text} |"
            )
        sections.append("\n".join(rows))
    return "\n\n".join(sections) + "\n"


def playbook_page(atlas: dict, *, zh: bool) -> str:
    timeline = atlas["design_timeline"]
    rules = atlas["engineering_rules"]

    if zh:
        p_rows = ["| 阶段 | 原则 | 规范摘要 |", "|---:|---|---|"]
        for item in timeline:
            p_rows.append(f"| {item['stage']} | {clean_cell(item['zh_title'])} | {clean_cell(item['zh_rule'])} |")
        r_rows = ["| # | 领域 | 常见失效模式 | 工程验证规范 |", "|---:|---|---|---|"]
        for r in rules:
            r_rows.append(
                f"| {r['rank']} | {clean_cell(r['zh_domain'])} | "
                f"{clean_cell(r['zh_pitfall'])} | {clean_cell(r['zh_rule'])} |"
            )
        return f"""---
title: 工程规范与稳定训练手册（{len(rules)} 条规则）
description: 涵盖 7 项设计准则与 {len(rules)} 条可执行数值、系统与公平性规则。
---

## 7 项核心设计原则

{chr(10).join(p_rows)}

## {len(rules)} 条验证规则

{chr(10).join(r_rows)}
"""
    p_rows = ["| Stage | Principle | Summary Rule |", "|---:|---|---|"]
    for item in timeline:
        p_rows.append(f"| {item['stage']} | {clean_cell(item['title'])} | {clean_cell(item['rule'])} |")
    r_rows = ["| # | Domain | Failure Mode | Verification Rule |", "|---:|---|---|---|"]
    for r in rules:
        r_rows.append(
            f"| {r['rank']} | {clean_cell(r['domain'])} | {clean_cell(r['pitfall'])} | {clean_cell(r['rule'])} |"
        )
    return f"""---
title: Engineering Playbook ({len(rules)} Rules)
description: Seven core benchmark principles and {len(rules)} executable verification & stability rules.
---

## 7 Core Principles

{chr(10).join(p_rows)}

## {len(rules)} Verification Rules

{chr(10).join(r_rows)}
"""


def collect_live_counts(atlas: dict, bench: dict) -> dict[str, int]:
    """Gather synchronized live counts from JSON exports and torch-free registries."""
    core_names = {p["name"] for p in atlas.get("presets", ()) if isinstance(p, dict) and p.get("name")}
    core_presets = len(core_names)
    plugin_dirs = {p.parent.name for p in (ROOT / "tinyarch_lab" / "methods").glob("*/method.json")}
    plugins = len(plugin_dirs) or int(atlas.get("plugin_count") or 47)
    registered_presets = len(core_names | plugin_dirs) or core_presets
    optimizers_core = 41
    optimizers_total = 62
    try:
        root_str = str(ROOT)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from tinyarch_lab.optim.registry import ALL_OPTIMIZERS, CORE_OPTIMIZERS

        optimizers_core = len(CORE_OPTIMIZERS)
        optimizers_total = len(ALL_OPTIMIZERS)
        from tinyarch_lab.models.plugins import discover_plugins
        from tinyarch_lab.models.registry import list_presets

        plugins = len(discover_plugins())
        registered_presets = len(list_presets())
    except Exception:
        pass
    landscape = atlas.get("landscape") if isinstance(atlas.get("landscape"), dict) else {}
    return {
        "core_presets": core_presets,
        "plugins": plugins,
        "registered_presets": registered_presets,
        "optimizers_core": optimizers_core,
        "optimizers_total": optimizers_total,
        "suites": len(bench["ablations"]["suites"]),
        "labs": len(bench["conjectures"]["labs"]),
        "runs": len(bench["isoflop"]["results"]),
        "hw": int(landscape.get("hardware_count") or 16),
    }


def _brand_mark_svg(dark: bool) -> str:
    fill = "#DF8E9D" if dark else "#A83650"
    stroke = "#C77586" if dark else "#8C2A40"
    fg = "#0D1117" if dark else "#FAF8F4"
    return (
        f'<rect x="1" y="1" width="34" height="34" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
        f'<path d="M18 6v4M18 26v4M6 18h4M26 18h4" stroke="{fg}" stroke-opacity="0.38" stroke-width="1.35" stroke-linecap="round"/>'
        f'<text x="18" y="22.4" text-anchor="middle" font-family="\'JetBrains Mono\', ui-monospace, SFMono-Regular, Menlo, monospace" font-size="13.5" font-weight="700" letter-spacing="-0.4" fill="{fg}">TA</text>'
    )


def render_banner_svg(counts: dict[str, int], *, zh: bool, theme: str) -> str:
    dark = theme == "dark"
    bg = "#0D1117" if dark else "#FAF8F4"
    surface = "#141A22" if dark else "#FFFFFF"
    grid_stroke = "rgba(242,245,249,0.045)" if dark else "rgba(19,24,32,0.045)"
    border = "rgba(242,245,249,0.14)" if dark else "rgba(19,24,32,0.12)"
    ink = "#F2F5F9" if dark else "#131820"
    muted = "#93A0B2" if dark else "#525B68"
    accent = "#DF8E9D" if dark else "#A83650"
    arrow_c = "rgba(242,245,249,0.34)" if dark else "rgba(19,24,32,0.28)"

    blue_bg, blue_bd, blue_fg = (
        ("#142336", "rgba(105,177,248,0.36)", "#69B1F8") if dark else ("#EFF5FC", "rgba(28,91,158,0.28)", "#1C5B9E")
    )
    rose_bg, rose_bd, rose_fg = (
        ("#2A1A22", "rgba(223,142,157,0.40)", "#DF8E9D") if dark else ("#FBF1F3", "rgba(168,54,80,0.34)", "#A83650")
    )
    mint_bg, mint_bd, mint_fg = (
        ("#122721", "rgba(76,212,170,0.36)", "#4CD4AA") if dark else ("#EEF7F4", "rgba(21,112,86,0.28)", "#157056")
    )
    plum_bg, plum_bd, plum_fg = (
        ("#1E1933", "rgba(173,149,250,0.36)", "#AD95FA") if dark else ("#F3F0FA", "rgba(100,72,181,0.28)", "#6448B5")
    )
    amber_bg, amber_bd, amber_fg = (
        ("#292115", "rgba(232,169,78,0.36)", "#E8A94E") if dark else ("#FAF4EC", "rgba(142,75,12,0.28)", "#8E4B0C")
    )

    if zh:
        aria = "TinyArch Lab — 小规模 LLM 架构组合与等算力消融实验台 v0.1"
        subtitle = "小规模 LLM 架构组合与等算力消融实验台 · v0.1"
        desc = "独立复现的五轴 PyTorch 架构库、FakeTensor 算力审计与 FP32 一致性实验室。"
        stats_xml = (
            f'<tspan class="mono" font-weight="700">{counts["core_presets"]}</tspan> 核心 · '
            f'<tspan class="mono" font-weight="700">{counts["plugins"]}</tspan> 插件'
            f'（<tspan class="mono" font-weight="700">{counts["registered_presets"]}</tspan> 预设）· '
            f'<tspan class="mono" font-weight="700">{counts["optimizers_total"]}</tspan> 优化器 · '
            f'<tspan class="mono" font-weight="700">{counts["labs"]}+13</tspan> 实验室 · '
            f'<tspan class="mono" font-weight="700">{counts["runs"]}</tspan> 运行'
        )
        stats_attr = 'class="sans" font-size="12.5" font-weight="600"'
        proto_hdr = "零权重分配公平评测协议"
        proto_hdr_attr = 'class="sans" font-size="12" font-weight="700"'
        hw_title_xml = f'<tspan class="mono">{counts["hw"]}</tspan> 硬件屋顶线'
        hw_title_attr = 'class="sans" font-size="12" font-weight="700"'
        hw_sub = "KV 内存墙 · 3D+ 并行"
        ledger_sub = "CRN · MDS-6 · 公平准入"
    else:
        aria = "TinyArch Lab — Clean-Room Workbench for Small-Scale LLM Ablations v0.1"
        subtitle = "Clean-Room Workbench for Small-Scale LLM Ablations · v0.1"
        desc = "Clean-room 5-axis PyTorch architectures, FakeTensor cost audits, and FP32 parity labs."
        stats_xml = html.escape(
            f"{counts['core_presets']} Core · {counts['plugins']} Plugins ({counts['registered_presets']} Presets) · "
            f"{counts['optimizers_total']} Optimizers · {counts['labs']}+13 Labs · {counts['runs']} Runs"
        )
        stats_attr = 'class="mono" font-size="12" font-weight="600"'
        proto_hdr = "ZERO-ALLOCATION FAIR-EVAL PROTOCOL"
        proto_hdr_attr = 'class="mono" font-size="11.5" font-weight="700" letter-spacing="0.8"'
        hw_title_xml = html.escape(f"{counts['hw']}-HW Roofline")
        hw_title_attr = 'class="mono" font-size="12" font-weight="700"'
        hw_sub = "KV Wall · 3D+ Planner"
        ledger_sub = "CRN · MDS-6 · Holm"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 280" width="1280" height="280" role="img" aria-label="{html.escape(aria)}">
  <defs>
    <pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse">
      <path d="M 32 0 L 0 0 0 32" fill="none" stroke="{grid_stroke}" stroke-width="0.8"/>
    </pattern>
    <style>
      .sans {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Noto Sans SC', sans-serif; }}
      .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
    </style>
  </defs>

  <rect width="1280" height="280" rx="16" fill="{bg}" stroke="{border}" stroke-width="1.2"/>
  <rect width="1280" height="280" rx="16" fill="url(#grid)"/>

  <g transform="translate(40, 38)">
    <g transform="scale(1.333333)">
      {_brand_mark_svg(dark)}
    </g>

    <text x="64" y="39" class="sans" font-size="42" font-weight="700" letter-spacing="-0.8" fill="{ink}">TinyArch Lab</text>
    <text x="2" y="78" class="sans" font-size="18" font-weight="600" fill="{ink}">{html.escape(subtitle)}</text>
    <text x="2" y="106" class="sans" font-size="13.5" font-weight="500" fill="{muted}">{html.escape(desc)}</text>

    <rect x="0" y="150" width="644" height="46" rx="10" fill="{surface}" stroke="{border}" stroke-width="1.2"/>
    <rect x="9" y="159" width="3.5" height="28" rx="1.75" fill="{accent}"/>
    <text x="24" y="178" {stats_attr} fill="{ink}">{stats_xml}</text>
  </g>

  <g transform="translate(716, 24)">
    <rect x="0" y="0" width="524" height="232" rx="14" fill="{surface}" stroke="{border}" stroke-width="1.2"/>
    <text x="20" y="28" {proto_hdr_attr} fill="{muted}">{html.escape(proto_hdr)}</text>
    <line x1="20" y1="40" x2="504" y2="40" stroke="{border}" stroke-width="1"/>

    <rect x="18" y="58" width="140" height="54" rx="9" fill="{blue_bg}" stroke="{blue_bd}" stroke-width="1.2"/>
    <text x="88" y="81" text-anchor="middle" class="mono" font-size="12" font-weight="700" fill="{blue_fg}">5-Axis Mixers</text>
    <text x="88" y="99" text-anchor="middle" class="sans" font-size="11.5" font-weight="500" fill="{muted}">SHA-256 LMConfig</text>

    <line x1="158" y1="85" x2="170" y2="85" stroke="{arrow_c}" stroke-width="1.5"/>
    <polygon points="168,81 176,85 168,89" fill="{arrow_c}"/>

    <rect x="176" y="58" width="144" height="54" rx="9" fill="{rose_bg}" stroke="{rose_bd}" stroke-width="1.2"/>
    <text x="248" y="81" text-anchor="middle" class="mono" font-size="12" font-weight="700" fill="{rose_fg}">FakeTensor ±1%</text>
    <text x="248" y="99" text-anchor="middle" class="sans" font-size="11.5" font-weight="500" fill="{muted}">0-Miss Cost Ledger</text>

    <line x1="320" y1="85" x2="332" y2="85" stroke="{arrow_c}" stroke-width="1.5"/>
    <polygon points="330,81 338,85 330,89" fill="{arrow_c}"/>

    <rect x="338" y="58" width="168" height="54" rx="9" fill="{mint_bg}" stroke="{mint_bd}" stroke-width="1.2"/>
    <text x="422" y="81" text-anchor="middle" class="mono" font-size="12" font-weight="700" fill="{mint_fg}">FP32 Parity &lt; 1e-4</text>
    <text x="422" y="99" text-anchor="middle" class="sans" font-size="11.5" font-weight="500" fill="{muted}">Chunk ≡ Recurrent</text>

    <path d="M 248 112 V 133 H 422 V 112" fill="none" stroke="{arrow_c}" stroke-width="1.4"/>
    <path d="M 248 133 H 164 V 150" fill="none" stroke="{arrow_c}" stroke-width="1.4"/>
    <polygon points="160,148 164,156 168,148" fill="{arrow_c}"/>

    <rect x="64" y="156" width="196" height="54" rx="9" fill="{plum_bg}" stroke="{plum_bd}" stroke-width="1.2"/>
    <text x="162" y="179" text-anchor="middle" class="mono" font-size="12" font-weight="700" fill="{plum_fg}">FairnessLedger</text>
    <text x="162" y="197" text-anchor="middle" class="sans" font-size="11.5" font-weight="500" fill="{muted}">{html.escape(ledger_sub)}</text>

    <line x1="260" y1="183" x2="278" y2="183" stroke="{arrow_c}" stroke-width="1.5"/>
    <polygon points="276,179 284,183 276,187" fill="{arrow_c}"/>

    <rect x="284" y="156" width="182" height="54" rx="9" fill="{amber_bg}" stroke="{amber_bd}" stroke-width="1.2"/>
    <text x="375" y="179" text-anchor="middle" {hw_title_attr} fill="{amber_fg}">{hw_title_xml}</text>
    <text x="375" y="197" text-anchor="middle" class="sans" font-size="11.5" font-weight="500" fill="{muted}">{html.escape(hw_sub)}</text>
  </g>
</svg>
"""


def render_hero_svg(counts: dict[str, int], *, zh: bool, theme: str) -> str:
    dark = theme == "dark"
    bg = "#0D1117" if dark else "#FAF8F4"
    surface = "#141A22" if dark else "#FFFFFF"
    pill_bg = "#1A222D" if dark else "#F3EFE7"
    grid_stroke = "rgba(242,245,249,0.045)" if dark else "rgba(19,24,32,0.045)"
    border = "rgba(242,245,249,0.14)" if dark else "rgba(19,24,32,0.12)"
    ink = "#F2F5F9" if dark else "#131820"
    muted = "#93A0B2" if dark else "#525B68"
    accent = "#DF8E9D" if dark else "#A83650"

    blue_bg, blue_bd, blue_fg = (
        ("#142336", "rgba(105,177,248,0.36)", "#69B1F8") if dark else ("#EFF5FC", "rgba(28,91,158,0.28)", "#1C5B9E")
    )
    plum_bg, plum_bd, plum_fg = (
        ("#1E1933", "rgba(173,149,250,0.36)", "#AD95FA") if dark else ("#F3F0FA", "rgba(100,72,181,0.28)", "#6448B5")
    )
    rose_bg, rose_bd, rose_fg = (
        ("#2A1A22", "rgba(223,142,157,0.40)", "#DF8E9D") if dark else ("#FBF1F3", "rgba(168,54,80,0.34)", "#A83650")
    )
    amber_bg, amber_bd, amber_fg = (
        ("#292115", "rgba(232,169,78,0.36)", "#E8A94E") if dark else ("#FAF4EC", "rgba(142,75,12,0.28)", "#8E4B0C")
    )
    terra_bg, terra_bd, terra_fg = (
        ("#2B1B15", "rgba(243,148,108,0.36)", "#F3946C") if dark else ("#FBF2EE", "rgba(154,69,35,0.28)", "#9A4523")
    )
    mint_fg = "#4CD4AA" if dark else "#157056"

    if zh:
        aria = "TinyArch Lab v0.1 小规模 LLM 消融实验台"
        hdr_title_xml = '<tspan class="mono">TINYARCH LAB · v0.1</tspan> 消融实验台'
        hdr_title_attr = 'class="sans" font-size="12.5" font-weight="700"'
        hdr_pill_xml = '<tspan class="mono">SHA-256</tspan> 锁定'
        hdr_pill_attr = 'class="sans" font-size="11" font-weight="600"'
        ax_hdr = "五轴正交可组合架构空间"
        ax_hdr_attr = 'class="sans" font-size="12" font-weight="700"'
        ax_specs = [
            ("01", "混合器", "GDN · MLA", 84),
            ("02", "宏观结构", "mHC · MoE", 100),
            ("03", "优化器", f"{counts['optimizers_total']} 种 · Parity", 92),
            ("04", "评测协议", f"{counts['suites']}+6 消融", 100),
            ("05", "系统建模", f"{counts['hw']} 硬件", 88),
        ]
        t1_h_xml, t1_s = html.escape("FakeTensor ±1%"), "零分配算力账本（0 遗漏）"
        t2_h_xml, t2_s = html.escape("FP32 Parity < 1e-4"), "分块 ≡ 递归等价门禁"
        t3_h_xml, t3_s = (
            f'<tspan class="mono">{counts["runs"]}</tspan> 条 <tspan class="mono">T0-v2</tspan> 运行',
            "FairnessLedger · dense_gqa 锚点",
        )
        t4_h_xml, t4_s = (
            f'<tspan class="mono">{counts["labs"]}+13</tspan> 实验室 · <tspan class="mono">{counts["suites"]}+6</tspan> 消融',
            "确定性 CPU · MDS-6 诊断",
        )
        stat_hdr_cls = "sans"
        footer_xml = (
            f'<tspan class="mono">{counts["core_presets"]}</tspan> 核心 · '
            f'<tspan class="mono">{counts["plugins"]}</tspan> 插件'
            f'（<tspan class="mono">{counts["registered_presets"]}</tspan> 预设）· '
            f'<tspan class="mono">{counts["optimizers_total"]}</tspan> 优化器'
        )
        footer_attr = 'class="sans" font-size="11.5" font-weight="600"'
    else:
        aria = "TinyArch Lab v0.1 Clean-Room Small-Scale LLM Workbench"
        hdr_title_xml = html.escape("TINYARCH LAB · V0.1.0 WORKBENCH")
        hdr_title_attr = 'class="mono" font-size="12.5" font-weight="700"'
        hdr_pill_xml = html.escape("SHA-256 FROZEN")
        hdr_pill_attr = 'class="mono" font-size="11" font-weight="600"'
        ax_hdr = "5-AXIS ORTHOGONAL ARCHITECTURE"
        ax_hdr_attr = 'class="mono" font-size="11.5" font-weight="700" letter-spacing="0.5"'
        ax_specs = [
            ("01", "MIXER", "GDN · MLA", 88),
            ("02", "MACRO", "mHC · MoE", 92),
            ("03", "OPTIM", f"{counts['optimizers_total']} · Parity", 96),
            ("04", "PROTO", f"{counts['suites']}+6 Suites", 98),
            ("05", "INFRA", f"{counts['hw']} HW", 90),
        ]
        t1_h_xml, t1_s = html.escape("FakeTensor ±1%"), "Zero-Alloc Cost Ledger (0 miss)"
        t2_h_xml, t2_s = html.escape("FP32 Parity < 1e-4"), "Chunkwise ≡ Recurrent Gates"
        t3_h_xml, t3_s = html.escape(f"{counts['runs']} T0-v2 Runs"), "FairnessLedger · dense_gqa Anchor"
        t4_h_xml, t4_s = (
            html.escape(f"{counts['labs']}+13 Labs · {counts['suites']}+6 Suites"),
            "Deterministic CPU · MDS-6",
        )
        stat_hdr_cls = "mono"
        footer_xml = html.escape(
            f"{counts['core_presets']} Core · {counts['plugins']} Plugins ({counts['registered_presets']} Presets) · {counts['optimizers_total']} Optimizers"
        )
        footer_attr = 'class="mono" font-size="11.5" font-weight="600"'

    axes_styles = [
        (blue_bg, blue_bd, blue_fg),
        (plum_bg, plum_bd, plum_fg),
        (rose_bg, rose_bd, rose_fg),
        (amber_bg, amber_bd, amber_fg),
        (terra_bg, terra_bd, terra_fg),
    ]
    axes_xml = []
    cur_x = 0
    for (ax_num, ax_lbl, ax_v, pill_w), (abg, abd, afg) in zip(ax_specs, axes_styles):
        cx = cur_x + pill_w / 2.0
        if zh:
            ax_title_svg = f'<tspan class="mono">{html.escape(ax_num)}</tspan> {html.escape(ax_lbl)}'
            ax_title_cls = "sans"
        else:
            ax_title_svg = html.escape(f"{ax_num} {ax_lbl}")
            ax_title_cls = "mono"
        axes_xml.append(
            f'<rect x="{cur_x}" y="0" width="{pill_w}" height="42" rx="7" fill="{abg}" stroke="{abd}"/>'
            f'<text x="{cx:.1f}" y="17" text-anchor="middle" class="{ax_title_cls}" font-size="11.2" font-weight="700" fill="{afg}">{ax_title_svg}</text>'
            f'<text x="{cx:.1f}" y="33" text-anchor="middle" class="sans" font-size="11" font-weight="500" fill="{muted}">{html.escape(ax_v)}</text>'
        )
        cur_x += pill_w + 5

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 548 380" width="548" height="380" role="img" aria-label="{html.escape(aria)}">
  <defs>
    <pattern id="hero-grid" width="24" height="24" patternUnits="userSpaceOnUse">
      <path d="M 24 0 L 0 0 0 24" fill="none" stroke="{grid_stroke}" stroke-width="0.8"/>
    </pattern>
    <style>
      .sans {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Noto Sans SC', sans-serif; }}
      .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
    </style>
  </defs>

  <rect width="548" height="380" rx="16" fill="{bg}" stroke="{border}" stroke-width="1.2"/>
  <rect width="548" height="380" rx="16" fill="url(#hero-grid)"/>

  <rect x="20" y="18" width="508" height="44" rx="10" fill="{surface}" stroke="{border}" stroke-width="1.2"/>
  <g transform="translate(28, 25) scale(0.833333)">
    {_brand_mark_svg(dark)}
  </g>
  <text x="66" y="45" {hdr_title_attr} fill="{ink}">{hdr_title_xml}</text>
  <rect x="392" y="28" width="124" height="24" rx="6" fill="{pill_bg}" stroke="{border}"/>
  <text x="454" y="44" text-anchor="middle" {hdr_pill_attr} fill="{muted}">{hdr_pill_xml}</text>

  <rect x="20" y="76" width="508" height="96" rx="12" fill="{surface}" stroke="{border}" stroke-width="1.2"/>
  <text x="32" y="98" {ax_hdr_attr} fill="{muted}">{html.escape(ax_hdr)}</text>
  <g transform="translate(32, 112)">
    {"".join(axes_xml)}
  </g>

  <rect x="20" y="186" width="246" height="62" rx="10" fill="{surface}" stroke="{border}" stroke-width="1.2"/>
  <rect x="29" y="197" width="3.5" height="40" rx="1.75" fill="{accent}"/>
  <text x="42" y="211" class="mono" font-size="14" font-weight="700" fill="{ink}">{t1_h_xml}</text>
  <text x="42" y="233" class="sans" font-size="11.5" font-weight="500" fill="{muted}">{html.escape(t1_s)}</text>

  <rect x="282" y="186" width="246" height="62" rx="10" fill="{surface}" stroke="{border}" stroke-width="1.2"/>
  <rect x="291" y="197" width="3.5" height="40" rx="1.75" fill="{mint_fg}"/>
  <text x="304" y="211" class="mono" font-size="14" font-weight="700" fill="{ink}">{t2_h_xml}</text>
  <text x="304" y="233" class="sans" font-size="11.5" font-weight="500" fill="{muted}">{html.escape(t2_s)}</text>

  <rect x="20" y="260" width="246" height="62" rx="10" fill="{surface}" stroke="{border}" stroke-width="1.2"/>
  <rect x="29" y="271" width="3.5" height="40" rx="1.75" fill="{blue_fg}"/>
  <text x="42" y="285" class="{stat_hdr_cls}" font-size="14" font-weight="700" fill="{ink}">{t3_h_xml}</text>
  <text x="42" y="307" class="sans" font-size="11.2" font-weight="500" fill="{muted}">{html.escape(t3_s)}</text>

  <rect x="282" y="260" width="246" height="62" rx="10" fill="{surface}" stroke="{border}" stroke-width="1.2"/>
  <rect x="291" y="271" width="3.5" height="40" rx="1.75" fill="{plum_fg}"/>
  <text x="304" y="285" class="{stat_hdr_cls}" font-size="14" font-weight="700" fill="{ink}">{t4_h_xml}</text>
  <text x="304" y="307" class="sans" font-size="11.5" font-weight="500" fill="{muted}">{html.escape(t4_s)}</text>

  <rect x="20" y="334" width="508" height="30" rx="8" fill="{pill_bg}" stroke="{border}"/>
  <text x="274" y="353" text-anchor="middle" {footer_attr} fill="{ink}">{footer_xml}</text>
</svg>
"""


def render_og_card_svg(counts: dict[str, int]) -> str:
    axes = [
        ("01 MIXER", "GDN · KDA · MLA", "#EFF5FC", "rgba(28,91,158,0.28)", "#1C5B9E"),
        ("02 MACRO", "mHC · MoE · Loop", "#F3F0FA", "rgba(100,72,181,0.28)", "#6448B5"),
        ("03 OPTIM", f"{counts['optimizers_total']} Optimizers", "#FBF1F3", "rgba(168,54,80,0.34)", "#A83650"),
        (
            "04 PROTO",
            f"{counts['suites']} Suites · {counts['labs']} Labs",
            "#FAF4EC",
            "rgba(142,75,12,0.28)",
            "#8E4B0C",
        ),
        ("05 INFRA", f"{counts['hw']} HW · 3D+", "#FBF2EE", "rgba(154,69,35,0.28)", "#9A4523"),
    ]
    axis_cards = []
    for idx, (t, sub, bg, bd, fg) in enumerate(axes):
        x = idx * 218
        axis_cards.append(
            f'<rect x="{x}" y="0" width="206" height="82" rx="12" fill="{bg}" stroke="{bd}" stroke-width="1.4"/>'
            f'<text x="{x + 103}" y="33" text-anchor="middle" class="mono" font-size="15" font-weight="700" fill="{fg}">{html.escape(t)}</text>'
            f'<text x="{x + 103}" y="59" text-anchor="middle" class="sans" font-size="14" font-weight="600" fill="#525B68">{html.escape(sub)}</text>'
        )

    stats = [
        (
            f"{counts['core_presets']} Core + {counts['plugins']} Plugins",
            f"{counts['registered_presets']} Registered Presets",
            "#A83650",
        ),
        (
            f"{counts['optimizers_total']} Optimizers",
            f"{counts['optimizers_core']} Core + {counts['optimizers_total'] - counts['optimizers_core']} Frontier",
            "#1C5B9E",
        ),
        (f"{counts['runs']} T0-v2 Runs", "FakeTensor ±1% · FP32 < 1e-4", "#157056"),
        (f"{counts['labs']} Labs · {counts['suites']} Suites", "Deterministic CPU · MDS-6", "#6448B5"),
    ]
    stat_cards = []
    for idx, (h, s, bar) in enumerate(stats):
        x = idx * 272
        stat_cards.append(
            f'<rect x="{x}" y="0" width="258" height="96" rx="12" fill="#FFFFFF" stroke="rgba(19,24,32,0.12)" stroke-width="1.3"/>'
            f'<rect x="{x + 12}" y="16" width="4.5" height="64" rx="2.25" fill="{bar}"/>'
            f'<text x="{x + 28}" y="44" class="mono" font-size="16" font-weight="700" fill="#131820">{html.escape(h)}</text>'
            f'<text x="{x + 28}" y="70" class="sans" font-size="13.5" font-weight="500" fill="#525B68">{html.escape(s)}</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 630" width="1200" height="630" role="img" aria-label="TinyArch Lab — Clean-Room Workbench for Small-Scale LLM Ablations">
  <defs>
    <pattern id="og-grid" width="32" height="32" patternUnits="userSpaceOnUse">
      <path d="M 32 0 L 0 0 0 32" fill="none" stroke="rgba(19,24,32,0.045)" stroke-width="0.9"/>
    </pattern>
    <style>
      .sans {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Noto Sans SC', sans-serif; }}
      .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
    </style>
  </defs>

  <rect width="1200" height="630" fill="#FAF8F4"/>
  <rect width="1200" height="630" fill="url(#og-grid)"/>
  <rect x="24" y="24" width="1152" height="582" rx="20" fill="none" stroke="rgba(19,24,32,0.12)" stroke-width="1.5"/>

  <g transform="translate(64, 66)">
    <g transform="scale(1.85)">
      {_brand_mark_svg(False)}
    </g>
    <text x="90" y="50" class="sans" font-size="52" font-weight="800" letter-spacing="-1.2" fill="#131820">TinyArch Lab</text>
    <rect x="920" y="12" width="152" height="36" rx="9" fill="#F3EFE7" stroke="rgba(19,24,32,0.12)"/>
    <text x="996" y="36" text-anchor="middle" class="mono" font-size="15" font-weight="700" fill="#A83650">V0.1.0 · MIT</text>

    <text x="2" y="106" class="sans" font-size="27" font-weight="700" fill="#131820">Clean-Room Workbench for Small-Scale LLM Ablations</text>
    <text x="2" y="142" class="sans" font-size="18.5" font-weight="500" fill="#525B68">Clean-room PyTorch 5-axis composition, FakeTensor cost ledger, and FP32 parity labs.</text>
  </g>

  <g transform="translate(64, 256)">
    <text x="0" y="-14" class="mono" font-size="13" font-weight="700" letter-spacing="0.8" fill="#525B68">5-AXIS ORTHOGONAL ARCHITECTURE &amp; VERIFICATION STACK</text>
    {"".join(axis_cards)}
  </g>

  <g transform="translate(64, 382)">
    {"".join(stat_cards)}
  </g>

  <rect x="64" y="514" width="1072" height="52" rx="12" fill="#FFFFFF" stroke="rgba(19,24,32,0.12)" stroke-width="1.2"/>
  <text x="88" y="546" class="mono" font-size="16" font-weight="600" fill="#131820">zaychikliu.github.io/tinyarch-lab</text>
  <text x="1112" y="546" text-anchor="end" class="mono" font-size="15" font-weight="500" fill="#525B68">SHA-256 Frozen LMConfig · FairnessLedger · Open T1–T3 Scaling</text>
</svg>
"""


def render_svg_chart(
    bench: dict,
    atlas: dict,
    *,
    zh: bool,
    top_n: int | None = None,
    theme: str = "auto",
) -> str:
    runs = sorted(bench["isoflop"]["results"], key=lambda r: (r["val_bpb"], r["preset"]))
    preset_meta = {p["name"]: p for p in atlas["presets"]}
    base = next(r for r in runs if r["preset"] == "dense_gqa")
    rank_map = {r["preset"]: idx for idx, r in enumerate(runs, 1)}

    if top_n is not None:
        display_runs = list(runs[:top_n])
        if all(r["preset"] != base["preset"] for r in display_runs):
            display_runs.append(base)
    else:
        display_runs = runs

    width, top, row_h = 840, 174, 28
    height = top + len(display_runs) * row_h + 46
    label_x, bpb_left, bpb_right = 224, 236, 460
    val_col_x = 592
    mqar_left, mqar_right = 616, 774

    bpbs = [r["val_bpb"] for r in display_runs]
    if top_n is not None:
        bpb_lo = max(0.0, math.floor((min(bpbs) - 0.06) * 20.0) / 20.0)
        bpb_hi = max(bpbs) + 0.05
    else:
        bpb_lo = max(0.0, math.floor((min(bpbs) - 0.08) * 20.0) / 20.0)
        bpb_hi = min(max(bpbs) + 0.05, 3.20)

    max_mqar = max((r["mqar_acc"] for r in display_runs), default=0.25)
    mqar_cap = max(0.25, math.ceil(max_mqar * 20.0) / 20.0)
    mqar_pct = int(round(mqar_cap * 100))

    def map_bpb(v: float) -> float:
        clamped = min(v, bpb_hi)
        return bpb_left + ((clamped - bpb_lo) / max(1e-6, bpb_hi - bpb_lo)) * (bpb_right - bpb_left)

    def map_mqar(v: float) -> float:
        norm = max(0.0, min(1.0, v / max(1e-6, mqar_cap)))
        return mqar_left + norm * (mqar_right - mqar_left)

    scope_note = (
        f"Top {top_n} + dense_gqa 锚点 · 共 {len(runs)} 条"
        if (zh and top_n is not None)
        else (
            f"Top {top_n} + dense_gqa Anchor of {len(runs)}"
            if top_n is not None
            else f"{len(runs)} 条等算力运行"
            if zh
            else f"{len(runs)} Compute-Matched Runs"
        )
    )
    title = f"T0-v2 IsoFLOP 微型参考基准（{scope_note}）" if zh else f"T0-v2 IsoFLOP Micro-CPU Reference ({scope_note})"
    sub = (
        f"验证 BPB（越短越好）+ MQAR 召回（越长越好）· {run_settings(bench, zh=True)} · 锚点 dense_gqa"
        if zh
        else f"Val BPB (lower/shorter is better) + MQAR Recall (higher is better) · {run_settings(bench, zh=False)} · Anchor: dense_gqa"
    )
    h1 = "模型 / 家族" if zh else "Model / Family"
    h2 = "Val BPB ↓ (Δ vs 锚点)" if zh else "Val BPB ↓ (Δ vs anchor)"
    h3 = f"MQAR 召回 ↑ (0–{mqar_pct}%)" if zh else f"MQAR ↑ (0–{mqar_pct}%)"

    font = "'Inter', -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Noto Sans SC', sans-serif"
    mono_font = "'JetBrains Mono', ui-monospace, monospace"
    light_tokens = {
        "bg": "#FAF8F4",
        "surface": "#FFFFFF",
        "zebra": "rgba(19,24,32,0.03)",
        "track": "#ECE7DC",
        "border": "rgba(19,24,32,0.12)",
        "ink": "#131820",
        "muted": "#525B68",
        "accent": "#A83650",
        "pill-bg": "#FBF1F3",
        "rule": "rgba(19,24,32,0.28)",
        "mqar": "#15603E",
        **{f"fam-{fam}": meta[2] for fam, meta in FAMILY_TITLES.items()},
    }
    dark_tokens = {
        "bg": "#0D1117",
        "surface": "#141A22",
        "zebra": "rgba(242,245,249,0.03)",
        "track": "#1A222D",
        "border": "rgba(242,245,249,0.14)",
        "ink": "#F2F5F9",
        "muted": "#93A0B2",
        "accent": "#DF8E9D",
        "pill-bg": "#2A1A22",
        "rule": "rgba(242,245,249,0.28)",
        "mqar": "#68CFA0",
        **{f"fam-{fam}": hex_c for fam, hex_c in FAMILY_DARK_COLORS.items()},
    }

    def tok(name: str) -> str:
        if theme == "light":
            return light_tokens[name]
        if theme == "dark":
            return dark_tokens[name]
        return f"var(--{name}, {light_tokens[name]})"

    if theme == "auto":
        light_css = "".join(f"--{k}:{v};" for k, v in light_tokens.items())
        dark_css = "".join(f"--{k}:{v};" for k, v in dark_tokens.items())
        style_block = (
            "<style>"
            "text{font-variant-numeric:tabular-nums;}"
            f":root{{{light_css}}}@media (prefers-color-scheme: dark){{:root{{{dark_css}}}}}"
            "</style>"
        )
    else:
        style_block = "<style>text{font-variant-numeric:tabular-nums;}</style>"

    legend_items: list[str] = []
    for idx, fam in enumerate(FAMILY_ORDER):
        en_n, zh_n, _ = FAMILY_TITLES.get(fam, (fam.replace("_", " ").title(), fam, "#525B68"))
        col = idx % 5
        row = idx // 5
        lx = 24 + col * 160
        ly = 68 + row * 19
        fam_fill = tok(f"fam-{fam}")
        fam_label = zh_n if zh else en_n
        legend_items.append(
            f'<rect x="{lx}" y="{ly}" width="10" height="10" rx="3" fill="{fam_fill}"/>'
            f'<text x="{lx + 15}" y="{ly + 9}" font-family="{font}" font-size="11.5" font-weight="500" fill="{tok("muted")}">{html.escape(fam_label)}</text>'
        )

    anchor_x = map_bpb(base["val_bpb"])
    pill_cx = max(bpb_left + 44.0, min(bpb_right - 44.0, anchor_x))
    anchor_pill = f"锚点 {base['val_bpb']:.3f}" if zh else f"anchor {base['val_bpb']:.3f}"
    bottom_axis_y = top + len(display_runs) * row_h + 6

    axis_ticks: list[str] = []
    n_ticks = 5
    for idx in range(n_ticks):
        frac = idx / (n_ticks - 1)
        val = bpb_lo + frac * (bpb_hi - bpb_lo)
        tx = bpb_left + frac * (bpb_right - bpb_left)
        tick_label = f"{val:.2f}"
        axis_ticks.append(
            f'<line x1="{tx:.1f}" y1="{top - 6}" x2="{tx:.1f}" y2="{top - 2}" stroke="{tok("rule")}" stroke-width="1"/>'
            f'<text x="{tx:.1f}" y="{top - 10}" text-anchor="middle" font-family="{mono_font}" font-size="10.5" fill="{tok("muted")}">{tick_label}</text>'
            f'<line x1="{tx:.1f}" y1="{bottom_axis_y}" x2="{tx:.1f}" y2="{bottom_axis_y + 4}" stroke="{tok("rule")}" stroke-width="1"/>'
            f'<text x="{tx:.1f}" y="{bottom_axis_y + 16}" text-anchor="middle" font-family="{mono_font}" font-size="10.5" fill="{tok("muted")}">{tick_label}</text>'
        )

    body: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{html.escape(title)}">',
        style_block,
        f'<rect width="{width}" height="{height}" rx="16" fill="{tok("bg")}" stroke="{tok("border")}"/>',
        f'<text x="24" y="34" font-family="{font}" font-size="17.5" font-weight="700" fill="{tok("ink")}">{html.escape(title)}</text>',
        f'<text x="24" y="54" font-family="{font}" font-size="11.5" fill="{tok("muted")}">{html.escape(sub)}</text>',
        *legend_items,
        f'<text x="{label_x}" y="122" text-anchor="end" font-family="{font}" font-size="11.5" font-weight="700" fill="{tok("muted")}">{html.escape(h1)}</text>',
        f'<text x="{bpb_left}" y="122" font-family="{font}" font-size="11.5" font-weight="700" fill="{tok("muted")}">{html.escape(h2)}</text>',
        f'<text x="{mqar_left}" y="122" font-family="{font}" font-size="11.5" font-weight="700" fill="{tok("muted")}">{html.escape(h3)}</text>',
        f'<line x1="{bpb_left}" y1="{top - 2}" x2="{bpb_right}" y2="{top - 2}" stroke="{tok("border")}" stroke-width="1"/>',
        f'<line x1="{bpb_left}" y1="{bottom_axis_y}" x2="{bpb_right}" y2="{bottom_axis_y}" stroke="{tok("border")}" stroke-width="1"/>',
        *axis_ticks,
        f'<line x1="{anchor_x:.1f}" y1="{top - 2}" x2="{anchor_x:.1f}" y2="{bottom_axis_y}" stroke="{tok("accent")}" stroke-dasharray="4 4" opacity="0.65"/>',
        f'<rect x="{pill_cx - 44:.1f}" y="130" width="88" height="17" rx="5" fill="{tok("pill-bg")}" stroke="{tok("accent")}" stroke-opacity="0.45" stroke-width="0.9"/>',
        f'<text x="{pill_cx:.1f}" y="142" text-anchor="middle" font-family="{mono_font}" font-size="10.5" font-weight="700" fill="{tok("accent")}">{html.escape(anchor_pill)}</text>',
    ]

    for i, r in enumerate(display_runs):
        y = top + i * row_h
        fam = preset_meta.get(r["preset"], {}).get("family", "others")
        fam_fill = tok(f"fam-{fam}") if fam in FAMILY_TITLES else tok("fam-others")
        is_outlier = r["val_bpb"] > bpb_hi
        dot_x = (bpb_right - 5.0) if is_outlier else max(bpb_left + 8.0, min(bpb_right - 5.0, map_bpb(r["val_bpb"])))
        d_bpb = r["val_bpb"] - base["val_bpb"]
        is_base = r["preset"] == "dense_gqa"
        weight = "700" if is_base else "600"
        name_fill = tok("accent") if is_base else tok("ink")
        rank = rank_map[r["preset"]]
        row_label = (
            (f"#{rank} {r['preset']} (锚点)" if zh else f"#{rank} {r['preset']} (anchor)")
            if is_base
            else f"#{rank} {r['preset']}"
        )
        val_text = f"» {r['val_bpb']:.3f} ({d_bpb:+.3f})" if is_outlier else f"{r['val_bpb']:.3f} ({d_bpb:+.3f})"

        zebra_xml = (
            f'<rect x="14" y="{y}" width="{width - 28}" height="{row_h}" rx="4" fill="{tok("zebra")}"/>'
            if i % 2 == 1
            else ""
        )
        outlier_xml = (
            f'<path d="M {bpb_right - 7} {y + 8} L {bpb_right - 2} {y + 12} L {bpb_right - 7} {y + 16}" fill="none" stroke="{tok("surface")}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
            if is_outlier
            else ""
        )
        mqar_fill_xml = ""
        if r["mqar_acc"] > 0:
            mw = max(3.0, map_mqar(r["mqar_acc"]) - mqar_left)
            mqar_fill_xml = f'<rect x="{mqar_left}" y="{y + 5}" width="{mw:.1f}" height="14" rx="4" fill="{tok("mqar")}" opacity="0.88"/>'

        body.append(
            f"{zebra_xml}"
            f'<text x="{label_x}" y="{y + 16}" text-anchor="end" font-family="{mono_font}" font-size="11.5" font-weight="{weight}" fill="{name_fill}">{html.escape(row_label)}</text>'
            f'<rect x="{bpb_left}" y="{y + 6}" width="{bpb_right - bpb_left}" height="12" rx="6" fill="{tok("track")}"/>'
            f'<line x1="{bpb_left + 4}" y1="{y + 12}" x2="{dot_x:.1f}" y2="{y + 12}" stroke="{fam_fill}" stroke-width="2.8" stroke-linecap="round" opacity="0.88"/>'
            f'<circle cx="{dot_x:.1f}" cy="{y + 12}" r="4.8" fill="{fam_fill}" stroke="{tok("surface")}" stroke-width="1.5"/>'
            f"{outlier_xml}"
            f'<text x="{val_col_x}" y="{y + 16}" text-anchor="end" font-family="{mono_font}" font-size="11.5" font-weight="{weight}" fill="{tok("muted")}">{html.escape(val_text)}</text>'
            f'<rect x="{mqar_left}" y="{y + 5}" width="{mqar_right - mqar_left}" height="14" rx="4" fill="{tok("track")}"/>'
            f"{mqar_fill_xml}"
            f'<text x="{mqar_right + 10}" y="{y + 16}" text-anchor="start" font-family="{mono_font}" font-size="11.5" fill="{tok("mqar")}">{100 * r["mqar_acc"]:.1f}%</text>'
        )

    body.append("</svg>\n")
    return "\n".join(body)


def readme_leaderboard_block(bench: dict, atlas: dict, *, zh: bool) -> str:
    runs = sorted(bench["isoflop"]["results"], key=lambda r: (r["val_bpb"], r["preset"]))
    preset_meta = {p["name"]: p for p in atlas["presets"]}
    base = next(r for r in runs if r["preset"] == "dense_gqa")
    rank_map = {r["preset"]: idx for idx, r in enumerate(runs, 1)}

    top_runs = list(runs[:10])
    anchor_in_top = any(r["preset"] == base["preset"] for r in top_runs)

    def format_row(r: dict) -> str:
        rank = rank_map[r["preset"]]
        fam = preset_meta.get(r["preset"], {}).get("family", "others")
        en_n, zh_n, _ = FAMILY_TITLES.get(fam, (fam.replace("_", " ").title(), fam, "#525B68"))
        fam_label = zh_n if zh else en_n
        d_bpb = r["val_bpb"] - base["val_bpb"]
        anchor_tag = (" **基准锚点**" if zh else " **ANCHOR**") if r["preset"] == "dense_gqa" else ""
        run_url = observatory_link(zh=zh, hash_fragment=f"#benchmarks?sub=leaderboard&run={r['preset']}")
        return (
            f"| {rank} | [`{r['preset']}`]({run_url}){anchor_tag} | {fam_label} | "
            f"{r['val_bpb']:.3f} | {d_bpb:+.3f} | {100 * r['mqar_acc']:.1f}% | {100 * r['induction_acc']:.1f}% |"
        )

    table_rows = [format_row(r) for r in top_runs]
    if not anchor_in_top:
        omitted = max(0, rank_map[base["preset"]] - len(top_runs) - 1)
        if omitted:
            omitted_label = f"*略去 {omitted} 条*" if zh else f"*{omitted} runs omitted*"
            table_rows.append(f"| … | {omitted_label} | | | | | |")
        table_rows.append(format_row(base))

    if zh:
        lines = [
            f"> **范围说明**：以下 Top-10 摘要全部属于 **T0-v2 微型 CPU 合成参考基准**（{run_settings(bench, zh=True)}，非大规模 GPU 预训练排名），相对 `dense_gqa` 满足 `±1%` 预检与 `±2%` 累计 FLOPs 准入。\n",
            "| 排名 | 预设 | 家族 | Val BPB ↓ | Δ BPB | MQAR ↑ | 归纳 ↑ |",
            "|---:|---|---|---:|---:|---:|---:|",
            *table_rows,
            "",
            f"[全部 {len(runs)} 条 T0-v2 参考运行](docs/src/content/docs/zh-cn/results/leaderboard.md) · [在线文档]({DOCS_SITE}zh-cn/results/leaderboard/) · [实验台交互回放]({observatory_link(zh=True, hash_fragment='#benchmarks?sub=leaderboard')})",
        ]
    else:
        lines = [
            f"> **Scope note**: Top-10 summary from the **T0-v2 Micro-CPU Reference suite** ({run_settings(bench, zh=False)}, synthetic byte-token tasks — not large-scale GPU pretraining), gated within `±1%` preflight / `±2%` cumulative FLOPs against `dense_gqa`.\n",
            "| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ |",
            "|---:|---|---|---:|---:|---:|---:|",
            *table_rows,
            "",
            f"[Full {len(runs)}-run T0-v2 reference runs](docs/src/content/docs/results/leaderboard.md) · [Online Docs]({DOCS_SITE}results/leaderboard/) · [Interactive Results]({SITE}#benchmarks?sub=leaderboard)",
        ]
    return "\n".join(lines)


def readme_zoo_block(atlas: dict, *, zh: bool) -> str:
    by_family: dict[str, list[dict]] = {f: [] for f in FAMILY_ORDER}
    for p in atlas["presets"]:
        by_family.setdefault(p["family"], []).append(p)

    n_presets = len(atlas["presets"])
    header = (
        f"| 家族 | 数量 | 代表预设（全部 {n_presets} 项完整清单见文档） |"
        if zh
        else f"| Family | Count | Representative Presets (all {n_presets} in Docs) |"
    )
    rows = [header, "|---|---:|---|"]
    for fam in FAMILY_ORDER:
        items = by_family.get(fam, [])
        en_n, zh_n, _ = FAMILY_TITLES.get(fam, (fam.replace("_", " ").title(), fam, "#525B68"))
        label = zh_n if zh else en_n
        reps = " · ".join(f"`{p['name']}`" for p in items[:6])
        if len(items) > 6:
            reps += f" · (+{len(items) - 6})"
        rows.append(f"| **{label}** | {len(items)} | {reps} |")
    return "\n".join(rows)


API_DESC_ZH: dict[str, str] = {
    "Public API": "公共接口",
    "Composable configuration covering Axis 1–5 model structure & execution.": "覆盖第 1–5 轴模型结构与执行约束的可组合配置。",
    "Serialize this configuration to a JSON-compatible dictionary.": "将当前配置序列化为兼容 JSON 的字典。",
    "Reconstruct an `LMConfig` (or `PluginConfig`) from a mapping.": "从映射字典重建 `LMConfig`（或 `PluginConfig`）实例。",
    "Return a copy of this frozen configuration with updated fields.": "返回更新指定字段后的冻结配置副本。",
    "Validate configuration invariants and raise `ValueError` on invalid settings.": "校验配置不变量，若设置非法则抛出 `ValueError`。",
    "Return a frozen configuration with validated caller overrides.": "返回经合法性校验与覆盖合并的冻结配置。",
    "Construct a model from either a registered name or an explicit config.": "根据已注册预设名或显式配置对象构建模型。",
    "List preset names in stable alphabetical order, optionally by family.": "按稳定字母顺序返回预设名称列表（可按家族筛选）。",
    "Save model config, weights, and SHA-256 manifest atomically.": "原子写入模型配置、权重文件与 SHA-256 校验清单。",
    "Load a checksum-verified `ModularLM` saved by `save_pretrained`.": "加载由 `save_pretrained` 保存并经校验和验证的 `ModularLM`。",
    "Autoregressively decode continuation tokens from `input_ids`.": "基于 `input_ids` 自回归解码续写 Token 序列。",
    "Count stored, per-token active, and untied active-depth equivalents.": "统计存储参数量、单 Token 激活参数量及等效展开深度参数量。",
    "Save a ModularLM config, weights, and SHA-256 manifest atomically.": "原子写入 ModularLM 配置、权重与 SHA-256 校验清单。",
    "Load a ModularLM checkpoint saved by `save_pretrained`.": "加载由 `save_pretrained` 保存的 ModularLM 检查点。",
    "Retain non-core options in the config fingerprint, never in global state.": "将非核心插件选项保留在配置指纹中，而非全局状态。",
    "Read declarations without importing packages; reject ambiguous names.": "在不导入插件包的情况下读取声明并拒绝重名冲突。",
    "Import and cache hooks from one explicitly selected plugin.": "按显式选择的插件名导入并缓存其扩展钩子。",
    "Configure an LMConfig, or install hooks on a structurally compatible model.": "为 LMConfig 写入插件配置，或向结构兼容模型挂载钩子。",
    "Build a method without requiring registration in shared core files.": "无需修改共享核心注册表即可构建插件方法模型。",
    "Exercise shell shape, optimizer partition, fake backward and causal prefixes.": "全面校验外壳形状、优化器分组、伪反向与因果前缀不变性。",
    "Zero-hard-dependency EleutherAI `lm-evaluation-harness` compatible wrapper.": "零硬依赖的 EleutherAI `lm-evaluation-harness` 兼容评测适配器。",
    "Export an `LMConfig` into a HuggingFace-style config dictionary.": "将 `LMConfig` 导出为 HuggingFace 风格的配置字典。",
    "Return an isolated graph proof, amortizing updates after trace caching.": "返回隔离的 FakeTensor 计算图成本证明（含缓存摊销）。",
    "Calibrate only FFN/MoE width so FLOPs/token match the anchor within tolerance.": "仅校准 FFN/MoE 宽度，使单 Token FLOPs 在容差内对齐锚点。",
    "Calibrate compute to anchor and report SMELT triple-alignment gaps (FLOPs, Params, Cache).": "将算力校准至锚点并报告 SMELT 三重对齐差距（算力、参数、缓存）。",
    "Context manager attaching one or more specialist read-only monitors to a model.": "向模型挂载一个或多个只读专家监控探针的上下文管理器。",
    "Run direct unembedding LogitLens across every executed block slot.": "在每个实际执行的模块槽位上运行直接反嵌入 LogitLens。",
    "Freeze model weights and fit per-slot TunedLens translators by minimizing KL(p_final || p_layer).": "冻结模型权重并通过最小化 KL(p_final || p_layer) 拟合逐槽位 TunedLens 映射器。",
    "Probe every executed slot using fitted TunedLens translators.": "使用已拟合的 TunedLens 映射器探测每个执行槽位。",
    "Evaluate Coda early-exit readouts across every core loop pass.": "在每个核心循环轮次上评估 Coda 提前退出读出头。",
    "Compute real-model JLens exact VJP sensitivities and directional pushes per execution slot.": "计算真实模型每个执行槽位的 JLens 精确 VJP 敏感度与方向推动量。",
    "Inspect an LMConfig for known silent traps and ordering/stability hazards.": "检查 LMConfig 中已知的静默配置陷阱与数值稳定性隐患。",
    "Verify seeded forward/backward determinism and safetensors round-trip parity.": "校验固定随机种子的前向/反向确定性与 safetensors 往返一致性。",
    "Run environment checks, config trap linting, and public-hygiene verification.": "运行环境检查、配置陷阱扫描与公开仓库合规性核验。",
    "Check tracked and nonignored project text, or all project text without Git.": "检查受追踪与未忽略的项目文本（或无 Git 时的全部项目文本）以防隐私泄露。",
    "Composable causal language model combining attention, FFN, residual, loop, and memory axes.": "组合注意力、前馈、残差、循环与记忆轴的可组合因果语言模型。",
    "Partition all model parameters into optimizer role buckets.": "将全部模型参数按优化器角色桶进行划分。",
    "Return discovery errors recorded for unresolved `tinyarch_lab.methods` entry points.": "返回因未解析 `tinyarch_lab.methods` 入口点而记录的插件发现错误。",
    "Load a `save_pretrained` checkpoint and wrap it in `TinyArchEvalAdapter`.": "加载由 `save_pretrained` 保存的检查点并封装为 `TinyArchEvalAdapter`。",
    "Construct an adapter from an `lm_eval`-style `key=value,...` argument string.": "从 `lm_eval` 风格的 `key=value,...` 参数字符串构造评测适配器。",
    "Score conditional `(context, continuation)` log-likelihoods and exact greedy match.": "计算条件 `(context, continuation)` 对数似然得分与精确贪心匹配。",
    "Score full-text log-likelihood using sliding context windows preserving up to `max_length` tokens.": "使用最多保留 `max_length` 上下文 Token 的滑动窗口计算全文对数似然。",
    "Generate continuations up to stop strings using batched execution when kwargs match.": "在生成参数一致时批量执行直至命中止符的文本续写生成。",
    "Export the wrapped model's configuration as a `transformers.PretrainedConfig`.": "将所封装模型的配置导出为 `transformers.PretrainedConfig`。",
    "Build a `transformers.PretrainedConfig` when `transformers` is installed.": "在已安装 `transformers` 时构建对应的 `transformers.PretrainedConfig` 实例。",
    "Export an `LMConfig` as a `transformers.PretrainedConfig` when `transformers` is installed.": "在已安装 `transformers` 时将 `LMConfig` 导出为 `transformers.PretrainedConfig`。",
    "Check whether `config` satisfies `protocol` constraints and anchor FLOPs tolerance.": "检查 `config` 是否满足 `protocol` 约束及锚点算力容差。",
    "Verify seeded forward/backward determinism and checkpoint round-trip parity.": "校验固定随机种子的前向/反向确定性及检查点往返一致性。",
    "Verify determinism across representative dense, linear, MoE, and looped presets.": "在代表性稠密、线性、MoE 与循环预设上验证可复现确定性。",
}

CLI_DESC_ZH: dict[str, str] = {
    "ablate": "运行 CPU 消融实验套件",
    "audit": "审计模型 FLOPs、参数量与 KV/状态显存占用",
    "audit-run": "只读核验已完成的训练运行目录（不修改原目录）",
    "backends": "探测可选算子内核与加速器后端能力",
    "bench": "运行全部 6 项确定性微型基准测试套件",
    "calibrate": "校准预设宽度或深度以匹配锚点单 Token FLOPs",
    "check-public": "检查仓库文件是否包含私有信息或本地路径",
    "check-speedups": "验证 `--speedups` 加速模式的确定性数值一致性",
    "conjectures": "运行 CPU 假设验证实验室",
    "core-eval": "运行 CORE-22 评测或合成冒烟验证",
    "diagnose-run": "检查训练遥测日志与健康诊断历史",
    "diff": "对比 2 到 3 个预设的架构轴、修饰算子与审计成本",
    "dlm-demo": "运行多轮 AR 与扩散语言模型（DLM）对照实验",
    "doctor": "诊断配置陷阱、运行环境与公开仓库合规性",
    "eval": "评测已校验的模型检查点",
    "export-run": "创建或核验不可变公开实验结果账本",
    "export-site": "导出基准评测与架构图谱 JSON 数据",
    "generate": "使用参考解码器生成 Token ID 序列",
    "gym-demo": "提交受限微型运行并核验签名证据回执",
    "gym-serve": "启动 TinyArch Lab Arena 的 MCP stdio 或 HTTP 服务端",
    "gym-trial": "基于 TOML 会话配置启动端到端 Agent Arena 实验",
    "gym-verify-submission": "离线校验导出的 Arena 提交包、轨迹回放与条目卡",
    "lenses": "运行四合一机理探针（LogitLens、TunedLens、CodaLens、JLens）",
    "list": "列出已注册架构预设",
    "megatron-export": "为预设或配置导出 Megatron-Core TransformerConfig 配方",
    "merge-checkpoints": "使用 WSMCheckpointMerger 合并已校验检查点",
    "model": "模型预设、对比、插件与脚手架子命令组",
    "monitor": "运行可插拔专家监控组件或检查训练运行目录",
    "multimodal-demo": "运行轻量多模态前缀嵌入验证",
    "mup-check": "运行 μP / 标准参数化（SP）宽度缩放坐标检查",
    "new-method": "生成零侵入式方法插件脚手架",
    "parallelism": "解析式 TP/PP/EP/CP/FSDP 多维并行规划器",
    "parity": "验证 FP32 分块与递归前向及批次不变性数值一致",
    "plugins": "列出方法插件元数据",
    "prepare": "生成合成分片、校验本地数据或输出锁定 Climbmix 清单",
    "rl-demo": "运行 RLVR 训练-推理对齐对照实验",
    "roofline": "解析式推理 Roofline 性能建模（非实测基准）",
    "systems": "系统 Roofline、并行规划、缩放与后端子命令组",
    "throughput": "测量本机合成微吞吐量（不代表集群实测耗时）",
    "train": "运行可断点续训的模型训练",
    "transfer-diag": "针对 T1-Bridge/T2 遥测的严格闭环（n>=5）跨尺度 Spearman 秩反转诊断",
    "universal-fit": "拟合通用缩放律坍缩轨迹与配套步长 LR/WD 缩放规则",
}

CLI_OPT_HELP_ZH: dict[str, str] = {
    "Server transport mode": "服务端传输模式（stdio 或 http）",
    "Loopback HTTP bind host": "回环 HTTP 监听地址",
    "HTTP port (0 chooses an ephemeral port)": "HTTP 监听端口（0 表示自动分配临时端口）",
    "SQLite ledger and Arena store path": "SQLite 账本与竞技场状态库路径",
    "Default Arena execution profile": "默认竞技场执行档位",
    "Optional GPU or TPU resource manifest JSON": "可选的 GPU 或 TPU 资源清单 JSON 文件",
    "Optional tokenized dataset directory": "可选的已分词分片数据集目录",
    "Optional explicit HTTP bearer token": "可选的显式 HTTP Bearer 认证令牌",
    "Sandbox isolation mode": "沙箱隔离后端模式",
    "TOML session config path": "TOML 会话配置文件路径",
    "Inspect resolved trial configuration without running": "仅预览解析后的试验配置但不实际启动执行",
    "Override execution profile": "覆盖默认的执行档位",
    "Directory for trial ledger and artifacts": "保存试验账本与产物的输出目录",
    "Override coding-agent command": "覆盖配置中的 Coding Agent 启动命令",
    "Path to submission bundle, trajectory, or card JSON": "待校验的提交包、轨迹或条目卡 JSON 路径",
    "Optional HMAC secret key for bundle verification": "用于签名校验的可选 HMAC 密钥",
    "Account for activation checkpointing": "在显存估算中计入激活重计算开销",
    "Active parameters in billions": "激活参数量（单位：十亿 / B）",
    "Also verify run audit integrity": "同时校验训练运行审计完整性",
    "Anchor preset name": "参考锚点预设名称",
    "Attention/cache layout family": "注意力 / KV 缓存布局家族",
    "Benchmark tier label (e.g. T0)": "基准层级标签（例如 T0）",
    "CP parallelism degree": "上下文并行（CP）度",
    "Checkpoint directory or file": "检查点目录或文件路径",
    "Checkpoint interval in steps (default: 10)": "检查点保存间隔步数（默认：10）",
    "Checkpoint paths to merge": "待合并的检查点路径列表",
    "Comma-separated monitor names (moe, loop, depth_residual, mixers, precision_rlvr) or 'all'": "逗号分隔的监控组件名（moe、loop、depth_residual、mixers、precision_rlvr）或 'all'",
    "Comma-separated one-based TPU steps or inclusive ranges to trace (default: all)": "逗号分隔的从 1 开始的 TPU 追踪步数或闭区间（默认：all）",
    "Comma-separated token IDs": "逗号分隔的输入 Token ID 列表",
    "Comma-separated tracking backends": "逗号分隔的实验追踪后端",
    "Companion horizon LR/WD scaling rule": "配套训练时程的 LR/WD 缩放规则",
    "Compute precision": "计算数值精度",
    "Config JSON file to diagnose": "待诊断的配置 JSON 文件路径",
    "Verify seeded forward/backward determinism and checkpoint round-trip parity": "校验固定随机种子的前向/反向确定性及检查点往返一致性",
    "Run determinism checks across representative dense, linear, MoE, and looped presets": "在代表性稠密、线性、MoE 与循环预设上运行确定性检查",
    "Preset list for --determinism-suite or multi-preset --determinism": "供 `--determinism-suite` 或多预设 `--determinism` 使用的预设列表",
    "Fail determinism check if safetensors is not installed": "若未安装 `safetensors` 则令确定性检查失败",
    "Construct model on meta device before sharding": "在分片前先于 meta 设备构建模型",
    "Context-parallel communication mode": "上下文并行通信模式",
    "Dataset source": "数据集来源",
    "Decoupled weight decay coefficient (default: 0.01)": "解耦权重衰减系数（默认：0.01）",
    "Diagnose all registered presets": "诊断所有已注册预设",
    "Directory containing binary token shards": "包含二进制 Token 分片的目录",
    "Directory with CORE-22 task files": "包含 CORE-22 任务文件的目录",
    "Distributed rank for --run-dir inspection": "用于检查 `--run-dir` 的分布式进程号（rank）",
    "EP parallelism degree": "专家并行（EP）度",
    "Emit machine-readable JSON output (shorthand for --format json)": "输出机器可读 JSON（`--format json` 简写）",
    "Enable bfloat16 mixed-precision compute": "启用 bfloat16 混合精度计算",
    "Enable bounded per-arm HPO sweep": "启用受限单臂超参数搜索",
    "Enable transformer block activation checkpointing (default: False)": "启用 Transformer 块激活重计算（默认：False）",
    "End-of-sequence token ID for varlen document boundaries": "用于变长文档边界隔离的结束符 Token ID",
    "Enforce full configured sequence length": "强制要求按完整配置序列长度评测",
    "Enforce strict triple alignment": "强制要求严格三重对齐",
    "Evaluation PRNG seed": "评测伪随机种子",
    "Evaluation batch size": "评测批大小",
    "Evaluation data source": "评测数据源",
    "Execution backend (default: auto-detected)": "执行后端（默认：自动探测）",
    "Existing training run directory to inspect": "待检查的已有训练运行目录",
    "Explicit decay phase steps for WSD schedules": "WSD 学习率调度的显式衰减阶段步数",
    "Export FP32 recipe instead of bf16": "导出 FP32 配方而非 bf16",
    "Filter plugins by exact plugin name": "按精确插件名过滤插件列表",
    "Filter presets by architecture family": "按架构家族过滤预设列表",
    "Fraction of batches using intra-document causal masks": "使用文档内因果掩码的批次比例",
    "Generate contract and cost-audit pytest smoke test": "同步生成插件契约与算力审计 pytest 冒烟测试",
    "Global batch size in tokens": "全局批大小（按 Token 数计）",
    "Global gradient L2 norm clip threshold (default: 1.0)": "全局梯度 L2 范数裁剪阈值（默认：1.0）",
    "Gradient accumulation micro-steps per optimizer step (default: 1)": "每次优化器更新的梯度累积微步数（默认：1）",
    "Hardware profile ID": "硬件规格配置 ID",
    "Head dimension": "注意力头维度",
    "Health alert policy": "健康告警策略",
    "Human-readable ledger title": "人类可读的结果账本标题",
    "Human-readable run name for experiment trackers": "实验追踪器显示的可读运行名称",
    "Immutable run ledger ID": "不可变运行账本唯一标识 ID",
    "Include extended suites with --all": "配合 `--all` 一并运行扩展消融套件",
    "Include full optimizer and ATen op breakdowns in table mode": "在表格模式下输出完整优化器与 ATen 算子分解",
    "Include real DepthBench probe": "包含真实 DepthBench 深度探测",
    "Inference batch size": "推理批大小",
    "Initialize weights from an existing checkpoint": "从已有检查点初始化模型权重",
    "Input directory for local validation": "本地数据校验输入目录",
    "Input scaling trajectory JSON file": "输入的缩放律轨迹 JSON 文件路径",
    "Internal health telemetry interval; 0 disables (default: 0)": "内部健康遥测采样间隔；0 表示关闭（默认：0）",
    "Internal telemetry collection detail profile (default: core)": "内部遥测采集细粒度档案（默认：core）",
    "JSON file of cross-scale source/target scores": "包含跨尺度源/目标得分的 JSON 文件路径",
    "Kernel speedup mode (default: none)": "算子加速模式（默认：none）",
    "LR schedule assumed in trajectory fit": "轨迹拟合假定的学习率衰减调度",
    "Learning-rate decay schedule (default: cosine)": "学习率衰减调度策略（默认：cosine）",
    "Lens mode": "探针模式",
    "Linear warmup steps (default: 5)": "线性预热步数（默认：5）",
    "List core and extended ablation suite names": "列出核心及扩展消融实验套件名称",
    "List core and frontier conjecture lab IDs": "列出核心与前沿假设验证实验室 ID",
    "Long-context probe mode": "长上下文探测模式",
    "Lowercase snake_case plugin identifier": "小写 snake_case 格式的插件标识符",
    "Maximum shard documents to evaluate": "最大评测分片文档数",
    "Maximum tokens to generate": "最多生成的 Token 数",
    "Measure forward pass only": "仅测量前向传播耗时",
    "Metric logging interval in steps (default: 1)": "指标日志记录间隔步数（默认：1）",
    "Micro-batch size": "微批大小",
    "Minimum LR ratio at end of decay schedule": "衰减结束时的最小学习率比例",
    "Minimum Spearman rho threshold": "最小 Spearman 等级相关系数阈值",
    "MuonClip attention logit threshold tau; 0 disables (default: 0.0)": "MuonClip 注意力 Logit 阈值 tau；0 表示关闭（默认：0.0）",
    "Number of KV heads": "KV 头数",
    "Number of query heads": "Query 头数",
    "Number of transformer layers": "Transformer 层数",
    "Optimizer family or hybrid matrix/AdamW split across 41 core + 21 frontier optimizers (default: adamw)": "优化器家族或矩阵/AdamW 混合拆分方案（覆盖 41 核心 + 21 前沿优化器，默认：adamw）",
    "Optimizer state memory profile": "优化器状态显存模型档案",
    "Optional output JSON path": "可选输出 JSON 文件路径",
    "Optional path to write audit report JSON": "可选写入审计报告 JSON 的输出路径",
    "Optional positive weights per checkpoint": "可选各检查点的正权重",
    "Optional separate LR for AdamW-protected parameter roles": "为 AdamW 保护参数角色单独指定学习率",
    "Optional third preset name to compare": "可选的第三个待对比预设名称",
    "Optional token cap": "可选 Token 总数上限",
    "Output JSON path": "输出 JSON 文件路径",
    "Output checkpoint file or directory": "合并后检查点的输出文件或目录",
    "Output directory": "输出目录",
    "Output directory for TPU XProf traces": "TPU XProf 性能剖析输出目录",
    "Output directory for run ledger": "运行结果账本输出目录",
    "Output format (auto: table on TTY or for list, json when piped)": "输出格式（auto：终端与 list 默认表格，管道自动 JSON）",
    "Output log-Z stabilization auxiliary loss weight (default: 0.0)": "输出 log-Z 稳定辅助损失权重（默认：0.0）",
    "Override RoPE base frequency theta": "覆盖 RoPE 基础频率 theta",
    "Override YaRN context scaling factor": "覆盖 YaRN 上下文缩放因子",
    "Override cp": "覆盖上下文并行度 cp",
    "Override d-model": "覆盖模型隐藏维度 d-model",
    "Override ep": "覆盖专家并行度 ep",
    "Override global-batch-tokens": "覆盖全局批 Token 数",
    "Override gpus-per-node": "覆盖单节点 GPU 数",
    "Override n-gpus": "覆盖总 GPU 数",
    "Override n-heads": "覆盖 Query 头数",
    "Override n-kv-heads": "覆盖 KV 头数",
    "Override n-layers": "覆盖模型层数",
    "Override pp": "覆盖流水线并行度 pp",
    "Override preset model width (d_model)": "覆盖预设模型宽度（d_model）",
    "Override preset sequence length": "覆盖预设序列长度",
    "Override seq-len": "覆盖序列长度 seq-len",
    "Override sequence length for cost trace": "覆盖算力追踪使用的序列长度",
    "Override tp": "覆盖张量并行度 tp",
    "PP parallelism degree": "流水线并行（PP）度",
    "PRNG seed": "伪随机种子",
    "PRNG seed for model init and synthetic data (default: 42)": "模型初始化与合成数据伪随机种子（默认：42）",
    "PRNG seed for sampling": "采样伪随机种子",
    "Parallel worker processes": "并行工作进程数",
    "Parent directory for plugin package": "插件包的父目录路径",
    "Path to a serialized LMConfig JSON file": "序列化的 LMConfig JSON 配置文件路径",
    "Path to audit-run JSON output": "`audit-run` 输出的 JSON 报告路径",
    "Path to local site config JSON (runtime/cache roots)": "本地站点配置 JSON 路径（运行时/缓存根目录）",
    "Path to multi-source data mix JSON manifest": "多源数据配比 JSON 清单路径",
    "Peak learning rate for primary/matrix parameters (default: 1e-3)": "主参数/矩阵参数峰值学习率（默认：1e-3）",
    "Per-rank micro-batch size (default: 8)": "单卡微批大小（默认：8）",
    "Persist step checkpoints to disk (default: True)": "将步级检查点持久化到磁盘（默认：True）",
    "Persistent XLA compilation cache directory": "持久化 XLA 编译缓存目录",
    "Plugin extension hook type": "插件扩展钩子类型",
    "Populate architecture geometry from a registered preset": "从已注册预设填充架构几何参数",
    "Populate model dimensions from a registered preset": "从已注册预设填充模型维度参数",
    "Preset name": "预设名称",
    "Preset name for live forward monitoring": "用于实时前向监控的预设名称",
    "Preset name for muP/SP coordinate check": "用于 μP/SP 坐标检查的预设名称",
    "Preset name to diagnose": "待诊断的预设名称",
    "Preset name when no checkpoint is supplied": "未提供检查点时使用的预设名称",
    "Preset to export": "待导出的预设名称",
    "Probe sequence length": "探测序列长度",
    "Project name for experiment trackers (default: tinyarch-lab)": "实验追踪器项目名（默认：tinyarch-lab）",
    "RLVR policy optimization algorithm": "RLVR 策略优化算法",
    "Rank higher metric values first": "按指标值从高到低排序",
    "Reference anchor preset (default: dense_gqa)": "参考锚点预设（默认：dense_gqa）",
    "Registered method or preset ID": "已注册方法或预设 ID",
    "Registered preset or plugin name (default: dense_gqa)": "已注册预设或插件名称（默认：dense_gqa）",
    "Relative FLOPs/token calibration tolerance": "单 Token FLOPs 相对校准容差",
    "Repository root directory": "仓库根目录路径",
    "Repository root for --check": "执行 `--check` 校验的仓库根目录",
    "Require unknown_ops == {} under cost tracing during --audit": "在 `--audit` 算力追踪期间强制要求 `unknown_ops == {}`",
    "Resume policy: auto, never, or explicit checkpoint path (default: auto)": "断点续训策略：auto、never 或指定检查点路径（默认：auto）",
    "Run MQAR and induction probes": "运行 MQAR 召回与归纳探针",
    "Run a single lab by ID": "按 ID 运行单个验证实验室",
    "Run a single suite by ID": "按 ID 运行单个消融套件",
    "Run admission mode: research allows diagnostics; formal enforces full audit (default: research)": "运行准入模式：research 允许诊断；formal 强制完整审计（默认：research）",
    "Run all registered ablate": "运行全部已注册消融实验套件",
    "Run all registered conjectures": "运行全部已注册假设验证实验室",
    "Run built-in synthetic scaling family demo": "运行内置合成缩放律族演示",
    "Run diagnostic evaluation audits": "运行诊断性评测审计",
    "Run directory to export into a sealed ledger": "待导出为封装账本的训练运行目录",
    "Run fast synthetic smoke evaluation": "运行快速合成冒烟评测",
    "Run generative exact-match evaluation": "运行生成式精确匹配（EM）评测",
    "Run long-context needle/multikey evaluation": "运行长上下文大海捞针/多键检索评测",
    "Run output directory for checkpoints, metrics, and audit provenance": "检查点、指标与审计溯源输出目录",
    "Run reduced-step demo": "运行精简步数演示",
    "Run reduced-step fast export": "运行精简步数快速导出",
    "Run reduced-step smoke benchmark": "运行精简步数冒烟基准测试",
    "Run reduced-step smoke demo": "运行精简步数冒烟演示",
    "Sampling temperature (0 for greedy)": "采样温度（0 表示贪心解码）",
    "Second preset name to compare": "第二个待对比预设名称",
    "Seed used with --determinism": "配合 `--determinism` 使用的随机种子",
    "Sequence length": "序列长度",
    "Sequence length override": "覆盖序列长度",
    "Sequence length override for cost comparison": "覆盖用于成本对比的序列长度",
    "Sequence packing mode across documents (default: concat)": "跨文档序列打包模式（默认：concat）",
    "Serialized LMConfig JSON to export": "待导出的序列化 LMConfig JSON 路径",
    "Shard binary integer dtype": "分片二进制整数数据类型",
    "Shard directory layout": "分片目录布局方式",
    "Soft wallclock limit in hours for clean preemption pause": "用于平滑抢占暂停的软运行时长上限（小时）",
    "Specific distributed rank to inspect": "指定待检查的分布式进程号（rank）",
    "Speedup mode to verify": "待校验的算子加速模式",
    "SwanLab tracking mode": "SwanLab 追踪模式",
    "Synthetic rollout-policy mismatch noise": "合成 rollout 与策略分布失配噪声强度",
    "TP parallelism degree": "张量并行（TP）度",
    "TPU FSDP sharding degree; 0 disables (default: 0)": "TPU FSDP 分片度；0 表示禁用（默认：0）",
    "Target TPU chip profile for XLA compilation (default: v6e)": "用于 XLA 编译的目标 TPU 芯片型号（默认：v6e）",
    "Target architecture family": "目标架构家族",
    "Timed steps": "计时步数",
    "Token count for synthetic shards": "合成分片的 Token 总数",
    "Token dtype for binary shards (auto-detected if omitted)": "二进制分片的 Token 数据类型（省略时自动探测）",
    "Token position for JLens Jacobian probe": "JLens Jacobian 探针的目标 Token 位置",
    "Tokenizer mode for shard preparation (default: byte)": "分片准备使用的分词器模式（默认：byte）",
    "Top-k predicted tokens per layer": "每层返回的 Top-k 预测 Token 数",
    "Total optimizer steps to execute (default: 60)": "执行的总优化器更新步数（默认：60）",
    "Total parameters in billions": "总参数量（单位：十亿 / B）",
    "Training data source (default: synthetic)": "训练数据源（默认：synthetic）",
    "Training run directory": "训练运行目录",
    "Training run directory (flag form)": "训练运行目录（参数选项形式）",
    "TunedLens fitting steps": "TunedLens 拟合训练步数",
    "UTF-8 prompt string for byte-level generation": "字节级生成的 UTF-8 提示词字符串",
    "Use DualPipe bidirectional pipeline schedule": "使用 DualPipe 双向流水线调度",
    "Use fast micro-step settings": "使用快速微步数配置",
    "Validate every plugin contract": "校验全部插件契约规范",
    "Validate/plan without writing shards": "仅校验与规划，不写出分片文件",
    "Validation evaluation interval in steps (default: 10)": "验证集评测间隔步数（默认：10）",
    "Verification steps": "验证步数",
    "Verified checkpoint path": "已校验的检查点路径",
    "Verify all committed public evidence ledgers": "校验全部已提交的公开证据账本",
    "Verify ledger seals and schema integrity without re-tracing model costs": "仅校验账本封装签名与 Schema 完整性，不重跑模型算力追踪",
    "Verify seeded forward/backward determinism and safetensors round-trip parity": "校验固定种子的前向/反向确定性与 safetensors 往返一致性",
    "Vocabulary size for synthetic shards": "合成分片词表大小",
    "WSM trailing checkpoint merge window; 0 disables (default: 0)": "WSM 尾部检查点合并窗口；0 表示关闭（默认：0）",
    "Weights & Biases sync mode": "Weights & Biases 同步模式",
    "Width/aspect scaling rule for matrix optimizers": "矩阵优化器的宽度/纵横比缩放规则",
}


def _normalize_doc_summary(text: str) -> str:
    cleaned = re.sub(r"``([^`]+)``", r"`\1`", text)
    return cleaned.replace("\r", " ").replace("\n", " ").strip()


def _md_cell(text: str) -> str:
    return _normalize_doc_summary(text).replace("|", "\\|")


def _format_ast_signature(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    qualname: str,
    is_method: bool,
) -> str:
    """Format a pure-AST callable signature including defaults, posonly `/`, and `*`/`**`."""
    args_node = node.args
    positional = list(args_node.posonlyargs) + list(args_node.args)
    n_posonly = len(args_node.posonlyargs)
    n_no_default = len(positional) - len(args_node.defaults)
    params: list[str] = []
    posonly_emitted = 0
    for idx, arg in enumerate(positional):
        default_idx = idx - n_no_default
        default_expr = args_node.defaults[default_idx] if default_idx >= 0 else None
        if is_method and idx == 0 and arg.arg in ("self", "cls"):
            continue
        piece = ast.unparse(arg)
        if default_expr is not None:
            piece += f" = {ast.unparse(default_expr)}"
        params.append(piece)
        if idx < n_posonly:
            posonly_emitted += 1
        if idx + 1 == n_posonly and posonly_emitted > 0:
            params.append("/")
    if args_node.vararg is not None:
        params.append("*" + ast.unparse(args_node.vararg))
    elif args_node.kwonlyargs:
        params.append("*")
    for kw_arg, kw_def in zip(args_node.kwonlyargs, args_node.kw_defaults):
        piece = ast.unparse(kw_arg)
        if kw_def is not None:
            piece += f" = {ast.unparse(kw_def)}"
        params.append(piece)
    if args_node.kwarg is not None:
        params.append("**" + ast.unparse(args_node.kwarg))
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    if is_method:
        return f"{qualname}({', '.join(params)}){ret}"
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    return f"{prefix}{qualname}({', '.join(params)}){ret}"


def _extract_ast_signatures(rel_path: str, symbol_names: tuple[str, ...]) -> list[tuple[str, str, str]]:
    """Extract pure-AST signatures and first-line docstrings without importing torch/numpy."""
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
    sym_map: dict[str, tuple[str, str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in symbol_names:
            raw_doc = ast.get_docstring(node) or ""
            doc = raw_doc.splitlines()[0].strip() if raw_doc else ""
            sym_map[node.name] = (_format_ast_signature(node, qualname=node.name, is_method=False), doc)
        elif isinstance(node, ast.ClassDef):
            if node.name in symbol_names:
                raw_doc = ast.get_docstring(node) or ""
                doc = raw_doc.splitlines()[0].strip() if raw_doc else ""
                sym_map[node.name] = (f"class {node.name}", doc)
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qual = f"{node.name}.{sub.name}"
                    if qual in symbol_names:
                        raw_doc = ast.get_docstring(sub) or ""
                        doc = raw_doc.splitlines()[0].strip() if raw_doc else ""
                        sym_map[qual] = (_format_ast_signature(sub, qualname=qual, is_method=True), doc)
    out: list[tuple[str, str, str]] = []
    for sym in symbol_names:
        if sym in sym_map:
            sig, doc = sym_map[sym]
            out.append((sym, sig, doc))
    return out


def api_reference_page(*, zh: bool) -> str:
    """Generate Python API reference directly via AST inspection (zero torch/numpy imports)."""
    title = "Python API 参考手册" if zh else "Python API Reference"
    desc = (
        "从 TinyArch Lab 源码 AST 自动提取的顶层公共 API、模型序列化、评估适配器与审计诊断接口索引。"
        if zh
        else "AST-extracted reference for TinyArch Lab top-level Python exports, serialization, eval interop, and diagnostics."
    )
    sections = [
        (
            "Model Configuration, Serialization & Generation",
            "模型配置、安全序列化与自回归生成",
            [
                (
                    "tinyarch_lab/models/config.py",
                    (
                        "LMConfig",
                        "LMConfig.to_dict",
                        "LMConfig.from_dict",
                        "LMConfig.with_updates",
                        "LMConfig.validate",
                    ),
                ),
                ("tinyarch_lab/models/registry.py", ("get_preset", "build_model", "list_presets")),
                (
                    "tinyarch_lab/models/lm.py",
                    (
                        "ModularLM",
                        "ModularLM.save_pretrained",
                        "ModularLM.from_pretrained",
                        "ModularLM.generate",
                        "ModularLM.parameter_groups_by_role",
                        "ModularLM.count_params",
                    ),
                ),
                ("tinyarch_lab/models/serialization.py", ("save_pretrained", "load_pretrained")),
            ],
        ),
        (
            "Method Plugins & Ecosystem Interoperability",
            "方法插件发现与生态互操作",
            [
                (
                    "tinyarch_lab/models/plugins.py",
                    (
                        "PluginConfig",
                        "discover_plugins",
                        "discover_plugin_errors",
                        "load_plugin",
                        "apply_plugin",
                        "build_plugin_model",
                        "validate_plugin_contract",
                    ),
                ),
                (
                    "tinyarch_lab/interop/lm_eval_adapter.py",
                    (
                        "TinyArchEvalAdapter",
                        "TinyArchEvalAdapter.from_pretrained",
                        "TinyArchEvalAdapter.create_from_arg_string",
                        "TinyArchEvalAdapter.loglikelihood",
                        "TinyArchEvalAdapter.loglikelihood_rolling",
                        "TinyArchEvalAdapter.generate_until",
                        "TinyArchEvalAdapter.to_hf_config",
                        "to_hf_config",
                        "to_hf_config_dict",
                    ),
                ),
            ],
        ),
        (
            "Compute Protocol, Diagnostics & Determinism Checks",
            "算力协议、机理诊断与确定性校验",
            [
                ("tinyarch_lab/protocol/compute.py", ("audit_model_cost",)),
                (
                    "tinyarch_lab/protocol/calibrate.py",
                    ("calibrate_to_anchor", "admit_config", "calibrate_triple_aligned"),
                ),
                ("tinyarch_lab/diagnostics/monitors/suite.py", ("MonitorSuite",)),
                (
                    "tinyarch_lab/diagnostics/lenses.py",
                    (
                        "probe_logit_lens",
                        "fit_tuned_lens",
                        "probe_tuned_lens",
                        "probe_coda_lens",
                        "probe_jacobian_lens",
                    ),
                ),
                (
                    "tinyarch_lab/checks/doctor.py",
                    ("diagnose_config", "check_determinism", "check_determinism_suite", "run_doctor"),
                ),
                ("tinyarch_lab/checks/public.py", ("check_public_repo",)),
            ],
        ),
    ]
    lines = [
        f"---\ntitle: {title}\ndescription: {desc}\n---\n",
        (
            "本页面由 `docs/scripts/generate.py` 直接解析仓库源码 AST 自动生成（零 `torch` 运行时依赖）。冷导入 `import tinyarch_lab` 保持零 `torch` / `numpy` 开销。\n"
            if zh
            else "This reference is generated directly from repository source ASTs by `docs/scripts/generate.py`. Cold `import tinyarch_lab` triggers lazy resolution without eagerly importing `torch` or `numpy`.\n"
        ),
        "## 顶层延迟导出 (`from tinyarch_lab import ...`)\n"
        if zh
        else "## Top-Level Lazy Exports (`from tinyarch_lab import ...`)\n",
        ("| 符号 | 源模块 | 说明 |" if zh else "| Symbol | Source Module | Summary |"),
        "|---|---|---|",
    ]
    init_tree = ast.parse((ROOT / "tinyarch_lab/__init__.py").read_text(encoding="utf-8"))
    export_pairs: list[tuple[str, str]] = []
    for node in init_tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_LAZY_EXPORTS":
            if isinstance(node.value, ast.Dict):
                for k_node, v_node in zip(node.value.keys, node.value.values):
                    if isinstance(k_node, ast.Constant) and isinstance(v_node, ast.Tuple) and len(v_node.elts) == 2:
                        mod_val = ast.literal_eval(v_node.elts[0])
                        export_pairs.append((str(k_node.value), str(mod_val)))
    for sym, mod in export_pairs:
        summary_txt = "延迟导出公共入口" if zh else "Lazy top-level export"
        lines.append(f"| `{sym}` | `{mod}` | {summary_txt} |")
    lines.append("")

    for en_h, zh_h, file_groups in sections:
        lines.append(f"## {zh_h if zh else en_h}\n")
        if zh:
            lines.append("| 符号 | 签名 | 源文件 | 说明 |")
        else:
            lines.append("| Symbol | Signature | Module | Summary |")
        lines.append("|---|---|---|---|")
        for rel_file, names in file_groups:
            for sym, sig, doc in _extract_ast_signatures(rel_file, names):
                norm_doc = _normalize_doc_summary(doc or "Public API")
                if zh:
                    if norm_doc not in API_DESC_ZH:
                        raise ValueError(f"Missing Chinese translation in API_DESC_ZH for {sym}: {norm_doc!r}")
                    doc_cell = _md_cell(API_DESC_ZH[norm_doc])
                else:
                    doc_cell = _md_cell(norm_doc)
                sig_cell = _md_cell(sig)
                lines.append(f"| `{sym}` | `{sig_cell}` | `{rel_file}` | {doc_cell} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _format_cli_positional(act: argparse.Action) -> str:
    label = act.metavar if isinstance(act.metavar, str) else act.dest
    if act.nargs in ("?", "*"):
        return f"[{label}]"
    if act.nargs == "+":
        return f"<{label}...>"
    return f"<{label}>"


def _format_cli_default(act: argparse.Action) -> str:
    if act.default is argparse.SUPPRESS or act.default is None:
        return "—"
    if isinstance(act.default, Path):
        return f"`{act.default.as_posix()}`"
    if isinstance(act.default, str) and act.default == "":
        return '`""`'
    return f"`{act.default}`"


def _format_cli_choices(act: argparse.Action, *, zh: bool = False) -> str:
    del zh
    if not act.choices or isinstance(act.choices, dict):
        return "—"
    items = [str(c) for c in act.choices]
    return ", ".join(f"`{c}`" for c in items)


def cli_reference_page(*, zh: bool) -> str:
    """Generate CLI command reference directly from argparse parser (zero torch/numpy imports)."""
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from tinyarch_lab.cli.commands import build_parser

    parser = build_parser()
    title = "CLI 命令参考手册" if zh else "CLI Command Reference"
    desc = (
        "从 tinyarch_lab.cli.commands.build_parser() 自动提取的全部子命令、分组与完整参数选项说明。"
        if zh
        else "Auto-generated reference for all TinyArch Lab CLI subcommands, groups, positional arguments, and flags extracted from build_parser()."
    )
    lines = [
        f"---\ntitle: {title}\ndescription: {desc}\n---\n",
        (
            "所有子命令均支持 `python3 -m tinyarch_lab <command>` 或已安装的 `tinyarch-lab <command>`，在终端默认渲染人类可读表格并在管道重定向时自动输出 JSON（可通过 `--json` / `--format` 显式控制）。\n"
            if zh
            else "Run via `python3 -m tinyarch_lab <command>` or installed console script `tinyarch-lab <command>`. Outputs format as clean terminal tables on TTYs and machine-readable JSON on pipes (or via `--json` / `--format`).\n"
        ),
        "## 全局与通用标志\n" if zh else "## Global Invocation\n",
        "```bash\ntinyarch-lab --help\ntinyarch-lab --version\ntinyarch-lab <command> --help\n```\n",
        "## 全部子命令索引\n" if zh else "## All Top-Level Commands\n",
        "| 命令 | 说明 | 位置参数与主要选项 |" if zh else "| Command | Help | Arguments & Primary Flags |",
        "|---|---|---|",
    ]
    subparsers_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    choices: dict[str, argparse.ArgumentParser] = subparsers_actions[0].choices if subparsers_actions else {}
    action_help: dict[str, str] = {}
    for action in subparsers_actions[0]._choices_actions if subparsers_actions else ():
        action_help[action.dest] = action.help or ""

    if zh:
        missing_cmds = sorted(set(choices) - set(CLI_DESC_ZH))
        if missing_cmds:
            raise ValueError(f"Missing Chinese CLI translations in CLI_DESC_ZH: {missing_cmds}")

    detailed_cmds: list[tuple[str, list[argparse.Action], list[argparse.Action]]] = []
    for name in sorted(choices):
        sub = choices[name]
        help_txt = _md_cell(CLI_DESC_ZH[name] if zh else action_help.get(name, ""))
        pos_actions = [
            act for act in sub._actions if not act.option_strings and not isinstance(act, argparse._SubParsersAction)
        ]
        opt_actions = [act for act in sub._actions if act.option_strings and "-h" not in act.option_strings]
        arg_tokens = [f"`{_format_cli_positional(act)}`" for act in pos_actions]
        arg_tokens.extend(f"`{act.option_strings[0]}`" for act in opt_actions[:6])
        args_cell = ", ".join(arg_tokens)
        if opt_actions:
            if len(opt_actions) > 6:
                more_link = (
                    f"[全量 {len(opt_actions)} 项 ↓](#cmd-{name})"
                    if zh
                    else f"[all {len(opt_actions)} below ↓](#cmd-{name})"
                )
            else:
                more_link = f"[参数详情 ↓](#cmd-{name})" if zh else f"[details ↓](#cmd-{name})"
            args_cell = f"{args_cell} ({more_link})"
            detailed_cmds.append((name, pos_actions, opt_actions))
        lines.append(f"| `tinyarch-lab {name}` | {help_txt} | {args_cell or '—'} |")
    lines.append("")
    lines.append("## 分组命令入口（`model` / `systems`）\n" if zh else "## Grouped Subcommands (`model` / `systems`)\n")
    lines.append(
        "| 分组入口 | 等价直达命令 | 说明 |" if zh else "| Grouped Command | Direct Equivalent | Description |"
    )
    lines.append("|---|---|---|")
    for grp_name, mapping in (
        (
            "model",
            (("model list", "list"), ("model diff", "diff"), ("model plugins", "plugins"), ("model new", "new-method")),
        ),
        (
            "systems",
            (
                ("systems roofline", "roofline"),
                ("systems parallelism", "parallelism"),
                ("systems mup", "mup-check"),
                ("systems scaling-fit", "universal-fit"),
                ("systems transfer", "transfer-diag"),
                ("systems megatron-export", "megatron-export"),
                ("systems backends", "backends"),
            ),
        ),
    ):
        for grp_cmd, direct_cmd in mapping:
            if zh:
                if direct_cmd not in CLI_DESC_ZH:
                    raise ValueError(f"Missing grouped CLI translation in CLI_DESC_ZH for: {direct_cmd}")
                grp_desc = _md_cell(CLI_DESC_ZH[direct_cmd])
            else:
                grp_desc = _md_cell(action_help.get(direct_cmd, grp_name))
            lines.append(f"| `tinyarch-lab {grp_cmd}` | `tinyarch-lab {direct_cmd}` | {grp_desc} |")

    if detailed_cmds:
        lines.append("")
        lines.append("## 完整参数参考\n" if zh else "## Complete Flag & Argument Reference\n")
        for cmd_name, pos_actions, opt_actions in detailed_cmds:
            total_opts = len(pos_actions) + len(opt_actions)
            summary_label = (
                f"<code>tinyarch-lab {cmd_name}</code> — 展开全部 {total_opts} 项参数与选项"
                if zh
                else f"<code>tinyarch-lab {cmd_name}</code> — all {total_opts} arguments &amp; options"
            )
            lines.append(f'<details id="cmd-{cmd_name}">')
            lines.append(f"<summary>{summary_label}</summary>\n")
            lines.append(
                "| 参数 / 选项 | 可选值 | 默认值 | 说明 |" if zh else "| Argument / Flag | Choices | Default | Help |"
            )
            lines.append("|---|---|---|---|")
            for act in [*pos_actions, *opt_actions]:
                if act.option_strings:
                    flag_label = " / ".join(act.option_strings)
                else:
                    flag_label = _format_cli_positional(act)
                raw_opt_help = re.sub(r"\s*\(default: %\(default\)s\)$", "", act.help or "")
                if zh:
                    if raw_opt_help and raw_opt_help not in CLI_OPT_HELP_ZH:
                        raise ValueError(
                            f"Missing Chinese CLI option help in CLI_OPT_HELP_ZH for {cmd_name} {flag_label}: {raw_opt_help!r}"
                        )
                    opt_help = _md_cell(CLI_OPT_HELP_ZH.get(raw_opt_help, "—")) if raw_opt_help else "—"
                else:
                    opt_help = _md_cell(raw_opt_help) if raw_opt_help else "—"
                choices_str = _format_cli_choices(act, zh=zh)
                default_str = _format_cli_default(act)
                lines.append(f"| `{flag_label}` | {choices_str} | {default_str} | {opt_help} |")
            lines.append("\n</details>\n")

    return "\n".join(lines).rstrip() + "\n"


def replace_block(text: str, marker: str, replacement: str) -> str:
    start = f"<!-- generated:{marker} -->"
    end = f"<!-- /generated:{marker} -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    new_block = f"{start}\n{replacement}\n{end}"
    if not pattern.search(text):
        raise ValueError(f"Missing generated markers for {marker}")
    return pattern.sub(lambda _: new_block, text, count=1)


def check_parity() -> list[str]:
    en_files = {
        p.relative_to(DOCS).as_posix()
        for p in DOCS.rglob("*")
        if p.is_file() and p.suffix in {".md", ".mdx"} and "zh-cn" not in p.parts
    }
    zh_dir = DOCS / "zh-cn"
    zh_files = {
        p.relative_to(zh_dir).as_posix() for p in zh_dir.rglob("*") if p.is_file() and p.suffix in {".md", ".mdx"}
    }
    missing_zh = sorted(en_files - zh_files)
    missing_en = sorted(zh_files - en_files)
    errs: list[str] = []
    for m in missing_zh:
        errs.append(f"Missing zh-cn doc for: {m}")
    for m in missing_en:
        errs.append(f"Missing EN doc for zh-cn/{m}")
    for relative in sorted(en_files & zh_files):

        def _doc_structure(path: Path) -> tuple[int, int, int]:
            text = path.read_text(encoding="utf-8")
            fence_lines = len(re.findall(r"^```", text, re.MULTILINE))
            code_blocks = fence_lines // 2 if fence_lines % 2 == 0 else fence_lines
            # Fenced examples do not contribute navigation headings or tables.
            body = re.sub(r"(?ms)^```.*?^```[^\n]*", "", text)
            headings = len(re.findall(r"^##\s+", body, re.MULTILINE))
            tables = len(re.findall(r"^\|(?:\s*:?-+:?\s*\|)+\s*$", body, re.MULTILINE))
            return headings, code_blocks, tables

        en_h, en_c, en_t = _doc_structure(DOCS / relative)
        zh_h, zh_c, zh_t = _doc_structure(zh_dir / relative)
        if en_h != zh_h:
            errs.append(f"Heading parity mismatch: {relative}: EN={en_h}, ZH={zh_h}")
        if en_c != zh_c:
            errs.append(f"Code-block parity mismatch: {relative}: EN={en_c}, ZH={zh_c}")
        if en_t != zh_t:
            errs.append(f"Table parity mismatch: {relative}: EN={en_t}, ZH={zh_t}")
    atlas = load_json("research_atlas.json")
    bench = load_json("benchmark_data.json")
    optimizers_meta = bench.get("optimizers")
    landscape_meta = atlas.get("landscape") if isinstance(atlas.get("landscape"), dict) else {}
    optimizer_count: int | None = None
    if isinstance(atlas.get("optimizer_count"), int):
        optimizer_count = atlas["optimizer_count"]
    elif isinstance(landscape_meta.get("optimizer_count"), int):
        optimizer_count = landscape_meta["optimizer_count"]
    elif isinstance(atlas.get("optimizers"), list):
        optimizer_count = len(atlas["optimizers"])
    elif isinstance(landscape_meta.get("optimizers"), list) and landscape_meta["optimizers"]:
        optimizer_count = len(landscape_meta["optimizers"])
    elif isinstance(optimizers_meta, dict):
        if isinstance(optimizers_meta.get("optimizer_count"), int):
            optimizer_count = optimizers_meta["optimizer_count"]
        elif isinstance(optimizers_meta.get("results"), list) and optimizers_meta["results"]:
            optimizer_count = len(optimizers_meta["results"])
        elif isinstance(optimizers_meta.get("rows"), list) and optimizers_meta["rows"]:
            optimizer_count = len(optimizers_meta["rows"])
    if optimizer_count is None:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS

            optimizer_count = len(SUPPORTED_OPTIMIZERS)
        except Exception:
            optimizer_count = None
    counts: dict[str, int] = {
        "architecture": len(atlas["presets"]),
        "lab": len(bench["conjectures"]["labs"]),
        "suite": len(bench["ablations"]["suites"]),
    }
    if optimizer_count is not None:
        counts["optimizer"] = optimizer_count
    document = (ROOT / "website/index.html").read_text(encoding="utf-8")
    metadata = " ".join(re.findall(r"<title\b[^>]*>.*?</title>|<meta\b[^>]*>", document, re.IGNORECASE | re.DOTALL))
    for number, plus, category in re.findall(
        r"(\d+)(\+?)\s+(?:LLM\s+|verification\s+|ablation\s+|registered\s+)?(architectures?|presets?|labs?|suites?|optimizers?)\b",
        metadata,
        re.IGNORECASE,
    ):
        cat = category.lower()
        if cat.startswith(("architecture", "preset")):
            key = "architecture"
        elif cat.startswith("lab"):
            key = "lab"
        elif cat.startswith("suite"):
            key = "suite"
        else:
            key = "optimizer"
        if key not in counts:
            continue
        claimed, actual = int(number), counts[key]
        if (plus and claimed > actual) or (not plus and claimed != actual):
            errs.append(f"Website metadata count mismatch: {category} claims {number}{plus}, export has {actual}")
    valid_tabs = {
        "results",
        "leaderboard",
        "ablations",
        "arena",
        "scaling",
        "atlas",
        "benchmarks",
        "architectures",
        "composer",
        "contribute",
        "rules",
    }
    link_paths = [*sorted(DOCS.rglob("*.md")), *sorted(DOCS.rglob("*.mdx"))]
    for readme_name in ("README.md", "README.zh-CN.md"):
        candidate = ROOT / readme_name
        if candidate.is_file():
            link_paths.append(candidate)
    for path in link_paths:
        body = re.sub(r"(?ms)^```.*?^```[^\n]*", "", path.read_text(encoding="utf-8"))
        tabs = set(
            re.findall(
                r"(?:(?i:https?://zaychikliu\.github\.io))?/tinyarch-lab/(?:\?[^#\s)\"']*)?#([A-Za-z0-9_-]+)", body
            )
        )
        tabs.update(re.findall(r"#([A-Za-z0-9_-]+)\?", body))
        for tab in sorted(tabs - valid_tabs):
            rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
            errs.append(f"Invalid Workbench deep-link tab #{tab} in {rel}")
    return list(dict.fromkeys(errs))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Fail if any generated file or EN/ZH parity is out of date"
    )
    args = parser.parse_args()

    atlas = load_json("research_atlas.json")
    bench = load_json("benchmark_data.json")
    counts = collect_live_counts(atlas, bench)

    targets: dict[Path, str] = {
        DOCS / "methods/zoo.md": zoo_page(atlas, zh=False),
        DOCS / "zh-cn/methods/zoo.md": zoo_page(atlas, zh=True),
        DOCS / "results/leaderboard.md": leaderboard_page(bench, atlas, zh=False),
        DOCS / "zh-cn/results/leaderboard.md": leaderboard_page(bench, atlas, zh=True),
        DOCS / "experiments/ablations.md": ablations_page(bench, zh=False),
        DOCS / "zh-cn/experiments/ablations.md": ablations_page(bench, zh=True),
        DOCS / "experiments/verification-labs.md": labs_page(bench, zh=False),
        DOCS / "zh-cn/experiments/verification-labs.md": labs_page(bench, zh=True),
        DOCS / "guides/engineering-playbook.md": playbook_page(atlas, zh=False),
        DOCS / "zh-cn/guides/engineering-playbook.md": playbook_page(atlas, zh=True),
        DOCS / "reference/api.md": api_reference_page(zh=False),
        DOCS / "zh-cn/reference/api.md": api_reference_page(zh=True),
        DOCS / "reference/cli.md": cli_reference_page(zh=False),
        DOCS / "zh-cn/reference/cli.md": cli_reference_page(zh=True),
        ASSETS / "isoflop-results-en.svg": render_svg_chart(bench, atlas, zh=False),
        ASSETS / "isoflop-results-zh.svg": render_svg_chart(bench, atlas, zh=True),
        ASSETS / "isoflop-results-en-light.svg": render_svg_chart(bench, atlas, zh=False, theme="light"),
        ASSETS / "isoflop-results-en-dark.svg": render_svg_chart(bench, atlas, zh=False, theme="dark"),
        ASSETS / "isoflop-results-zh-light.svg": render_svg_chart(bench, atlas, zh=True, theme="light"),
        ASSETS / "isoflop-results-zh-dark.svg": render_svg_chart(bench, atlas, zh=True, theme="dark"),
        ASSETS / "isoflop-top20-en-light.svg": render_svg_chart(bench, atlas, zh=False, top_n=20, theme="light"),
        ASSETS / "isoflop-top20-en-dark.svg": render_svg_chart(bench, atlas, zh=False, top_n=20, theme="dark"),
        ASSETS / "isoflop-top20-zh-light.svg": render_svg_chart(bench, atlas, zh=True, top_n=20, theme="light"),
        ASSETS / "isoflop-top20-zh-dark.svg": render_svg_chart(bench, atlas, zh=True, top_n=20, theme="dark"),
        ROOT / "assets/isoflop-top20-en-light.svg": render_svg_chart(bench, atlas, zh=False, top_n=20, theme="light"),
        ROOT / "assets/isoflop-top20-en-dark.svg": render_svg_chart(bench, atlas, zh=False, top_n=20, theme="dark"),
        ROOT / "assets/isoflop-top20-zh-light.svg": render_svg_chart(bench, atlas, zh=True, top_n=20, theme="light"),
        ROOT / "assets/isoflop-top20-zh-dark.svg": render_svg_chart(bench, atlas, zh=True, top_n=20, theme="dark"),
        ROOT / "assets/banner-light.svg": render_banner_svg(counts, zh=False, theme="light"),
        ROOT / "assets/banner-dark.svg": render_banner_svg(counts, zh=False, theme="dark"),
        ROOT / "assets/banner-zh-light.svg": render_banner_svg(counts, zh=True, theme="light"),
        ROOT / "assets/banner-zh-dark.svg": render_banner_svg(counts, zh=True, theme="dark"),
        ROOT / "docs/src/assets/hero-light.svg": render_hero_svg(counts, zh=False, theme="light"),
        ROOT / "docs/src/assets/hero-dark.svg": render_hero_svg(counts, zh=False, theme="dark"),
        ROOT / "docs/src/assets/hero-zh-light.svg": render_hero_svg(counts, zh=True, theme="light"),
        ROOT / "docs/src/assets/hero-zh-dark.svg": render_hero_svg(counts, zh=True, theme="dark"),
    }

    for readme_path, is_zh in ((ROOT / "README.md", False), (ROOT / "README.zh-CN.md", True)):
        if readme_path.exists():
            txt = readme_path.read_text(encoding="utf-8")
            txt = replace_block(txt, "leaderboard", readme_leaderboard_block(bench, atlas, zh=is_zh))
            txt = replace_block(txt, "model-zoo", readme_zoo_block(atlas, zh=is_zh))
            targets[readme_path] = txt

    drift: list[str] = []
    for path, content in targets.items():
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current != content:
            if args.check:
                drift.append(path.relative_to(ROOT).as_posix())
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")

    og_docs_path = ROOT / "docs/public/og-card.png"
    og_web_path = ROOT / "website/public/og-card.png"
    rsvg_bin = Path("/opt/homebrew/bin/rsvg-convert")
    if rsvg_bin.is_file():
        og_svg = render_og_card_svg(counts)
        res = subprocess.run(
            [str(rsvg_bin), "-w", "1200", "-h", "630", "-f", "png"],
            input=og_svg.encode("utf-8"),
            capture_output=True,
            check=True,
        )
        og_bytes = res.stdout
        for og_path in (og_docs_path, og_web_path):
            cur_bytes = og_path.read_bytes() if og_path.is_file() else None
            if cur_bytes != og_bytes:
                if args.check:
                    drift.append(og_path.relative_to(ROOT).as_posix())
                else:
                    og_path.parent.mkdir(parents=True, exist_ok=True)
                    og_path.write_bytes(og_bytes)
    elif not og_docs_path.is_file() or not og_web_path.is_file():
        drift.extend(p.relative_to(ROOT).as_posix() for p in (og_docs_path, og_web_path) if not p.is_file())

    parity_errs = check_parity()
    if parity_errs:
        for err in parity_errs:
            print(err, file=sys.stderr)
        return 1
    if drift:
        print("Out-of-date generated files:", ", ".join(drift), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
