---
title: Protocol FAQ
description: Design rationale behind theoretical FLOPs admission, dual metrics, triple alignment, and T0 vs T3 tiers.
---

## Why match theoretical FLOPs rather than wall-clock time?

Wall-clock throughput depends heavily on kernel maturity, GPU generation, Triton compiler flags, and batch padding. Matching theoretical ATen FLOPs isolates algorithmic efficiency first, while explicitly logging actual wall-clock `tokens_per_sec` and analytical hardware rooflines separately.

## Why pair Validation BPB with MQAR and Induction?

A recurrent model with weak state retention or short-convolution shortcuts can match short-context language modeling perplexity while scoring near `0%` on associative recall (`MQAR`). Requiring retrieval and induction scores prevents perplexity-only false positives.

## What is SMELT Triple Alignment?

MoE models match `params_active` at much larger `params_total`, while looped models match `params_total` with higher `effective_depth` and KV-cache reads. `triple_alignment` logs **compute error**, **active-parameter ratio**, and **KV/state byte ratio** side-by-side instead of pretending those axes are equal.

## Are T0 Micro-CPU numbers full pretraining conclusions?

**No.** The 110-run `T0` / `T0-v2` IsoFLOP suite trains compact models on synthetic multi-task bytes on a single CPU thread to verify cost admission, parity, trajectory stability, `MDS-6` diagnostics, `FairnessLedger` gating, and retrieval discriminability. Larger GPU/TPU pretraining uses `tinyarch-lab train` (with `shards`), `prepare.py`, and the 130 open cluster cells across `T1-Bridge` (`configs/scaling/t1_bridge.json`, 24 cells), `T2-50B` (`configs/scaling/t2_50b.json`, 10 cells), `T3` `10²⁰`-FLOPs (`configs/scaling/t3.json`, 16 cells), and `Fixed-TPP` (`configs/scaling/fixed_tpp_ladder.json`, 80 cells).
