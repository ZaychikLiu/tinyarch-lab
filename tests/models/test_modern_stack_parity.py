"""Comprehensive CPU tests for v0.5 frontier primitives, optimizers, labs, post-train, systems & DX."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

ROOT = Path(__file__).resolve().parents[2]

EXISTING_V04_LOOP_PREFIXED = frozenset(
    {
        "loop_attnres_moe",
        "loop_circle",
        "loop_deeploop",
        "loop_discoloop",
        "loop_engram_moe",
        "loop_fixed_recursive",
        "loop_foil",
        "loop_huginn",
        "loop_hybrid_kda_mla_moe",
        "loop_iter_adaln_moe",
        "loop_latent_moe",
        "loop_loom_moe",
        "loop_loopformer",
        "loop_mhc_moe",
        "loop_mor",
        "loop_mor_moe",
        "loop_ouro",
        "loop_ouro_moe",
        "loop_plt",
        "loop_prc",
        "loop_prc_moe",
        "loop_shared_pool_moe",
        "loop_shift1_fbt",
        "loop_urm",
        "loop_urm_moe",
        "loop_ut_act",
        "loop_yoco_u_moe",
    }
)

NEW_V05_CONJECTURE_LABS = (
    "precond_gdn_atk_eigenstability",
    "momentum_deltanet_and_gka_parity",
    "stickbreaking_parallax_and_cla_kv",
    "polar_express_vs_ns_and_psgd_shampoo",
    "doc_packing_and_kv_quant_fidelity",
    "completep_and_posttrain_invariants",
)


def _tiny_cfg(**overrides):
    from tinyarch_lab.models.config import LMConfig

    base = dict(
        vocab_size=32,
        seq_len=16,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ff=24,
    )
    base.update(overrides)
    return LMConfig(**base)


def _cli(*args, expected=0):
    proc = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", *map(str, args)],
        cwd=str(ROOT),
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        close_fds=False,
        timeout=180,
    )
    assert proc.returncode == expected, proc.stderr + proc.stdout
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# 1. Registry presets, tiers, MLA absorb fix & 6 verification labs
# ---------------------------------------------------------------------------


def test_v05_preset_catalog_counts_tiers_and_mla_absorb():
    from tinyarch_lab.experiments.runner import DEFAULT_PRESETS
    from tinyarch_lab.models.registry import PRESET_META, PRESETS, get_preset

    assert len(PRESETS) >= 298
    assert len(DEFAULT_PRESETS) == len(set(DEFAULT_PRESETS)) >= 110
    assert set(DEFAULT_PRESETS) <= PRESETS.keys()

    loop_prefixed = {name for name in PRESETS if name.startswith("loop_")}
    assert not (loop_prefixed - EXISTING_V04_LOOP_PREFIXED)
    assert sum(1 for name in DEFAULT_PRESETS if name.startswith("loop_")) <= 16

    valid_tiers = {"flagship", "reference", "study", "archive"}
    for name, cfg in PRESETS.items():
        tier = PRESET_META[name].get("tier") or getattr(cfg, "tier", None)
        assert tier in valid_tiers, (name, tier)

    assert get_preset("mla_absorb").mla_qk_norm is False


@pytest.mark.parametrize("lab_id", NEW_V05_CONJECTURE_LABS)
def test_v05_new_conjecture_labs_verified_fast(lab_id):
    from tinyarch_lab.experiments.conjectures import CONJECTURE_LABS, run_conjecture

    assert len(CONJECTURE_LABS) >= 45
    assert lab_id in CONJECTURE_LABS
    out = run_conjecture(lab_id, fast=True, seed=42)
    assert out["id"] == lab_id
    assert out["verdict"] == "verified"
    assert isinstance(out["metrics"], dict) and out["metrics"]


# ---------------------------------------------------------------------------
# 2. Optimizers (psgd_kron, shampoo_hybrid, polar_express_hybrid, newton_muon)
# ---------------------------------------------------------------------------


def test_v05_new_optimizers_steps_and_bool_validation():
    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.optim.optimizers import (
        SUPPORTED_OPTIMIZERS,
        PSGDKron,
        Shampoo,
        build_optimizer,
        polar_express_msign,
    )

    assert len(SUPPORTED_OPTIMIZERS) >= 41
    new_opts = ("psgd_kron", "shampoo_hybrid", "polar_express_hybrid", "newton_muon")
    assert set(new_opts) <= set(SUPPORTED_OPTIMIZERS)
    assert "muonh" in SUPPORTED_OPTIMIZERS
    assert "pion" in SUPPORTED_OPTIMIZERS

    p = torch.nn.Parameter(torch.randn(4, 4))
    with pytest.raises(ValueError):
        PSGDKron([p], max_kron_dim=True)
    with pytest.raises(ValueError):
        Shampoo([p], max_kron_dim=True)
    with pytest.raises(ValueError):
        Shampoo([p], precondition_frequency=False)

    torch.manual_seed(0)
    g = torch.randn(6, 6)
    orth5 = polar_express_msign(g, steps=5)
    orth8 = polar_express_msign(g, steps=8)
    assert orth5.shape == g.shape and torch.isfinite(orth5).all()
    assert (orth5.T @ orth5 - torch.eye(6)).norm() < 0.5
    assert (orth8.T @ orth8 - torch.eye(6)).norm() < (orth5.T @ orth5 - torch.eye(6)).norm()

    x = torch.randint(0, 32, (2, 8))
    for opt_name in new_opts:
        model = build_model(_tiny_cfg())
        opt = build_optimizer(model, opt_name, lr=1e-3, weight_decay=0.01)
        model.zero_grad()
        loss = model(x, x)["loss"]
        loss.backward()
        opt.step()
        assert all(torch.isfinite(param).all() for param in model.parameters())


def test_apply_qk_clip_scales_parametrized_bitnet_weights():
    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.optim.optimizers import apply_qk_clip

    model = build_model(_tiny_cfg(bitnet_ternary=True))
    mixer = model.blocks[0].mixer
    assert hasattr(mixer.q_proj, "parametrizations")
    q_before = mixer.q_proj.parametrizations.weight.original.detach().clone()
    k_before = mixer.k_proj.parametrizations.weight.original.detach().clone()
    clipped = apply_qk_clip(model, {0: 256.0}, tau=64.0)
    assert clipped == 1
    q_after = mixer.q_proj.parametrizations.weight.original.detach()
    k_after = mixer.k_proj.parametrizations.weight.original.detach()
    torch.testing.assert_close(q_after, q_before * 0.5)
    torch.testing.assert_close(k_after, k_before * 0.5)


# ---------------------------------------------------------------------------
# 3. Five production / scaling slots (t2_50b, core_eval, prepare, kernels, mm)
# ---------------------------------------------------------------------------


def test_t2_50b_manifest_and_core_eval_and_prepare(tmp_path):
    from tinyarch_lab.data.core_eval import (
        CORE_22_TASKS,
        center_core_score,
        evaluate_core22,
        evaluate_long_context,
    )
    from tinyarch_lab.data.prepare import prepare_dataset
    from tinyarch_lab.models.registry import build_model

    manifest = json.loads((ROOT / "configs/scaling/t2_50b.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "tinyarch-lab-t2-50b-v1"
    assert manifest["tier"] == "T2"
    assert manifest["tokens"] == 49152000000
    assert len(manifest["cells"]) == 10
    assert all(cell["status"] == "open" for cell in manifest["cells"])

    assert len(CORE_22_TASKS) == 22
    assert center_core_score(0.625, 0.25) == pytest.approx(0.5)
    model = build_model(_tiny_cfg(seq_len=32))
    core_report = evaluate_core22(model, smoke=True, seed=11)
    assert core_report["num_tasks_evaluated"] == 22
    assert math.isfinite(core_report["core_score"])
    lc = evaluate_long_context(model, seq_lengths=(8, 16), seed=11)
    assert set(lc["results"]) == {"8", "16"}
    assert all(row["requested_seq_len"] in (8, 16) for row in lc["results"].values())

    syn = prepare_dataset("synthetic", tmp_path / "syn", num_tokens=256, vocab_size=32, seed=5)
    assert syn["status"] == "prepared" and (tmp_path / "syn/train.bin").is_file()
    loc = prepare_dataset("local", tmp_path / "loc", num_tokens=256, vocab_size=32, data_dir=tmp_path / "syn")
    assert loc["status"] == "validated" and loc["total_tokens"] == 256
    cm = prepare_dataset("climbmix", tmp_path / "cm", dry_run=True)
    assert cm["download_skipped"] is True and cm["status"] == "manifest_only"


def test_kernels_tpu_rectangular_causal_parity_and_multimodal():
    from tinyarch_lab.backends.kernels import (
        SPARSE_FLEX_MIXERS,
        detect_kernel_capabilities,
        dispatch_attention,
        dispatch_sparse_attention_hook,
    )
    from tinyarch_lab.backends.tpu_kernels import pad_to_xla_bucket, tpu_splash_attention
    from tinyarch_lab.multimodal import MultimodalLMWrapper, PatchEmbedProjector, run_multimodal_demo

    caps = detect_kernel_capabilities()
    assert caps["schema"] == "tinyarch-lab-kernel-capabilities-v1"
    assert caps["linear_triton_mixers"] == 30
    assert caps["sparse_flex_mixers"] == len(SPARSE_FLEX_MIXERS) == 12
    assert dispatch_sparse_attention_hook("dsa", backend="reference") == "reference_sparse"

    torch.manual_seed(7)
    q = torch.randn(2, 2, 3, 8)
    k = torch.randn(2, 2, 5, 8)
    v = torch.randn(2, 2, 5, 8)
    ref = dispatch_attention(q, k, v, causal=True, backend="reference")
    auto = dispatch_attention(q, k, v, causal=True, backend="auto")
    splash = tpu_splash_attention(q, k, v, causal=True)
    torch.testing.assert_close(auto, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(splash, ref, atol=1e-5, rtol=1e-5)

    with FakeTensorMode():
        fq = torch.empty(1, 2, 3, 8)
        fk = torch.empty(1, 2, 5, 8)
        fv = torch.empty(1, 2, 5, 8)
        assert dispatch_attention(fq, fk, fv, causal=True, backend="auto").shape == (1, 2, 3, 8)

    padded, orig_len = pad_to_xla_bucket(torch.zeros(2, 5), buckets=(8, 16), dim=-1)
    assert padded.shape == (2, 8) and orig_len == 5

    proj = PatchEmbedProjector(in_channels=3, patch_size=4, d_model=16)
    img = torch.randn(2, 3, 8, 8)
    assert proj(img).shape == (2, 4, 16)
    assert isinstance(MultimodalLMWrapper, type)
    for preset in ("xsa", "loop_prc"):
        mm = run_multimodal_demo(preset=preset, fast=True, seed=9)
        assert mm["preset"] == preset and mm["grads_finite"] is True and math.isfinite(mm["loss"])


# ---------------------------------------------------------------------------
# 4. Frontier architecture primitives
# ---------------------------------------------------------------------------


def test_chunk_attn_irope_ssmax_yarn_mscale_and_gemma4_hetero():
    from tinyarch_lab.models.registry import build_model

    # Chunk attention keeps separate chunk blocks isolated.
    chunk_model = build_model(_tiny_cfg(mixer="chunk_attn", window_size=4, n_layers=1))
    ids_a = torch.randint(0, 32, (1, 8))
    ids_b = ids_a.clone()
    ids_b[:, 4:] = (ids_b[:, 4:] + 1) % 32
    torch.testing.assert_close(chunk_model(ids_a)["logits"][:, :4], chunk_model(ids_b)["logits"][:, :4])

    # Attention temperature scaling modes.
    for kw in (
        dict(pe="nope", attn_temp_mode="irope"),
        dict(pe="rope", attn_temp_mode="ssmax"),
        dict(pe="yarn", yarn_scale=2.0, attn_temp_mode="yarn_mscale"),
    ):
        m = build_model(_tiny_cfg(**kw))
        out = m(ids_a, ids_a)
        assert torch.isfinite(out["loss"])

    # Gemma-4 heterogeneous local/global geometry: kv_equal applies only to global layers.
    hetero = build_model(
        _tiny_cfg(
            mixer="swa",
            pe="rope",
            hybrid_global_every=2,
            hybrid_global_mixer="gqa",
            hybrid_global_pe="rope",
            hybrid_global_rope_base=100000.0,
            kv_equal=False,
            kv_equal_global_only=True,
            attn_logit_softcap=30.0,
            use_layer_scalar=True,
        )
    )
    assert hetero.blocks[0].mixer.k_proj is not None
    assert hetero.blocks[1].mixer.k_proj is None
    assert getattr(hetero.blocks[0].layer_scalar, "_tinyarch_role", None) == "gate_1d"
    assert torch.isfinite(hetero(ids_a, ids_a)["loss"])


def test_sequential_mtp_output_z_loss_pope_and_talking_heads_mup():
    from tinyarch_lab.losses import output_z_loss
    from tinyarch_lab.models.lm import SequentialMTPModule
    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.scaling.mup import apply_mup_scaling

    mtp_model = build_model(_tiny_cfg(mtp_mode="sequential_block", use_mtp_heads=2, lm_z_loss_coef=1e-4))
    assert isinstance(mtp_model.mtp_module, SequentialMTPModule)
    ids = torch.randint(0, 32, (2, 8))
    out = mtp_model(ids, ids)
    assert torch.isfinite(out["loss"]) and out["aux_loss"] > 0
    torch.manual_seed(17)
    base_no_z = build_model(_tiny_cfg(lm_z_loss_coef=0.0))
    torch.manual_seed(17)
    base_with_z = build_model(_tiny_cfg(lm_z_loss_coef=0.05))
    assert base_with_z(ids, ids)["loss"] > base_no_z(ids, ids)["loss"]
    drafted, draft_logits = mtp_model.draft_mtp(ids[:, :4], num_drafts=2)
    assert drafted.shape == (2, 2) and draft_logits.shape == (2, 2, 32)

    z = output_z_loss(torch.randn(2, 4, 16), targets=torch.tensor([[1, 2, -100, 3], [0, 1, 2, 3]]))
    assert z.ndim == 0 and z > 0

    for kv_mode in ("cla", "ced"):
        pm = build_model(
            _tiny_cfg(
                pe="pope",
                kv_share_mode=kv_mode,
                n_layers=4,
                n_heads=2,
                n_kv_heads=2,
                head_dim=8,
            )
        )
        assert torch.isfinite(pm(ids, ids)["loss"])

    th_model = build_model(_tiny_cfg(talking_heads=True, n_heads=4, n_kv_heads=2, head_dim=4, mup_enabled=True))
    apply_mup_scaling(th_model, base_width=16)
    eye = torch.eye(4)
    torch.testing.assert_close(th_model.blocks[0].mixer.talking_pre, eye)
    torch.testing.assert_close(th_model.blocks[0].mixer.talking_post, eye)


# ---------------------------------------------------------------------------
# 5. Pretraining loop, data pipeline, evaluation & CLI DX
# ---------------------------------------------------------------------------


def test_wsd_schedules_varlen_isolation_mixture_tokenizer_eval_and_transfer(tmp_path):
    from tinyarch_lab.data.eval import min_k_percent_pp, paired_clustered_bootstrap
    from tinyarch_lab.data.pipeline import WeightedMixtureDataset, pack_sequences_varlen
    from tinyarch_lab.data.tokenizer import ByteTokenizer, audit_tokenizer
    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.optim.optimizers import build_optimizer
    from tinyarch_lab.optim.parity import check_doc_boundary_isolation
    from tinyarch_lab.runtime.checkpoint import load_weights_for_transfer, save_checkpoint
    from tinyarch_lab.train import learning_rate

    for sched in ("wsd", "wsd_cosine", "wsd_linear", "wsd_1sqrt"):
        assert learning_rate(5, 20, 1e-3, warmup=2, schedule=sched, decay_steps=5) == pytest.approx(1e-3)
        assert learning_rate(20, 20, 1e-3, warmup=2, schedule=sched, decay_steps=5, min_lr_ratio=0.1) < 1e-3

    packed = pack_sequences_varlen([[1, 2, 3], [4, 5, 6]], max_seq_len=8, eos_id=0, doc_mask_ratio=0.0)
    assert packed["cu_seqlens"].tolist() == [0, 3, 6]
    packed_masked = pack_sequences_varlen([[1, 2, 3], [4, 5, 6]], max_seq_len=8, eos_id=0, doc_mask_ratio=0.5)
    assert packed_masked["cu_seqlens"][0].item() == 0 and packed_masked["cu_seqlens"][-1].item() == 6
    iso = check_doc_boundary_isolation(build_model(_tiny_cfg()), torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6]))
    assert iso["isolated"] is True and iso["naive_leaks"] is True

    wmd = WeightedMixtureDataset(
        {"a": ([list(range(16)), list(range(16, 32))], 0.7), "b": ([list(range(8, 24))], 0.3)}, seq_len=8
    )
    it = iter(wmd)
    c1 = next(it)
    state = wmd.state_dict()
    c2 = next(it)
    wmd.load_state_dict(state)
    assert next(iter(wmd)) == c2 and len(c1) == 8 and sum(wmd.tokens_by_domain.values()) >= 8

    tok_audit = audit_tokenizer(ByteTokenizer(), {"en": ["hello world"], "code": ["def f(): return 1"]})
    assert tok_audit["roundtrip_exact_rate"] == 1.0 and "en" in tok_audit["domain_parity_vs_en"]

    boot = paired_clustered_bootstrap(
        [0.8, 0.9, 0.7, 0.85], [0.4, 0.5, 0.3, 0.45], cluster_ids=[0, 0, 1, 1], n_resamples=100
    )
    assert boot["significant"] is True and boot["mean_diff"] > 0
    mk = min_k_percent_pp(torch.randn(2, 6, 32), torch.randint(0, 32, (2, 6)), k_frac=0.2)
    assert math.isfinite(mk["min_k_pp_score"])

    c1 = _tiny_cfg(seq_len=8)
    m1 = build_model(c1)
    save_checkpoint(
        tmp_path / "ckpt",
        m1,
        build_optimizer(m1, "adamw"),
        {"config": c1.to_dict(), "step": 1, "tokens": 16, "model_hash": c1.fingerprint, "protocol_hash": "p1"},
        model_hash=c1.fingerprint,
        protocol_hash="p1",
        mode="research",
    )
    c_ok = c1.with_updates(seq_len=16, rope_base=50000.0)
    info = load_weights_for_transfer(tmp_path / "ckpt", model=build_model(c_ok), target_config=c_ok)
    assert info["parent_step"] == 1
    with pytest.raises(ValueError, match="structural mismatch"):
        load_weights_for_transfer(tmp_path / "ckpt", target_config=c1.with_updates(d_model=32))


def test_doctor_rules_audit_run_muon_hybrid_and_cli_dx(tmp_path):
    from tinyarch_lab.audit_run import audit_run
    from tinyarch_lab.checks.doctor import diagnose_config, run_doctor
    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.optim.optimizers import build_optimizer
    from tinyarch_lab.runtime.checkpoint import save_checkpoint

    traps = {
        "mla_absorb_qk_norm": _tiny_cfg(mixer="mla", mla_absorb_decode=True, mla_qk_norm=True),
        "kda_chunk_size_gt_16": _tiny_cfg(mixer="kda", pe="nope", chunk_size=32),
        "delta_short_conv_missing_k": _tiny_cfg(mixer="gdn", pe="nope", conv_on_k=False),
        "looped_moe_shared_router": _tiny_cfg(
            n_layers=3, ffn="moe", loop_mode="prc", loop_repeats=2, moe_loop_router_mode="shared"
        ),
        "expert_choice_noncausal": _tiny_cfg(ffn="moe", moe_balance="expert_choice", moe_expert_choice_causal=False),
        "linear_mixer_ignored_pe": _tiny_cfg(mixer="gdn", pe="rope"),
        "gqa_small_group_ratio": _tiny_cfg(),
        "memory_aug_no_weight_decay": _tiny_cfg(memory_aug="engram", engram_table_size=31, engram_dim=8),
    }
    for code, cfg in traps.items():
        codes = {item["code"] for item in diagnose_config(cfg)}
        assert code in codes, (code, codes)
    assert run_doctor(preset="dense_gqa")["passed"] is True

    # audit_run with muon_hybrid via train CLI
    cfg_path = tmp_path / "model.json"
    cfg_path.write_text(json.dumps(_tiny_cfg().to_dict()), encoding="utf-8")
    run_dir = tmp_path / "muon_run"
    train_out = _cli(
        "train",
        "--config",
        cfg_path,
        "--output",
        run_dir,
        "--backend",
        "cpu",
        "--optimizer",
        "muon_hybrid",
        "--steps",
        "2",
        "--batch-size",
        "2",
        "--save-every",
        "1",
    )
    assert train_out["status"] == "complete"
    assert audit_run(run_dir)["passed"] is True

    diff_out = _cli("diff", "dense_gqa", "mla")
    assert "axes_summary" in diff_out and "dense_gqa" in diff_out["presets"]

    scaff = _cli(
        "new-method",
        "toy_demo",
        "--family",
        "others",
        "--hook",
        "mixer",
        "--out-dir",
        tmp_path / "plugins",
        "--with-test",
    )
    assert (tmp_path / "plugins/toy_demo/method.json").is_file() and scaff["name"] == "toy_demo"

    c = _tiny_cfg()
    m1, m2 = build_model(c), build_model(c)
    save_checkpoint(
        tmp_path / "m1",
        m1,
        build_optimizer(m1, "adamw"),
        {"config": c.to_dict(), "step": 1, "tokens": 8},
        model_hash=c.fingerprint,
        protocol_hash="p",
        mode="research",
    )
    save_checkpoint(
        tmp_path / "m2",
        m2,
        build_optimizer(m2, "adamw"),
        {"config": c.to_dict(), "step": 2, "tokens": 16},
        model_hash=c.fingerprint,
        protocol_hash="p",
        mode="research",
    )
    merged_path = tmp_path / "merged.pt"
    merge_out = _cli(
        "merge-checkpoints",
        "--checkpoints",
        tmp_path / "m1",
        tmp_path / "m2",
        "--weights",
        "0.5",
        "0.5",
        "--out",
        merged_path,
    )
    assert merged_path.is_file() and merge_out["num_checkpoints"] == 2


# ---------------------------------------------------------------------------
# 6. Post-training, RL, Inference, Systems & Scaling laws
# ---------------------------------------------------------------------------


def test_posttrain_rl_peft_and_inference_decoding():
    from tinyarch_lab.inference.decoding import (
        BoundedPrefixCacheSimulator,
        Eagle3DraftHead,
        tree_speculative_verify,
    )
    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.posttrain.peft_distill_merge import (
        DoRALinear,
        LoRALinear,
        generalized_jsd_loss,
        inject_lora,
        lora_plus_param_groups,
        sampled_opd_advantage_loss,
        tail_sft_loss,
    )
    from tinyarch_lab.rl.algorithms import (
        decoupled_gae,
        dpo_loss,
        implicit_prm_loss,
        opo_loss,
        orpo_loss,
        simpo_loss,
    )

    logp = torch.randn(2, 4, requires_grad=True)
    ref = logp.detach() - 0.1
    mask = torch.ones(2, 4)
    assert torch.isfinite(dpo_loss(logp, logp - 0.5, ref, ref - 0.2, mask, mask)).all()
    assert torch.isfinite(simpo_loss(logp, logp - 0.5, mask, mask)).all()
    assert torch.isfinite(orpo_loss(logp, logp - 0.5, mask, mask)).all()
    prm_loss, prm_r = implicit_prm_loss(logp, ref, torch.tensor([1.0, 0.0]), mask)
    assert torch.isfinite(prm_loss) and prm_r.shape == (2, 4)
    adv, ret = decoupled_gae(torch.randn(2, 4), torch.randn(2, 4), mask)
    assert adv.shape == ret.shape == (2, 4)
    assert torch.isfinite(opo_loss(logp, ref, ref, torch.tensor([1.0, -1.0]), mask))

    assert torch.isfinite(sampled_opd_advantage_loss(logp, ref, mask, outcome_adv=torch.tensor([1.0, -1.0])))
    s_logits, t_logits = torch.randn(2, 4, 16), torch.randn(2, 4, 16)
    assert torch.isfinite(generalized_jsd_loss(s_logits, t_logits, mask, beta=0.5))
    assert torch.isfinite(tail_sft_loss(s_logits, torch.randint(0, 16, (2, 4)), mask))

    base = torch.nn.Linear(16, 16)
    lora = LoRALinear(base, rank=4, alpha=8.0, rslora=True)
    dora = DoRALinear(base, rank=4, alpha=8.0, rslora=True)
    inp = torch.randn(2, 16)
    torch.testing.assert_close(lora(inp), lora.merge_to_linear()(inp), atol=1e-5, rtol=1e-5)
    assert dora(inp).shape == (2, 16)

    peft_model = inject_lora(build_model(_tiny_cfg()), target_substrings=("q_proj", "v_proj"), rank=4, rslora=True)
    groups = lora_plus_param_groups(peft_model, lr=1e-4, lr_ratio=16.0)
    assert any(g["lr"] == pytest.approx(16e-4) for g in groups)

    head = Eagle3DraftHead(16, 32, n_heads=2, d_ff=24)
    e_loss = head.ttt_unroll_loss(
        [torch.randn(2, 6, 16) for _ in range(3)], torch.randint(0, 32, (2, 6)), targets=torch.randint(0, 32, (2, 6))
    )
    assert torch.isfinite(e_loss)

    tp = torch.full((4, 8), 0.01)
    tp[0, 1] = 0.93
    tp[1, 2] = 0.93
    tp = tp / tp.sum(-1, keepdim=True)
    dp = tp.clone()
    tv = tree_speculative_verify(torch.tensor([1, 2, 3, 4]), [-1, 0, 0, 1], dp, tp, stochastic=False)
    assert tv["accepted_length"] >= 2

    cache = BoundedPrefixCacheSimulator(
        hbm_blocks=2, dram_blocks=2, ttl_s=10.0, block_tokens=16, ssm_checkpoint_stride=16
    )
    assert cache.access(["b1", "b2", "b3"], now=0.0)["misses"] == 3
    hit = cache.access(["b1", "b2"], now=5.0)
    assert hit["hbm_hits"] == 2 and hit["ssm_recompute_tokens"] == 0
    expired = cache.access(["b1"], now=25.0)
    assert expired["expired_blocks"] >= 1 and expired["misses"] == 1


def test_systems_precision_forensics_and_scaling_laws():
    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.optim.precision import (
        KV_QUANT_MODES,
        PTQ_LINEAR_MODES,
        measure_kv_quant_distortion,
        quantize_kv_cache,
        simulate_ptq_linear,
    )
    from tinyarch_lab.optim.telemetry import SpikeForensicsTracker
    from tinyarch_lab.scaling.batch_lr import estimate_gradient_noise_scale, scale_lr_wd_for_batch_and_horizon
    from tinyarch_lab.scaling.isoflop import effective_repeated_tokens, fit_data_constrained_law
    from tinyarch_lab.scaling.mup import apply_completep_scaling, verify_hp_transfer_grid
    from tinyarch_lab.systems.hardware import HARDWARE_CATALOG
    from tinyarch_lab.systems.parallelism import analyze_ep_alltoall_roofline, compare_cp_strategies
    from tinyarch_lab.systems.serving import simulate_chunked_goodput

    assert len(HARDWARE_CATALOG) >= 16
    for hw_id in ("vera_rubin_nvl72", "tpu_v7_ironwood"):
        assert HARDWARE_CATALOG[hw_id].spec_status == "announced_spec"

    cp = compare_cp_strategies(4096, 32, 8, 128, 4)
    assert {"ring", "zigzag_ring", "ulysses", "usp_2d", "lasp2_linear"} <= set(cp["strategies"])
    ep = analyze_ep_alltoall_roofline("h100_sxm", 8, 4096, 2048, 64, 6, 1024)
    assert ep["total_ms"] > 0 and ep["bottleneck"] in {"Compute", "ScaleUp_AllToAll", "RDMA_AllToAll"}
    assert simulate_chunked_goodput(num_requests=8, pd_disagg=False)["slo_attainment"] >= 0.0
    assert (
        simulate_chunked_goodput(num_requests=8, pd_disagg=True, prefill_workers=1, decode_workers=1)["total_workers"]
        == 2
    )

    q, k, v = torch.randn(1, 2, 16, 32), torch.randn(1, 2, 16, 32), torch.randn(1, 2, 16, 32)
    for mode in KV_QUANT_MODES:
        kq, vq = quantize_kv_cache(k, v, mode=mode)
        assert kq.shape == k.shape and vq.shape == v.shape
    assert set(measure_kv_quant_distortion(q, k, v)) == set(KV_QUANT_MODES)

    lin = torch.nn.Linear(16, 16)
    x = torch.randn(4, 16)
    for mode in PTQ_LINEAR_MODES:
        assert math.isfinite(simulate_ptq_linear(lin, x, mode=mode, group_size=8)["rel_error"])

    m = build_model(_tiny_cfg())
    tracker = SpikeForensicsTracker(min_history=3)
    for step in range(3):
        tracker.observe_step(m, step, 2.0)
    spike = tracker.observe_step(m, 3, 25.0)
    assert spike["spike_detected"] is True and spike["root_cause"] == "bad_batch_data_outlier"

    pts = [
        {
            "N": n,
            "D": d,
            "U_D": d / r,
            "loss": 1.5 + 10.0 / (n**0.3) + 12.0 / (effective_repeated_tokens(d, d / r) ** 0.3),
        }
        for n in (1e7, 5e7, 1e8)
        for d in (1e8, 5e8)
        for r in (1, 10)
    ]
    dc = fit_data_constrained_law(pts)
    assert dc["r2"] > 0.9

    gns = estimate_gradient_noise_scale([torch.ones(8) * 2.0, torch.ones(8) * 4.0])
    assert gns["b_noise"] > 0
    scaled = scale_lr_wd_for_batch_and_horizon(1e-3, 0.1, 1024, 4096, base_total_tokens=1e6, target_total_tokens=2e6)
    assert scaled["lr"] > 1e-3

    cp_model, cp_opt = apply_completep_scaling(build_model(_tiny_cfg()), base_width=16, base_depth=2)
    assert cp_model is not None and cp_opt is not None
    hp = verify_hp_transfer_grid(widths=(16, 32), depths=(2,), lrs=(1e-3, 3e-3), steps=2)
    assert hp["transfer_passed"] is True and math.isfinite(hp["max_log2_lr_shift"])


@pytest.mark.parametrize("mixer", ("precond_gdn", "precond_kda"))
@pytest.mark.parametrize("seq_len", (16, 20))
def test_precond_delta_chunkwise_vs_recurrent_parity(mixer, seq_len):
    """Exact chunkwise + Hillis-Steele ATK scan matches recurrent across full/partial chunks and continuation."""
    from tinyarch_lab.models.mixers.linear import LinearAttentionMixer

    torch.manual_seed(7)
    cfg = _tiny_cfg(
        mixer=mixer,
        n_layers=1,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        chunk_size=8,
        seq_len=seq_len,
        use_short_conv=False,
        output_gate="none",
    )
    layer = LinearAttentionMixer(cfg, layer_idx=0, mixer_type=mixer).eval()
    x = torch.randn(2, seq_len, cfg.d_model)
    init = (torch.randn(2, 2, 8, 8) * 0.1, torch.rand(2, 2, 8) * 0.2)

    out_rec, _, ex_rec = layer(x, exec_mode="recurrent", initial_state=init)
    out_chk, _, ex_chk = layer(x, exec_mode="chunkwise", initial_state=init)
    torch.testing.assert_close(out_chk, out_rec, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ex_chk["final_states"][0], ex_rec["final_states"][0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ex_chk["final_states"][1], ex_rec["final_states"][1], atol=1e-4, rtol=1e-4)

    out_rec0, _, ex_rec0 = layer(x, exec_mode="recurrent")
    out_chk0, _, ex_chk0 = layer(x, exec_mode="chunkwise")
    torch.testing.assert_close(out_chk0, out_rec0, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ex_chk0["final_states"][0], ex_rec0["final_states"][0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ex_chk0["final_states"][1], ex_rec0["final_states"][1], atol=1e-4, rtol=1e-4)
