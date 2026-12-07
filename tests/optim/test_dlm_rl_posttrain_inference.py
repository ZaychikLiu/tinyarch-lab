"""CPU mechanism contracts for diffusion, policy gradients and exact decoding."""

import math

import pytest
import torch
import torch.nn.functional as F

from tinyarch_lab.dlm.diffusion import (
    BlockDiffusionLM,
    MaskedDiffusionLM,
    TiDARDrafter,
    UniformCategoricalDiffusionLM,
    order_mixture_likelihood_comparison,
    run_dlm_vs_ar_multiepoch,
)
from tinyarch_lab.inference.decoding import (
    LatentReasoningController,
    RadixPrefixCache,
    batch_invariant_linear_reduce,
    jacobi_parallel_decode,
    sample_deterministic_fp64,
    stochastic_speculative_verify,
    streamed_gumbel_argmax,
)
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.registry import build_model
from tinyarch_lab.posttrain.peft_distill_merge import (
    DoRALinear,
    LoRALinear,
    NoRALinear,
    entmax_loss,
    merge_models,
    opd_loss,
    scheduled_kl_distill_loss,
)
from tinyarch_lab.rl.algorithms import (
    cispo_loss,
    dapo_loss,
    grpo_loss,
    gspo_loss,
    reinforce_zero_loss,
    sapo_loss,
    tis_mis_correction,
    vimco_loss,
)
from tinyarch_lab.rl.trainer import RouterReplayBuffer, run_rlvr_demo


def config(**kwargs):
    return LMConfig(
        vocab_size=11,
        seq_len=16,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=24,
        dropout=0.0,
        **kwargs,
    )


def greedy(model, prompt, count):
    result = prompt.clone()
    with torch.no_grad():
        for _ in range(count):
            result = torch.cat((result, model(result)["logits"][:, -1].argmax(-1)[:, None]), 1)
    return result


@pytest.mark.parametrize("cls", [MaskedDiffusionLM, BlockDiffusionLM])
def test_masked_diffusion_mask_only_objective_and_sampling(cls):
    model = cls(config(), mask_token_id=0)
    clean = torch.tensor([[1, 2, 3, -100]])
    noisy = torch.tensor([[0, 2, 0, 0]])
    result = model(noisy, clean, t=0.5)
    expected = F.cross_entropy(result["logits"].float().transpose(1, 2), clean, reduction="none")
    torch.testing.assert_close(result["ce_loss"], expected[:, [0, 2]].sum() * 2 / 3)
    assert result["mask"].tolist() == [[True, False, True, False]]
    result["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    corrupted, _ = model.corrupt(clean, t=1)
    assert corrupted.eq(0).all()
    prompt = torch.tensor([[1, 0, 2, 0]])
    before = prompt.clone()
    sample = model.sample(input_ids=prompt, steps=2, generator=torch.Generator().manual_seed(9))
    assert torch.equal(prompt, before) and torch.equal(sample[:, [0, 2]], prompt[:, [0, 2]])
    assert not sample.eq(0).any() and model.training
    for t in (0, -1, 1.01):
        with pytest.raises(ValueError):
            model.corrupt(clean, t=t)


def test_block_diffusion_blocks_future_but_masked_diffusion_uses_future():
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed = ids.clone()
    changed[:, 2:] = torch.tensor([[7, 8, 9, 10]])
    block = BlockDiffusionLM(config(), block_size=2, mask_token_id=0)
    dense = MaskedDiffusionLM(config(), 0)
    dense.load_state_dict(block.state_dict())
    torch.testing.assert_close(block(ids)["logits"][:, :2], block(changed)["logits"][:, :2], rtol=0, atol=0)
    assert not torch.allclose(dense(ids)["logits"][:, :2], dense(changed)["logits"][:, :2])
    assert torch.isfinite(block.loss(ids, t=1))


def test_uniform_diffusion_transition_endpoints_and_backward():
    model = UniformCategoricalDiffusionLM(config())
    clean = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(model.transition_probs(clean, 0), F.one_hot(clean, 11).float())
    torch.testing.assert_close(model.transition_probs(clean, 1), torch.full((1, 4, 11), 1 / 11))
    assert torch.equal(model.corrupt(clean, t=0)[0], clean)
    model.loss(clean, t=0.5, generator=torch.Generator().manual_seed(3)).backward()
    assert model.model.token_embedding.weight.grad is not None
    sample = model.sample(shape=(2, 4), steps=2)
    assert sample.shape == (2, 4) and sample.min() >= 0 and sample.max() < 11


def test_tidar_verification_emits_exact_greedy_prefix():
    target = build_model(config()).eval()
    draft = MaskedDiffusionLM(config(), 0)
    prefix = torch.tensor([[1, 2]])
    result = TiDARDrafter(draft, target).draft_and_verify(prefix, num_tokens=3, steps=1)
    accepted = result["accepted_prefix_length"]
    assert 0 <= accepted <= 3
    assert torch.equal(result["tokens"], greedy(target, prefix, accepted + 1))
    assert draft.training and not target.training


def test_order_mixture_enumeration_matches_uniform_model_and_jensen():
    model = MaskedDiffusionLM(config(), 0)
    seqs = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    result = order_mixture_likelihood_comparison(model, seqs)
    assert result["num_orders"] == 24 and result["order_log_probs"].shape == (2, 24)
    torch.testing.assert_close(result["log_mixture_likelihood"], result["order_log_probs"].logsumexp(-1) - math.log(24))
    assert (result["jensen_gap"] >= -1e-6).all() and model.training
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    result = order_mixture_likelihood_comparison(model, seqs)
    torch.testing.assert_close(result["order_log_probs"], torch.full((2, 24), -4 * math.log(11)))
    torch.testing.assert_close(result["jensen_gap"], torch.zeros(2), atol=1e-6, rtol=0)


def test_multiepoch_demo_reports_objectives_without_nonfinite_values():
    result = run_dlm_vs_ar_multiepoch(steps=1, epochs=2, seed=7)
    assert set(result["curves"]) == {"ar", "mdm", "block_diffusion"}
    assert result["steps_per_epoch"] == 1 and result["epochs"] == 2
    for curves in result["curves"].values():
        for values in curves.values():
            assert len(values) == 2 and all(math.isfinite(v) for v in values)
    assert "different objectives" in result["interpretation"]


@pytest.mark.parametrize("loss_fn", [grpo_loss, dapo_loss, gspo_loss, cispo_loss, sapo_loss, reinforce_zero_loss])
def test_policy_losses_detach_reference_and_ignore_padding(loss_fn):
    cur = torch.full((1, 3, 3), -0.7, requires_grad=True)
    old = cur.detach().clone().requires_grad_()
    ref = cur.detach().clone().requires_grad_()
    rewards = torch.tensor([[0.0, 1.0, 2.0]])
    mask = torch.tensor([[[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]])
    loss = loss_fn(cur, old, ref, rewards, mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(cur.grad).all()
    assert cur.grad[mask == 0].eq(0).all()
    assert cur.grad[0, 0, 0] > 0 and cur.grad[0, 2, 0] < 0
    assert old.grad is None and ref.grad is None
    changed = cur.detach().masked_fill(mask == 0, 1000)
    torch.testing.assert_close(loss.detach(), loss_fn(changed, old, ref, rewards, mask))


def test_vimco_value_is_negative_log_mean_weight_and_has_gradient():
    logp = torch.tensor([[-0.2, -0.8, -1.1]], requires_grad=True)
    logw = torch.tensor([[0.1, 1.0, -0.4]], requires_grad=True)
    loss = vimco_loss(logw, logp)
    torch.testing.assert_close(loss, -(logw.logsumexp(-1) - math.log(3)).mean())
    loss.backward()
    assert torch.isfinite(logp.grad).all() and logp.grad.abs().sum() > 0
    assert torch.isfinite(logw.grad).all()
    with pytest.raises(ValueError):
        vimco_loss(torch.zeros(1), torch.zeros(1))


def test_tis_mis_caps_large_ratios_rejects_small_and_masks_padding():
    train = torch.tensor([[math.log(4), 1000.0], [math.log(0.25), 0.0], [math.log(1.5), 0.0]])
    mask = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    out = tis_mis_correction(train.requires_grad_(), torch.zeros_like(train), torch.ones(3), mask)
    torch.testing.assert_close(out, torch.tensor([[2.0, 0.0], [0.0, 0.0], [1.5, 0.0]]))
    assert not out.requires_grad
    train2 = torch.full((1, 2), math.log(1.5))
    token = tis_mis_correction(train2, torch.zeros_like(train2), torch.ones(1), torch.ones_like(train2), level="token")
    seq = tis_mis_correction(train2, torch.zeros_like(train2), torch.ones(1), torch.ones_like(train2))
    torch.testing.assert_close(token, torch.full((1, 2), 1.5))
    torch.testing.assert_close(seq, torch.full((1, 2), 2.0))


def test_router_replay_clones_storage_and_restores_model_on_exception():
    buffer = RouterReplayBuffer()
    indices = torch.tensor([[0, 1]])
    buffer.store("x", indices)
    indices.fill_(2)
    assert torch.equal(buffer.replay("x"), torch.tensor([[0, 1]]))
    with pytest.raises(ValueError):
        buffer.replay("x")
    model = build_model(
        config(ffn="moe", moe_num_experts=3, moe_top_k=2, moe_expert_dim=8, moe_balance="aux_loss")
    ).eval()
    ids = torch.tensor([[1, 2, 3]])
    with buffer.capture(model):
        expected = model(ids)["logits"]
    assert buffer.routes
    with buffer.apply(model):
        actual = model(ids)["logits"]
    torch.testing.assert_close(actual, expected)
    with pytest.raises(RuntimeError, match="sentinel"):
        with buffer.capture(model):
            raise RuntimeError("sentinel")
    assert all("forward" not in module.__dict__ for module in model.modules())


@pytest.mark.parametrize("algorithm", ["grpo", "dapo", "gspo", "cispo", "sapo", "reinforce_zero", "vimco"])
def test_rlvr_demo_has_finite_actual_training_metrics(algorithm):
    result = run_rlvr_demo(algorithm, steps=2, group_size=3, mismatch_noise=0.2, seed=11)
    assert result["algorithm"] == algorithm
    for values in result["curves"].values():
        assert len(values) == 2 and all(math.isfinite(v) for v in values)
    for any_success, all_success in zip(result["curves"]["pass@k"], result["curves"]["pass^k"]):
        assert 0 <= all_success <= any_success <= 1


@pytest.mark.parametrize("adapter_cls", [LoRALinear, DoRALinear, NoRALinear])
def test_adapters_preserve_initial_function_freeze_base_and_train(adapter_cls):
    base = torch.nn.Linear(5, 4)
    x = torch.randn(3, 5)
    expected = base(x).detach()
    layer = adapter_cls(base, rank=2, alpha=3)
    torch.testing.assert_close(layer(x), expected)
    layer(x).square().mean().backward()
    assert base.weight.grad is None and base.bias.grad is None
    assert layer.lora_B.grad.abs().sum() > 0
    with torch.no_grad():
        layer.lora_B.add_(0.1)
    layer.zero_grad()
    layer(x).square().mean().backward()
    assert layer.lora_A.grad.abs().sum() > 0
    if adapter_cls is DoRALinear:
        torch.testing.assert_close(layer.weight.norm(dim=1), layer.magnitude)
    if adapter_cls is NoRALinear:
        old = layer(x).detach()
        with torch.no_grad():
            layer.lora_A.mul_(3)
        torch.testing.assert_close(layer(x), old)


def test_distillation_kl_matches_explicit_formula_and_detaches_teacher():
    student = torch.randn(2, 3, 5, requires_grad=True)
    teacher = torch.randn(2, 3, 5, requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    s, t = student.log_softmax(-1), teacher.log_softmax(-1)
    reverse = ((s.exp() * (s - t)).sum(-1) * mask).sum() / mask.sum()
    forward = ((t.exp() * (t - s)).sum(-1) * mask).sum() / mask.sum()
    torch.testing.assert_close(opd_loss(student, teacher, mask), reverse)
    for lam in (0.0, 0.3, 1.0):
        torch.testing.assert_close(
            scheduled_kl_distill_loss(student, teacher, mask, lam), (1 - lam) * forward + lam * reverse
        )
    opd_loss(student, teacher, mask).backward()
    assert teacher.grad is None and student.grad[mask == 0].eq(0).all()
    with pytest.raises(ValueError):
        scheduled_kl_distill_loss(student, teacher, mask, 1.1)


@pytest.mark.parametrize("alpha", [1.0, 1.5, 2.0])
def test_entmax_translation_invariance_masking_and_gradient(alpha):
    logits = torch.randn(2, 3, 7, requires_grad=True)
    labels = torch.tensor([[1, 2, -100], [4, 5, 6]])
    loss = entmax_loss(logits, labels, alpha)
    torch.testing.assert_close(loss, entmax_loss(logits + 50, labels, alpha), atol=1e-5, rtol=1e-5)
    assert loss >= 0
    if alpha == 1:
        torch.testing.assert_close(loss, F.cross_entropy(logits.flatten(0, 1), labels.flatten()))
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[labels == -100].eq(0).all()
    torch.testing.assert_close(logits.grad.sum(-1), torch.zeros(2, 3), atol=1e-7, rtol=0)


@pytest.mark.parametrize("method", ["wsm", "ties", "dare", "slerp"])
def test_merge_models_numerical_contract_and_no_mutation(method):
    first = {"w": torch.tensor([1.0, 0.0]), "counter": torch.tensor(2)}
    second = {"w": torch.tensor([0.0, 1.0]), "counter": torch.tensor(2)}
    result = merge_models([first, second], method=method, density=1.0)
    expected = torch.full((2,), 2**-0.5 if method == "slerp" else (1.0 if method == "ties" else 0.5))
    torch.testing.assert_close(result["w"], expected)
    result["w"].zero_()
    assert torch.equal(first["w"], torch.tensor([1.0, 0.0]))
    assert torch.equal(second["w"], torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="Nonfloating"):
        merge_models([first, dict(second, counter=torch.tensor(3))], method=method)


def test_dare_is_seeded_and_ties_operates_on_base_relative_deltas():
    base = {"w": torch.full((20,), 10.0)}
    states = [{"w": base["w"] + 1}, {"w": base["w"] + 3}]
    torch.testing.assert_close(
        merge_models(states, method="ties", base_state_dict=base, density=1)["w"], torch.full((20,), 12.0)
    )
    a = merge_models(states, method="dare", base_state_dict=base, density=0.5, seed=7)
    b = merge_models(states, method="dare", base_state_dict=base, density=0.5, seed=7)
    assert torch.equal(a["w"], b["w"])


def test_radix_cache_shared_prefix_payloads_and_accounting():
    cache = RadixPrefixCache()
    payload = torch.ones(2)
    cache.insert(["a", "b"], [payload, "b-value"])
    cache.insert(["a", "c"], [payload, "c-value"])
    count, values = cache.lookup(["a", "b", "missing"])
    assert count == 2 and values[0] is payload and values[1] == "b-value"
    assert cache.lookup(["a", "c"])[0] == 2
    assert cache.stats() == {"hits": 4, "misses": 1, "requests": 2, "hit_rate": 0.8}
    with pytest.raises(ValueError):
        cache.insert(["a"], [])
    cache.clear()
    assert cache.stats() == {"hits": 0, "misses": 0, "requests": 0, "hit_rate": 0.0}


def test_batch_invariant_reduction_matches_reference_and_batch_partition():
    x, w = torch.randn(7, 19), torch.randn(5, 19)
    output = batch_invariant_linear_reduce(x, w, tile_k=4)
    assert torch.equal(output, torch.cat([batch_invariant_linear_reduce(row[None], w, tile_k=4) for row in x]))
    torch.testing.assert_close(output, x @ w.T, atol=2e-6, rtol=2e-6)
    assert batch_invariant_linear_reduce(x.double(), w.double()).dtype == torch.float64


def test_fp64_sampler_seed_greedy_and_filtered_support():
    logits = torch.tensor([[3.0, 2.0, -100.0]]).expand(64, -1)
    a = sample_deterministic_fp64(logits, generator=torch.Generator().manual_seed(4))
    b = sample_deterministic_fp64(logits, generator=torch.Generator().manual_seed(4))
    assert torch.equal(a, b) and set(a.tolist()) == {0, 1}
    assert sample_deterministic_fp64(logits, temperature=0).eq(0).all()
    assert sample_deterministic_fp64(logits, top_p=0.1).eq(0).all()
    with pytest.raises(ValueError):
        sample_deterministic_fp64(torch.tensor([float("nan"), 0.0]))


def test_speculative_accept_reject_recovers_target_distribution_exactly(monkeypatch):
    # Exhaustive quadrature: q=(.8,.2), p=(.3,.7); acceptance for token 0
    # is 3/8 and its rejection residual has all mass on token 1.
    q, p = torch.tensor([[0.8, 0.2]]), torch.tensor([[0.3, 0.7]])
    recovered = torch.zeros(2, dtype=torch.float64)
    for token, draft_mass in enumerate((0.8, 0.2)):
        for cell in range(8):
            monkeypatch.setattr(torch, "rand", lambda *args, _u=(cell + 0.5) / 8, **kwargs: torch.tensor(_u))
            result = stochastic_speculative_verify(torch.tensor([token]), q, p)
            assert result["tokens"].numel() == 1
            recovered[result["tokens"][0]] += draft_mass / 8
    torch.testing.assert_close(recovered, torch.tensor([0.3, 0.7], dtype=torch.float64), rtol=0, atol=1e-15)


def test_speculative_full_acceptance_bonus_and_invalid_probabilities():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    result = stochastic_speculative_verify(torch.tensor([0, 1]), q, torch.cat((q, q[:1])))
    assert result["accepted_prefix_length"] == 2 and not result["rejected"]
    assert result["tokens"].tolist() == [0, 1, 0]
    with pytest.raises(ValueError):
        stochastic_speculative_verify(torch.tensor([0, 1]), q * 2, q)


@pytest.mark.parametrize("iterations", [0, 1, 6])
def test_jacobi_is_exact_greedy_even_with_serial_fallback(iterations):
    model = build_model(config()).eval()
    prompt = torch.tensor([[1, 2], [3, 4]])
    expected = greedy(model, prompt, 6)
    model.train()
    result = jacobi_parallel_decode(model, prompt, max_new_tokens=6, max_iters=iterations)
    assert torch.equal(result["tokens"], expected) and model.training
    assert result["iterations"] <= iterations and result["recomputed_tokens"] > 0
    if iterations == 0:
        assert result["serial_completion_tokens"] == 6


def test_streamed_gumbel_matches_materialized_vocab_major_rng_and_tiles():
    hidden, weight = torch.randn(2, 3, 5), torch.randn(13, 5)
    gen = torch.Generator().manual_seed(19)
    logits = batch_invariant_linear_reduce(hidden, weight)
    uniforms = torch.stack([torch.rand(hidden.shape[:-1], generator=gen) for _ in range(13)], -1)
    expected = (logits - (-uniforms.log()).log()).argmax(-1)
    for tile in (1, 4, 13, 20):
        actual = streamed_gumbel_argmax(hidden, weight, tile_v=tile, generator=torch.Generator().manual_seed(19))
        assert torch.equal(actual, expected)


def test_latent_reasoning_zero_steps_matches_model_and_thoughts_backpropagate():
    model = build_model(config()).eval()
    prompt = torch.tensor([[1, 2, 3]])
    zero = LatentReasoningController(model, thought_steps=0)
    torch.testing.assert_close(zero.forward(prompt)["logits"], model(prompt)["logits"])
    assert torch.equal(zero.generate(prompt, max_new_tokens=3, temperature=0), greedy(model, prompt, 3))
    controller = LatentReasoningController(model, thought_steps=2)
    state = controller.forward(prompt)
    assert state["thoughts"].shape == (1, 2, 16) and state["logits"].shape == (1, 5, 11)
    state["logits"][:, -1].square().sum().backward()
    assert model.token_embedding.weight.grad.abs().sum() > 0
    generated = controller.generate(prompt, max_new_tokens=2, temperature=0)
    assert generated.shape == (1, 5) and torch.equal(generated[:, :3], prompt)
