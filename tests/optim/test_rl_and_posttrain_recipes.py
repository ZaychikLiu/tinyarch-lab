"""Numerical and gradient contracts for the opt-in RL and post-training APIs."""

import math

import pytest
import torch
from torch import nn

from tinyarch_lab import posttrain, rl


def test_flowrl_uses_prompt_head_length_normalization_and_detached_sequence_ratio():
    method = rl.FlowRL(2, beta=1.0)
    with torch.no_grad():
        for parameter in method.parameters():
            parameter.zero_()
        method.partition[-1].bias.fill_(0.5)
    current = torch.tensor([[[-1.0, -1.0], [-2.0, 0.0]]], requires_grad=True)
    reference = torch.tensor([[[-1.4, -1.4], [-1.8, 0.0]]], requires_grad=True)
    old = torch.tensor([[[-1.1, -1.1], [-1.0, 0.0]]], requires_grad=True)
    mask = torch.tensor([[[1, 1], [1, 0]]], dtype=torch.bool)
    hidden = torch.ones(1, 2)
    loss = method(hidden, current, old, reference, torch.tensor([[1.0, 0.0]]), mask)
    assert loss.item() == pytest.approx((1.2 * 0.1**2 + 0.8 * 1.3**2) / 2)
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[[-0.06, -0.06], [1.04, 0.0]]]))
    assert reference.grad is None and old.grad is None
    assert method.partition[-1].bias.grad.item() == pytest.approx(0.92)


@pytest.mark.parametrize(
    "objective, expected, gradient",
    [
        ("NSR", 1.1, [[0.0, 0.0], [0.0, 0.7]]),
        ("PSR", -0.9, [[0.0, -0.3], [0.0, 0.0]]),
        ("W_REINFORCE", 0.505, [[0.0, -0.015], [0.0, 0.35]]),
    ],
)
def test_signed_objectives_keep_the_verifier_sign_and_one_sided_clip(objective, expected, gradient):
    old = torch.full((2, 2), -2.0)
    cur = (old + torch.tensor([[1.4, 0.6], [0.6, 1.4]]).log()).requires_grad_()
    loss = getattr(rl, objective)(cur, old, torch.tensor([1, -1]), torch.ones_like(cur, dtype=torch.bool))
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    torch.testing.assert_close(cur.grad, torch.tensor(gradient))


def test_repo_rescaling_decorrelation_and_adaptive_clip():
    advantage = torch.tensor([[2.0, -1.0]])
    logp = torch.tensor([[-2.0, -4.0]], requires_grad=True)
    rescale = rl.REPO_Controller(zeta=0.02)
    torch.testing.assert_close(rescale.adjust(advantage, logp), torch.tensor([[2.08, -0.92]]))
    decorrelate = rl.REPO_Controller(mode="REPO-D", zeta=0.1)
    adjusted = decorrelate.adjust(advantage, logp, entropy_drift=torch.tensor([[-1.0, 2.0]]))
    torch.testing.assert_close(adjusted, torch.tensor([[2.2, -1.8]]))
    assert not adjusted.requires_grad
    adapo = rl.REPO_Controller(mode="ADAPO")
    adapo.update(1.0)
    for _ in range(15):
        adapo.update(0.9)
    assert adapo.eps_high == 0.32
    for _ in range(15):
        adapo.update(1.1)
    assert adapo.eps_high == 0.2


def test_kl_cov_uses_exact_centering_and_targets_only_ranked_actions():
    cur = torch.tensor([[-4.0, -3.0, -1.0, float("nan")]], requires_grad=True)
    old = torch.tensor([[-2.0, -2.0, -2.0, float("nan")]])
    advantage = torch.tensor([[-1.0, 1.0, 3.0, 100.0]])
    mask = torch.tensor([[True, True, True, False]])
    token_kl = torch.tensor([[3.0, 5.0, 7.0, 11.0]], requires_grad=True)
    loss, drift = rl.KL_Cov_Loss(cur, old, advantage, mask, fraction=0.34, beta=2, token_kl=token_kl)
    torch.testing.assert_close(drift["covariance"], torch.tensor([[8 / 3, 0, 10 / 3, 0]]))
    assert drift["entropy_drift"].item() == pytest.approx(-2)
    assert drift["selected"].tolist() == [[False, False, True, False]]
    loss.backward()
    torch.testing.assert_close(token_kl.grad, torch.tensor([[0, 0, 2 / 3, 0]]))
    assert cur.grad[0, -1].item() == 0


def test_reinforce_ada_stops_at_both_quotas_and_discounts_history():
    method = rl.ReinforceAda(positive_quota=2, negative_quota=1, max_samples=6, discount=0.5)
    outcomes = iter([0, 0, 1, 1, 0])
    samples, before = method.collect("p", lambda p: (p, next(outcomes)))
    assert before == 0.5
    assert [r for _, r in samples] == [0, 0, 1, 1]
    method.update("p", [1, 1])
    assert method.estimate("p") == pytest.approx(4 / 6)
    result = method.advantage(torch.tensor([1.0, 0.0]), 0.25, lambda probability: 1 / probability)
    torch.testing.assert_close(result, torch.tensor([3.0, -1.0]))


def test_brorl_tracks_mixed_groups_and_rollout_budget():
    tracker = rl.BroRL_Tracker()
    success = torch.tensor([[1, 0, 1], [1, 1, 0], [0, 0, 0]])
    valid = torch.tensor([[1, 1, 1], [1, 1, 0], [0, 0, 0]])
    assert tracker.update(success, valid).tolist() == [True, False, False]
    assert tracker.metrics() == {"rollouts_per_prompt": 2.5, "mixed_group_fraction": 0.5, "pass_rate": 0.8}


def test_otb_causal_cumulative_weights_exclude_padding_and_detach():
    energy = torch.tensor([[[9.0, 1.0, 100.0], [1.0, 4.0, 1.0]]], requires_grad=True)
    returns = torch.tensor([[1.0, 0.0]], requires_grad=True)
    mask = torch.tensor([[[True, True, False], [True, True, True]]])
    baseline = rl.cumulative_optimal_token_baseline(returns, energy, mask)
    torch.testing.assert_close(baseline, torch.tensor([[[0.9, 2 / 3, 0.0], [0.9, 2 / 3, 0.0]]]))
    assert not baseline.requires_grad
    alternative = energy.detach().clone()
    alternative[0, 0, 2] = 2000.0
    torch.testing.assert_close(baseline, rl.cumulative_optimal_token_baseline(returns, alternative, mask))


def test_otb_leave_one_out_excludes_dominant_self_energy_before_summing():
    energy = torch.tensor([[[1e9], [1.0], [3.0]]])
    returns = torch.tensor([[0.0, 1.0, 0.0]])
    baseline = rl.cumulative_optimal_token_baseline(
        returns,
        energy,
        torch.ones_like(energy, dtype=torch.bool),
        leave_one_out=True,
    )
    torch.testing.assert_close(baseline[0, 0, 0], torch.tensor(0.25))


def test_ac2_uses_terminal_reward_and_detached_chunk_values():
    critic = rl.AC2_Critic(2, chunk_size=3, audit_fraction=1.0)
    with torch.no_grad():
        critic.head.weight.copy_(torch.tensor([[1.0, 0.0]]))
        critic.head.bias.zero_()
    full, audit = critic.rollout_plan(torch.tensor([True, False]))
    assert full.tolist() == [True, True] and audit.tolist() == [True, False]
    start = torch.tensor([[1.0, 3.0]], requires_grad=True)
    end = torch.tensor([[[100.0, 0.0], [4.0, 0.0]]], requires_grad=True)
    loss, advantages = critic.chunk_objective(
        start, end, torch.tensor([[True, False]]), torch.tensor([[2.0, float("nan")]])
    )
    torch.testing.assert_close(advantages, torch.tensor([[-1.0, 1.0]]))
    assert loss.item() == 4.0
    loss.backward()
    assert end.grad is None and start.grad[0, 0].item() == -4.0


def test_vineppo_auxiliary_rollouts_only_estimate_original_step_values():
    objective = rl.VinePPO(continuations=2)
    continuation_return = iter([0.0, 0.5, 0.5, 1.0])
    values = objective.values(["start", "intermediate", "terminal"], lambda _: next(continuation_return))
    torch.testing.assert_close(values, torch.tensor([0.25, 0.75, 0.0]))
    scores = torch.full((1, 3), -1.0, requires_grad=True)
    loss = objective(
        scores,
        scores.detach(),
        torch.ones_like(scores, dtype=torch.bool),
        torch.tensor([[0, 0, 1]]),
        torch.tensor([[0.0, 1.0]]),
        values.unsqueeze(0),
    )
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[-1 / 6, -1 / 6, -1 / 12]]))


@pytest.mark.parametrize("top_k", [None, 1])
def test_dppo_tv_keeps_recovery_direction(top_k):
    old = torch.tensor([[0.2, 0.2]]).log()
    cur = torch.tensor([[0.5, 0.5]]).log().requires_grad_()
    kwargs = {}
    if top_k:
        kwargs = {
            "top_k": 1,
            "action_ids": torch.tensor([[0, 0]]),
            "current_probs": torch.tensor([[[0.5, 0.4, 0.1]]]).expand(1, 2, 3),
            "behavior_probs": torch.tensor([[[0.2, 0.6, 0.2]]]).expand(1, 2, 3),
        }
    loss = rl.DPPO(cur, old, torch.tensor([[1.0, -1.0]]), torch.ones(1, 2, dtype=torch.bool), delta=0.15, **kwargs)
    loss.backward()
    torch.testing.assert_close(cur.grad, torch.tensor([[0.0, 1.25]]))


def test_drpo_uses_quadratic_behavior_weighted_penalty():
    p = torch.tensor([[0.3]]).log().requires_grad_()
    loss = rl.DRPO(p, torch.tensor([[0.2]]).log(), torch.tensor([[2.0]]), torch.tensor([[True]]), delta=0.05)
    assert loss.item() == pytest.approx(-2)
    loss.backward()
    assert p.grad.item() == pytest.approx(3)


def test_drpo_rare_behavior_action_has_finite_penalty_and_gradient():
    current = torch.tensor([[-1.0]], dtype=torch.float32, requires_grad=True)
    loss = rl.DRPO(
        current,
        torch.tensor([[-100.0]]),
        torch.ones_like(current),
        torch.ones_like(current, dtype=torch.bool),
        delta=0.05,
    )
    loss.backward()
    assert 0 < loss.item() < math.inf
    assert 0 < current.grad.item() < math.inf


def test_cppo_uses_distribution_tv_and_prior_weighted_drift():
    old_probs = torch.tensor([[[0.2, 0.6, 0.2]]]).expand(1, 3, 3)
    cur_probs = torch.tensor([[[0.25, 0.43, 0.32]]]).expand_as(old_probs)
    cur = cur_probs[..., 0].log().requires_grad_()
    mask = torch.ones_like(cur, dtype=torch.bool)
    loss = rl.position_tv_cppo(
        cur,
        old_probs[..., 0].log(),
        torch.ones_like(cur),
        mask,
        delta=0.18,
        prefix_delta=0.1,
        weight_floor=0.5,
        current_probs=cur_probs,
        behavior_probs=old_probs,
    )
    loss.backward()
    torch.testing.assert_close(cur.grad, torch.tensor([[-1.25 / 3, 0.0, 0.0]]))


def test_ripo_allows_larger_ratios_for_rare_actions():
    old = torch.tensor([[0.5, 0.01]]).log()
    cur = (old + math.log(1.3)).requires_grad_()
    loss = rl.RIPO(cur, old, torch.ones_like(cur), torch.ones_like(cur, dtype=torch.bool), delta=0.01)
    loss.backward()
    torch.testing.assert_close(cur.grad, torch.tensor([[0.0, -0.65]]))


def test_flashreinforce_rejects_whole_trajectory_and_preserves_batch_centering():
    old = torch.tensor([[0.2, 0.2], [0.2, 0.0], [0.2, 0.2]]).log()
    cur = torch.tensor([[0.8, 0.2], [0.2, 0.0], [0.2, 0.2]]).log().requires_grad_()
    mask = torch.tensor([[1, 1], [1, 0], [1, 1]], dtype=torch.bool)
    loss, accepted = rl.FlashREINFORCE(cur, old, torch.tensor([1.0, 1.0, 0.0]), mask, delta=0.1)
    assert accepted.tolist() == [False, True, True]
    loss.backward()
    torch.testing.assert_close(cur.grad, torch.tensor([[0.0, 0.0], [-1 / 9, 0.0], [1 / 9, 1 / 9]]))


def test_creinforce_filters_only_high_probability_negative_actions():
    cur = torch.tensor([[-1.0, -3.0], [-1.0, -3.0]], requires_grad=True)
    loss = rl.CREINFORCE_NegativeFilter(
        cur, cur.detach(), torch.tensor([1, 0]), torch.ones_like(cur, dtype=torch.bool), fraction=0.5
    )
    loss.backward()
    torch.testing.assert_close(cur.grad, torch.tensor([[-0.25, -0.25], [0.0, 0.25]]))


def test_prl_rewrite_and_fork_preserve_valid_behavior_provenance():
    step = rl.PRLStep(torch.tensor([3, 4]), torch.tensor([-0.4, -0.8]), torch.tensor([True, True]))
    sampled = rl.PRLStep(torch.tensor([5]), torch.tensor([-1.2]), torch.tensor([True]))
    pipeline = rl.PRL_StepTransformPipeline()
    edits = [rl.PRLStepEdit(0, reward=0.3, weight=-0.5), rl.PRLStepEdit(1, context_ids=torch.tensor([8, 9, 10]))]
    original, fork = pipeline([step, step, step], edits, fork_at=2, reroll=lambda prefix: (sampled,))
    retained = pipeline.token_batch(original)
    branched = pipeline.token_batch(fork)
    assert retained["action_mask"].tolist() == [True, True, False, False, False, False, False]
    assert branched["action_mask"].tolist() == [True, True, False, False, False, True]
    torch.testing.assert_close(branched["behavior_logprobs"], torch.tensor([-0.4, -0.8, 0, 0, 0, -1.2]))
    torch.testing.assert_close(branched["step_weights"], torch.tensor([-0.5, -0.5, 0, 0, 0, 1]))
    assert branched["step_rewards"][0].item() == pytest.approx(0.3)
    mask = rl.build_tool_return_action_mask(
        branched["action_mask"], torch.tensor([0, 1, 0, 0, 0, 0]), context_mask=torch.tensor([0, 0, 0, 0, 0, 1])
    )
    assert mask.tolist() == [True, False, False, False, False, False]


def test_dynamic_vocab_importance_renormalizes_both_policies():
    method = rl.DynamicVocabPruningIS(0.5)
    learner = torch.tensor([[[0.6, 0.1, 0.3], [0.6, 0.1, 0.3]]], dtype=torch.float64).log()
    sampler = torch.tensor([[[0.4, 0.4, 0.2], [0.4, 0.4, 0.2]]], dtype=torch.float64).log()
    # The learner omits action 1 and the sampler still covers the learner's support.
    report = method(learner, sampler, torch.tensor([[0, 1]]))
    assert report["learner_logp"][0, 0].exp().item() == pytest.approx(2 / 3)
    assert report["sampler_logp"][0, 0].exp().item() == pytest.approx(0.4)
    assert report["learner_action_mask"].tolist() == [[True, False]]
    assert report["trajectory_ratio"].item() == 0
    assert report["coverage"].all()


def test_dynamic_vocab_importance_preserves_large_joint_ratio():
    learner = torch.tensor([[[-12.99, 0.0]]], dtype=torch.float32).expand(1, 8, 2)
    sampler = learner.flip(-1)
    report = rl.DynamicVocabPruningIS()(learner, sampler, torch.ones(1, 8, dtype=torch.long))
    assert report["coverage"].all()
    expected = report["token_ratio"].double().prod().item()
    assert math.isfinite(expected) and expected > torch.finfo(torch.float32).max
    assert report["trajectory_ratio"].item() == pytest.approx(expected, rel=1e-6)


def test_dual_source_importance_and_three_ess_values():
    mu = torch.tensor([-3.0, -3.0, -3.0], requires_grad=True)
    old = (mu.detach() + torch.tensor([1.0, 1.0, 10.0]).log()).requires_grad_()
    current = (old.detach() + math.log(0.5)).requires_grad_()
    result = rl.separated_importance_sampling(
        current, old, mu, correction_cap=2, accepted_mask=torch.tensor([True, False, True])
    )
    assert result["raw_ess"].item() == pytest.approx(144 / 102)
    assert result["capped_ess"].item() == pytest.approx(16 / 6)
    assert result["accepted_ess"].item() == pytest.approx(9 / 5)
    torch.testing.assert_close(result["c_used"], torch.tensor([1.0, 0.0, 2.0]))
    result["rho"].sum().backward()
    torch.testing.assert_close(current.grad, torch.full_like(current, 0.5))
    assert old.grad is None and mu.grad is None


def test_deepseek_rejection_depends_on_negative_advantage_and_sequence_drift():
    cur = torch.tensor([[-3.0, -1.0], [-3.0, -1.0], [-1.0, -1.0]])
    old = torch.tensor([[-1.0, -1.0], [-1.0, -1.0], [-3.0, -1.0]])
    mask = torch.ones_like(cur, dtype=torch.bool)
    keep = rl.DeepSeekV32NegSeqReject(0.5)(cur, old, torch.tensor([-1.0, 1.0, -1.0]), mask)
    assert keep.tolist() == [[False, False], [True, True], [True, True]]


def test_sampler_hidden_substitution_has_identity_backward_and_trust_uses_worst_layer():
    injector = rl.SamplerReplayHiddenInjector()
    h = torch.tensor([[[[1.0, 0.0]]], [[[1.0, 0.0]]]], requires_grad=True)
    replay = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 1.0]]]], requires_grad=True)
    mixed = injector(h, replay)
    torch.testing.assert_close(mixed, replay)
    mixed.square().sum().backward()
    torch.testing.assert_close(h.grad, 2 * replay)
    assert replay.grad is None
    trust = injector.activation_trust_weights(h, replay, tau=2.0)
    torch.testing.assert_close(trust, torch.tensor([[0.5]]))


def test_topk_score_centering_preserves_relative_tail_probabilities():
    scores = torch.tensor([[0.4, 0.1, 0.3, 0.2]]).log().requires_grad_()
    head = torch.tensor([[0.7, 0.1]]).log().requires_grad_()
    centered = rl.TopKScoreCentering()(scores, torch.tensor([[0, 1]]), head, torch.tensor([3]))
    centered.sum().backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[-0.7, -0.1, -0.12, 0.92]]))
    assert head.grad is None


def test_k3_adds_the_whole_trajectory_score_gradient():
    cur = torch.tensor([[-2.0, -3.0]], requires_grad=True)
    ref = torch.tensor([[-2.0, -2.0]], requires_grad=True)
    kl = rl.full_grad_trajectory_k3_kl(cur, ref)
    kl.backward()
    assert kl.item() == pytest.approx(math.e - 2)
    torch.testing.assert_close(cur.grad, torch.tensor([[math.e - 2, -1.0]]))
    assert ref.grad is None


def test_pprs_keeps_regressions_and_adds_success_only_at_terminal_step():
    report = rl.PPRS_Shaping(0.5)(
        torch.tensor([[0.2, 0.8, 0.4, 999.0]]), torch.tensor([1]), torch.tensor([[1, 1, 0]], dtype=torch.bool)
    )
    torch.testing.assert_close(report["step_rewards"], torch.tensor([[0.3, 0.8, 0.0]]))
    assert report["trajectory_rewards"].item() == pytest.approx(1.1)


def test_rlep_copies_behavior_logs_and_respects_prompt_and_capacity():
    pool = rl.RLEP_ExperiencePool(1)
    first = rl.PRLStep(torch.tensor([1]), torch.tensor([-0.3]), torch.tensor([True]))
    second = rl.PRLStep(torch.tensor([2]), torch.tensor([-0.5]), torch.tensor([True]))
    assert pool.add("p", (first,), verified_success=True)
    assert not pool.add("p", (second,), verified_success=False)
    assert pool.add("p", (second,), verified_success=True)
    second.behavior_logprobs.fill_(-10)
    replay = pool.mix("p", (), 3)
    assert len(replay) == 1 and replay[0][0].token_ids.tolist() == [2]
    assert replay[0][0].behavior_logprobs.item() == -0.5
    assert pool.mix("different", (), 1) == ()


def test_pass_at_k_combinations_and_score_coefficients():
    method = rl.PassAtKAdvantage(2)
    outcomes = torch.tensor([[1, 0, 0, 0], [1, 0, 1, 0]])
    torch.testing.assert_close(method.estimate(outcomes), torch.tensor([0.5, 5 / 6], dtype=torch.float64))
    torch.testing.assert_close(
        method(outcomes), torch.tensor([[0.5, 0, 0, 0], [1 / 3, 0, 1 / 3, 0]], dtype=torch.float64)
    )


def test_tail_sft_retains_complete_responses_by_mean_excess_nll():
    student = torch.tensor(
        [[[0.0, 0.0], [-5.0, 0.0], [3.0, 0.0]], [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]], requires_grad=True
    )
    reference = torch.tensor(
        [[[0.0, 0.0], [-8.0, 0.0], [0.0, 0.0]], [[2.0, 0.0], [2.0, 0.0], [0.0, 0.0]]], requires_grad=True
    )
    targets = torch.tensor([[0, 0, -100], [0, 0, -100]])
    loss = posttrain.TailSFT_Response(0.5)(student, reference, targets)
    expected = torch.nn.functional.softplus(torch.tensor([0.0, -1.0])).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert not student.grad[0].any() and not student.grad[1, 2].any()
    assert (student.grad[1, :2, 0] < 0).all() and reference.grad is None


def test_gem_linear_has_detached_temperature_weight_gradient():
    scores = torch.tensor([[[0.0, 1.0, 2.0]]], requires_grad=True)
    method = posttrain.GEM_SFTLoss(beta=0.5)
    method(scores, torch.tensor([[1]])).backward()
    expected = torch.tensor([0.0, 2.0, 4.0]).softmax(-1) - torch.tensor([0.0, 1.0, 0.0])
    torch.testing.assert_close(scores.grad[0, 0], expected)


class _ContextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.last_input = None

    def forward(self, ids):
        self.last_input = ids
        score = self.scale * ids.cumsum(-1)
        return torch.stack([score, -score], dim=-1)


def test_sdft_teacher_uses_demo_and_same_student_prefix_then_updates_ema():
    student = _ContextModel()
    sdft = posttrain.SelfDistillationCL(student, decay=0.75)
    loss = sdft(torch.tensor([[1, 2]]), torch.tensor([[3, 4]]), torch.tensor([[1, 0]]))
    assert student.last_input.tolist() == [[1, 2, 1]]
    assert sdft.teacher.last_input.tolist() == [[3, 4, 1, 2, 1]]
    loss.backward()
    assert student.scale.grad.item() != 0 and sdft.teacher.scale.grad is None
    with torch.no_grad():
        student.scale.fill_(0.5)
    sdft.update_teacher()
    assert sdft.teacher.scale.item() == pytest.approx(0.2)


@pytest.mark.parametrize("mode", ["sdpo", "oel", "gkd", "minillm"])
def test_context_and_live_distillation_keep_teacher_and_padding_frozen(mode):
    student = torch.tensor([[[0.1, 0.2], [-2.0, 2.0], [2.0, -2.0]]], requires_grad=True)
    teacher = torch.tensor([[[0.9, 0.1], [1.0, -1.0], [-1.0, 1.0]]], requires_grad=True)
    mask = torch.tensor([[True, True, False]])
    if mode in ("sdpo", "oel"):
        loss = posttrain.SDPO_OEL(mode)(student, teacher, mask)
    else:
        loss = posttrain.LiveOPD_GKD_MiniLLM(mode)(student, teacher, mask, torch.tensor([[0, 1, -100]]))
    loss.backward()
    assert teacher.grad is None and not student.grad[0, 2].any()
    assert (student.grad[0, :2].abs().sum(-1) > 0).all()


@pytest.mark.parametrize("mode", ["sdpo", "oel", 0.0, 0.5, 1.0])
def test_distillation_ignores_shared_zero_mass_and_nan_padding(mode):
    student = torch.tensor([[[0.0, -torch.inf], [torch.nan, torch.nan]]], requires_grad=True)
    teacher = student.detach().clone().requires_grad_()
    objective = (
        posttrain.SDPO_OEL(mode) if isinstance(mode, str) else posttrain.LiveOPD_GKD_MiniLLM(teacher_weight=mode)
    )
    loss = objective(student, teacher, torch.tensor([[True, False]]))
    loss.backward()
    assert loss.item() == 0
    torch.testing.assert_close(student.grad, torch.zeros_like(student))
    assert teacher.grad is None


def test_mopd_routes_experts_and_detaches_capped_rollout_weights():
    current = torch.tensor([[-1.0], [-2.0]], requires_grad=True)
    rollout = torch.tensor([[-2.0], [-2.0]], requires_grad=True)
    expert = torch.tensor([[[-3.0], [-4.0]], [[-0.5], [-0.5]]], requires_grad=True)
    loss = posttrain.MOPD_CISPO_Loss(1.2, advantage_low=1.0, advantage_high=1.0)(
        current, rollout, expert, torch.tensor([1, 0]), torch.ones(2, 1, dtype=torch.bool)
    )
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[-0.6], [0.5]]))
    assert rollout.grad is None and expert.grad is None


def test_data_free_opd_uses_teacher_questions_and_student_generated_responses():
    student, teacher = _ContextModel(), _ContextModel()
    with torch.no_grad():
        teacher.scale.fill_(0.3)

    def questions(role):
        assert role is teacher and not torch.is_grad_enabled()
        return torch.tensor([[4, 3]])

    def responses(role, prompts):
        assert role is student and not torch.is_grad_enabled()
        assert prompts.tolist() == [[4, 3]]
        return torch.tensor([[1, 0]]), torch.tensor([[True, True]])

    posttrain.DataFreeOPD_SelfPlay()(questions, responses, student, teacher).backward()
    assert teacher.scale.grad is None and student.scale.grad.item() != 0


def test_byte_prefix_projection_pools_aliases_and_tracks_unmatched_mass():
    method = posttrain.CrossTokenizerBPM_Distill([b"a", b"ab", b"z", b"b"], [b"a", b"b", b"d"])
    teacher = torch.tensor([[0.25, 0.25, 0.375, 0.125]]).log()
    projected = method.project(teacher)
    torch.testing.assert_close(projected, torch.tensor([[0.5, 0.125, 0.0, 0.375]]))
    torch.testing.assert_close(projected.sum(-1), torch.ones(1))
    # Conditional mass after 'a' splits between the residual (no extension) and 'b'.
    torch.testing.assert_close(method.project(teacher, [b"a"]), torch.tensor([[0.0, 0.5, 0.0, 0.5]]))


def test_sparse_kd_with_full_head_matches_dense_forward_kl():
    student = torch.tensor([[[1.0, 2.0, 0.0], [0.5, 0.2, 0.1]]], requires_grad=True)
    teacher = torch.tensor([[[2.0, 1.0, 3.0], [0.9, 0.2, 0.2]]], requires_grad=True)
    record = posttrain.SparseKDRecord.from_logits(teacher, k=3)
    loss = record.loss(student, torch.tensor([[True, False]]))
    expected = torch.nn.functional.kl_div(student[0, 0].log_softmax(-1), teacher[0, 0].softmax(-1), reduction="sum")
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert teacher.grad is None and not student.grad[0, 1].any()


@pytest.mark.parametrize(
    "k, teacher, student, gradient",
    [
        (2, [1000.0, 0.0], [0.0, 1000.0], [-1.0, 1.0]),
        (1, [0.0, 0.0, -torch.inf], [1000.0, 0.0, 0.0], [0.5, -0.25, -0.25]),
    ],
)
def test_sparse_kd_preserves_log_mass_and_gradient_at_extreme_gap(k, teacher, student, gradient):
    scores = torch.tensor([student], requires_grad=True)
    record = posttrain.SparseKDRecord.from_logits(torch.tensor([teacher]), k=k)
    loss = record.loss(scores, torch.tensor([True]))
    loss.backward()
    expected = 1000.0 if k == 2 else 500.0 - 1.5 * math.log(2)
    assert loss.item() == pytest.approx(expected)
    torch.testing.assert_close(scores.grad, torch.tensor([gradient]))


def test_cartridges_only_updates_prefix_cache():
    model = _ContextModel()
    initial = ((torch.zeros(2, 3, 4), torch.zeros(2, 3, 4)),)

    def prefix_forward(backbone, ids, cache):
        key, value = cache[0]
        assert key.shape == (2, 2, 3, 4)
        scores = (key.sum((1, 2, 3)) + value.sum((1, 2, 3)))[:, None].expand_as(ids)
        return backbone(ids) + torch.stack([scores, -scores], -1)

    method = posttrain.CartridgesPrefixTrainer(model, initial, prefix_forward)
    ids = torch.tensor([[1, 2], [2, 3]])
    method(
        ids, torch.tensor([[[1.0, 0], [1.0, 0]], [[1.0, 0], [1.0, 0]]]), torch.ones_like(ids, dtype=torch.bool)
    ).backward()
    assert model.scale.grad is None
    assert (method.keys[0].grad != 0).all() and (method.values[0].grad != 0).all()


def test_smf_reads_every_slot_and_freezes_inactive_adamw_state():
    values = torch.arange(18).reshape(6, 3).float() / 7
    method = posttrain.SparseMemoryFinetuning(values, torch.tensor([7, 0, 0, 2, 3, 4]), 9, 1)
    indices = torch.tensor([[0, 0, 1], [2, 3, 4]])
    weights = torch.full(indices.shape, 1 / 3)
    optimizer = torch.optim.AdamW(method.parameters(), lr=0.1, weight_decay=0.2)
    read = method(indices, weights, torch.tensor([True, False]))
    torch.testing.assert_close(read, (values[indices] * weights.unsqueeze(-1)).sum(-2))
    assert method.selected_slots.tolist() == [1]
    read.sum().backward()
    optimizer.step()
    old_row = method.values[1].detach().clone()
    old_state = {key: value.clone() for key, value in optimizer.state[method.values[1]].items()}
    optimizer.zero_grad(set_to_none=True)
    method(torch.tensor([[2, 2, 0]])).sum().backward()
    assert method.selected_slots.tolist() == [2]
    optimizer.step()
    torch.testing.assert_close(method.values[1], old_row, atol=0, rtol=0)
    for key, value in optimizer.state[method.values[1]].items():
        torch.testing.assert_close(value, old_state[key], atol=0, rtol=0)
    torch.testing.assert_close(method.values[0], values[0], atol=0, rtol=0)


def test_kite_upcycle_preserves_prefiller_cache_and_last_token_logits():
    torch.manual_seed(112)
    prefiller = posttrain.KITEPrefiller(19, 12, n_heads=3, n_layers=2)
    method = posttrain.KITEUpcycleModule.from_prefiller(prefiller)
    ids = torch.randint(0, 19, (2, 7))
    logits = method(ids)
    last, cache = method.prefill(ids[:, :4])
    torch.testing.assert_close(last, logits[:, 3], atol=1e-6, rtol=1e-6)
    source_cache = prefiller.encode(ids[:, :4])[2]
    for (key, value), (source_key, source_value) in zip(cache, source_cache):
        torch.testing.assert_close(key, source_key, rtol=0, atol=0)
        torch.testing.assert_close(value, source_value, rtol=0, atol=0)
    for index in range(4, ids.shape[1]):
        last, cache = method.decode(ids[:, index : index + 1], cache)
        torch.testing.assert_close(last, logits[:, index], atol=1e-6, rtol=1e-6)
    assert cache[0][0].shape == (2, 3, 7, 4)


@pytest.mark.parametrize("adapter", ["PiSSA", "LoRA_GA", "OFTv2"])
def test_adapters_preserve_initial_forward_and_train_the_adaptation(adapter):
    torch.manual_seed(113)
    base = nn.Linear(8, 6)
    x = torch.randn(2, 3, 8)
    expected = base(x).detach()
    if adapter == "LoRA_GA":
        layer = posttrain.LoRA_GA(base, torch.randn_like(base.weight), rank=2)
    elif adapter == "PiSSA":
        layer = posttrain.PiSSA(base, rank=2)
    else:
        layer = posttrain.OFTv2(base, block_size=4)
    torch.testing.assert_close(layer(x), expected, atol=1e-6, rtol=1e-6)
    layer(x).square().sum().backward()
    assert layer.base.weight.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.parameters())


def test_oftv2_cayley_rotation_preserves_orthogonality_at_unit_skew():
    base = nn.Linear(2, 2, bias=False, dtype=torch.float64)
    eye = torch.eye(2, dtype=base.weight.dtype)
    with torch.no_grad():
        base.weight.copy_(eye)
    layer = posttrain.OFTv2(base, block_size=2)
    with torch.no_grad():
        layer.rotation.fill_(1.0)
    rotated = layer(eye)
    torch.testing.assert_close(rotated.T @ rotated, eye, atol=1e-12, rtol=1e-12)


def test_relora_merges_without_changing_predictions_and_resets_optimizer_state():
    torch.manual_seed(114)
    layer = posttrain.ReLoRA(nn.Linear(8, 6), rank=2)
    x = torch.randn(2, 3, 8)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.02)
    layer(x).square().sum().backward()
    optimizer.step()
    expected = layer(x).detach()
    layer.merge_and_reset(optimizer)
    torch.testing.assert_close(layer(x), expected)
    assert not optimizer.state and not layer.lora_B.any()


def test_esft_freezes_router_and_unselected_experts():
    moe = nn.Module()
    moe.router = nn.Linear(4, 3)
    moe.experts = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))
    routes = torch.tensor([[[0.8, 0.2, 0], [0, 0.65, 0.35]], [[0.9, 0, 0.1], [0.6, 0.4, 0]]])
    result = posttrain.ESFT.apply(moe, {"": routes}, 0.5)
    assert result[""].tolist() == [0] and moe.experts[0].weight.requires_grad
    assert not moe.router.weight.requires_grad and not moe.experts[1].weight.requires_grad


def test_fisher_mask_uses_per_example_gradient_energy_and_blocks_weight_decay():
    model = nn.Linear(3, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.3)
    x = torch.tensor([[4.0, 1.0, 0.1], [-4.0, 1.0, 0.1]])
    selection = posttrain.FisherMaskSFT(model, model(x).squeeze(-1), density=0.3)
    assert selection.masks["weight"].tolist() == [[True, False, False]]
    before = model.weight.detach().clone()
    model(x[:1]).sum().backward()
    selection.step(optimizer)
    assert model.weight[0, 0].item() != before[0, 0].item()
    torch.testing.assert_close(model.weight[:, 1:], before[:, 1:], atol=0, rtol=0)


def test_checkpoint_task_arithmetic_shadow_and_soup():
    base, tuned, instruct = [{"weight": torch.tensor([v])} for v in (1.0, 3.0, 4.0)]
    assert posttrain.TaskArithmetic.merge(base, [tuned, instruct], [-1, 1])["weight"].item() == 2
    assert posttrain.ShadowFT.merge(base, tuned, instruct)["weight"].item() == 6
    soup, selected = posttrain.GreedyModelSoups.merge(
        [{"weight": torch.tensor([v])} for v in (0.0, 2.0, 10.0)],
        lambda state: -abs(state["weight"].item() - 1.0),
    )
    assert selected == [0, 1] and soup["weight"].item() == 1


def test_c2m3_recovers_common_basis_with_cycle_consistency():
    generator = torch.Generator().manual_seed(115)
    base = {"i": torch.randn(5, 3, generator=generator), "o": torch.randn(2, 5, generator=generator)}
    checkpoints = [
        {"i": base["i"][p], "o": base["o"][:, p]} for p in ([0, 1, 2, 3, 4], [2, 0, 4, 1, 3], [3, 4, 1, 0, 2])
    ]
    aligner = posttrain.C2M3_CycleAlign({"i": ("hidden", None), "o": (None, "hidden")})
    maps = [mapping["hidden"] for mapping in aligner.align(checkpoints)]
    ab, bc, ca = [maps[b][maps[a].argsort()] for a, b in ((0, 1), (1, 2), (2, 0))]
    torch.testing.assert_close(ca[bc[ab]], torch.arange(5))
    for key, value in aligner.merge(checkpoints).items():
        torch.testing.assert_close(value, base[key], rtol=0, atol=0)


def test_c2m3_alignment_is_invariant_to_large_finite_checkpoint_scale(monkeypatch):
    from tinyarch_lab.posttrain import frontier_posttrain

    assignment = frontier_posttrain._maximum_assignment

    def finite_assignment(scores):
        assert torch.isfinite(scores).all()
        return assignment(scores)

    monkeypatch.setattr(frontier_posttrain, "_maximum_assignment", finite_assignment)
    base = torch.tensor([[1.0, 0.0], [1.0, 2.0], [-1.0, -2.0]], dtype=torch.float64)
    aligner = posttrain.C2M3_CycleAlign({"weight": ("h", None)})
    for scale in (1.0, 1e160):
        states = [{"weight": weight * scale} for weight in (base, base[[2, 0, 1]])]
        assert aligner.align(states)[1]["h"].tolist() == [1, 2, 0]


def test_wsm_decay_telescopes_and_antidoom_updates_all_chosen_tokens():
    torch.testing.assert_close(posttrain.WSMDecayWeights([0.8, 0.3]), torch.tensor([0.2, 0.5, 0.3]))
    ftpo = posttrain.Antidoom_FTPO()
    assert ftpo.first_offending_token([9, 4, 5, 4, 5, 4, 5, 4, 5]) == 3
    assert ftpo.first_offending_token([9, 4, 5, 4, 6, 4, 5, 4, 5]) is None
    logits = torch.zeros(1, 4, requires_grad=True)
    reference = torch.zeros_like(logits, requires_grad=True)
    ftpo(logits, reference, torch.tensor([[1, 2]]), torch.tensor([0])).backward()
    assert logits.grad[0, 0] > 0 and (logits.grad[0, 1:3] < 0).all()
    assert logits.grad[0, 3] == 0 and reference.grad is None
