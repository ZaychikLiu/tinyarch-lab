"""CPU reference checks for diffusion, scaling, and data research mechanisms."""

import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tinyarch_lab.data import (
    BytePiece090_BoundaryCalibrator,
    ByteTokenizer,
    ConvexTok_SharedBudget,
    CorpusDedupCollisionAudit,
    FastMix_Hypergradient,
    GCLLM_CascadeAudit,
    audit_benchmark_leakage,
    audit_multilingual_fertility,
    calibrate_blackbox_contamination,
    check_tokenizer_parity,
    exact_mcnemar_matched_items,
    fit_mixeval_bradley_terry,
)
from tinyarch_lab.dlm import (
    AdaptiveParallelDecoding,
    CorrectorSampler,
    D2F_PipelineScheduler,
    ExactUniformCategoricalELBO,
    FourierSampler_DLM,
    JacobiForcing_Recycle,
    LetEOSLead_DLM,
    MaskedDiffusionLM,
    MDMPrime_Digits,
    reweighted_variational_dlm_loss,
)
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.scaling import (
    BNSL_DownstreamExtrapolator,
    LossToLoss_And_FLP,
    NeuNeu_TokenProbForecast,
    SelectiveRepetitionDoseLaw,
    SMELT_MoEScaling,
    StepLaw_LRSurface,
    fit_farseer_difference_surface,
    fit_parcae_lifetime_compute,
    fit_universal_role_norm_scaling,
    fit_vocabulary_capacity_law,
    gaussian_measurement_noise_info,
)


def _masked_model():
    config = LMConfig(
        vocab_size=11, seq_len=16, d_model=16, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=24, dropout=0
    )
    return MaskedDiffusionLM(config, mask_token_id=0)


def test_mdlm_unit_weight_is_exact_and_proposal_density_reweights():
    model = _masked_model()
    clean = torch.tensor([[1, 2, 3, -100], [2, 5, 2, 8]])
    noisy = torch.tensor([[0, 2, 0, -100], [2, 0, 2, 8]])
    time = torch.tensor([0.25, 0.75])
    baseline = model(noisy, clean, t=time)
    logits, mask = baseline["logits"], baseline["mask"]
    objective = reweighted_variational_dlm_loss
    assert torch.equal(objective(logits, clean, mask, time), baseline["ce_loss"])
    # Uniform target times under the proposal density q(t)=2t.
    weighted = objective(logits, clean, mask, time, weight=lambda t: 2 * t, proposal_density=lambda t: 2 * t)
    assert torch.equal(weighted, baseline["ce_loss"])
    ce = F.cross_entropy(logits.transpose(1, 2), clean, reduction="none")
    torch.testing.assert_close(objective(logits, clean, mask, time, weight=lambda t: t), ce[mask].sum() / 7)
    with pytest.raises(ValueError, match="nondecreasing"):
        objective(logits, clean, mask, time, weight=lambda t: 1 - t)
    with pytest.raises(ValueError, match="density"):
        objective(logits, clean, mask, time, proposal_density=0)


def test_mdlm_ignores_uncorrupted_tokens_at_unit_time_with_tiny_proposal_density():
    logits = torch.tensor([[[float("nan"), 0.0], [1.0, 0.0]]], requires_grad=True)
    loss = reweighted_variational_dlm_loss(
        logits,
        torch.tensor([[0, 1]]),
        torch.tensor([[False, True]]),
        1.0,
        proposal_density=torch.tensor([[1e-40, 1.0]]),
    )
    expected = F.cross_entropy(logits[:, 1], torch.tensor([1])) / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(logits.grad[0, 0], torch.zeros(2))
    expected_grad = torch.tensor([1.0, -1.0]) * torch.sigmoid(torch.tensor(1.0)) / 2
    torch.testing.assert_close(logits.grad[0, 1], expected_grad)


def test_corrector_zero_preserves_predictor_and_rng_and_positive_revision_is_bounded():
    model = _masked_model()
    original = torch.tensor([[7, 0, 6, 0, 0], [8, 0, 2, 0, 3]])
    rng_a, rng_b = (torch.Generator().manual_seed(405) for _ in range(2))
    expected = model.sample(input_ids=original, steps=2, generator=rng_a)
    actual = CorrectorSampler().sample(model, original, steps=2, generator=rng_b)
    assert torch.equal(actual, expected)
    assert torch.equal(rng_a.get_state(), rng_b.get_state())

    class Predictor(torch.nn.Module):
        mask_token_id = 0

        def __init__(self):
            super().__init__()
            self.mask_counts = []

        def sample(self, *, input_ids, **kwargs):
            mask = input_ids.eq(0)
            self.mask_counts.append(mask.sum(-1).tolist())
            return input_ids.masked_fill(mask, len(self.mask_counts))

        def forward(self, ids):
            return torch.zeros((*ids.shape, 11))

    predictor = Predictor()
    revised = CorrectorSampler(corrections=2, remask_fraction=0.5).sample(predictor, original)
    assert predictor.mask_counts == [[3, 2], [2, 1], [2, 1]]
    assert revised.tolist() == [[7, 3, 6, 3, 1], [8, 3, 2, 1, 3]]
    assert predictor.training


def test_adaptive_parallel_decoding_shares_noise_and_stops_at_first_disagreement():
    diffusion = torch.tensor([[[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [0.0, 2.0]]])
    conditional = torch.tensor([[[0.0, 6.0], [0.0, 4.0], [0.0, 7.0], [0.0, 2.0]]])
    shared = torch.tensor([[[0.0, 0.0], [1.5, 0.0], [0.0, 0.0], [0.0, 0.0]]])

    def ar(draft):
        assert draft.tolist() == [[0, 0, 0, 1]]
        return conditional

    draft, accepted = AdaptiveParallelDecoding(R=0.5).step(diffusion, ar, gumbels=shared)
    assert accepted.tolist() == [2] and draft[:, :2].tolist() == [[0, 0]]
    assert AdaptiveParallelDecoding(R=1).step(diffusion, ar, gumbels=shared)[1].item() == 4
    restricted_diffusion = diffusion.clone()
    restricted_ar = conditional.clone()
    restricted_diffusion[0, 1, 0] = -torch.inf
    restricted_ar[0, 1, 1] = -torch.inf
    with pytest.raises(ValueError, match="product-logit row"):
        AdaptiveParallelDecoding().step(restricted_diffusion, restricted_ar, gumbels=shared)


def test_d2f_activates_overlapping_blocks_and_forces_progress_only_when_full():
    prompt = torch.tensor([[8, 9]])

    def denoise(canvas):
        return torch.zeros((*canvas.shape, 10))

    result, trace = D2F_PipelineScheduler(3, 0.3, 0.95, 0.99).sample(denoise, prompt, 7, mask_token_id=0)
    assert trace[1] == {"full": (0,), "semi": (1,), "confirmed": {0: 1, 1: 0}, "canvas_length": 8}
    assert result.tolist() == [[8, 9, 1, 1, 1, 1, 1, 1, 1]]
    assert any(event["full"] == (1,) for event in trace)
    assert trace[-1]["canvas_length"] == 9


def test_jacobi_recycles_and_commits_only_greedy_causal_prefixes():
    table = torch.randint(5, (40, 5), generator=torch.Generator().manual_seed(0))

    def verify(prefix, drafts):
        contexts = torch.cat((prefix[0, -1:].expand(drafts.size(0), 1), drafts[:, :-1]), dim=-1)
        positions = torch.arange(prefix.size(-1), prefix.size(-1) + drafts.size(-1))
        return table[positions, contexts]

    prompt = torch.tensor([[2]])
    result, trace = JacobiForcing_Recycle().sample(verify, prompt, 25, draft_token_id=0)
    control, control_trace = JacobiForcing_Recycle(pool_size=0).sample(verify, prompt, 25, draft_token_id=0)
    expected = [2]
    for pos in range(1, 26):
        expected.append(int(table[pos, expected[-1]]))
    assert result.tolist() == control.tolist() == [expected]
    assert any(row["branch"] > 0 for row in trace)
    assert all(row["candidates"] == 1 for row in control_trace)
    assert all(row["accepted"] <= 4 for row in trace)


def test_eos_corruption_and_canvas_grows_only_when_needed():
    sampler = LetEOSLead_DLM(0, 4, block_size=2, confidence_threshold=1)
    clean = torch.tensor([[9, 4, 5, 4], [4, 2, -100, 4]])
    editable = torch.tensor([[False, False, True, True], [False, True, True, True]])
    corrupted, mask = sampler.corrupt(clean, 0, editable_mask=editable)
    assert corrupted.tolist() == [[9, 4, 5, 0], [4, 2, -100, 0]]
    assert mask.sum().item() == 2
    canvases = []

    def denoise(canvas):
        canvases.append(canvas.shape[1])
        logits = torch.zeros((*canvas.shape, 10))
        logits[..., 3] = 2
        if canvas.size(1) >= 6:
            logits[:, 4, 4] = 10
        return logits

    result = sampler.sample(denoise, torch.tensor([[9, 4]]), 9)
    assert canvases == [4, 4, 6, 6]
    assert result.tolist() == [[9, 4, 3, 3, 4]]


def test_fourier_passband_moves_from_constant_to_nyquist():
    alternating = torch.tensor([1.0, -1.0] * 4).view(1, 8, 1)
    hidden = torch.cat((torch.full_like(alternating, 2), alternating), dim=-1)
    bands = FourierSampler_DLM(bandwidth=0.2)
    early, late = (bands.filter(hidden, step, 3) for step in (0, 2))
    torch.testing.assert_close(early[..., 0], hidden[..., 0])
    torch.testing.assert_close(early[..., 1], torch.zeros_like(hidden[..., 1]))
    torch.testing.assert_close(late[..., 0], torch.zeros_like(hidden[..., 0]))
    torch.testing.assert_close(late[..., 1], hidden[..., 1])
    assert FourierSampler_DLM(bandwidth=1).filter(hidden, 1, 3) is hidden


def test_fourier_identity_and_zero_guidance_share_confidence_control():
    ids = torch.tensor([[2, 0, 0, 0, 0], [0, 0, 3, 0, 0]])

    def denoise(tokens):
        hidden = F.one_hot(tokens, 5).float()
        logits = hidden.roll(1, dims=-1) * 3
        return logits, hidden

    a, b = (torch.Generator().manual_seed(11) for _ in range(2))
    identity = FourierSampler_DLM(bandwidth=1).sample(denoise, ids, mask_token_id=0, steps=3, generator=a)
    control = FourierSampler_DLM(bandwidth=0.3, beta_max=0).sample(denoise, ids, mask_token_id=0, steps=3, generator=b)
    assert torch.equal(identity, control) and torch.equal(a.get_state(), b.get_state())
    assert torch.equal(identity[ids.ne(0)], ids[ids.ne(0)]) and not identity.eq(0).any()


def test_exact_uniform_categorical_posterior_kl_matches_dense_bayes():
    schedule = ExactUniformCategoricalELBO((1.0, 0.75, 0.45, 0.0))
    logits = torch.tensor([[[0.0, 2.0, 1.0], [2.0, 0.0, 1.0]]], dtype=torch.double, requires_grad=True)
    clean, noisy = torch.tensor([[2, 1]]), torch.tensor([[1, 0]])
    prior_kernel = 0.75 * torch.eye(3, dtype=torch.double) + 0.25 / 3
    bridge = 0.6 * torch.eye(3, dtype=torch.double) + 0.4 / 3
    expected = []
    for column in range(2):
        q = prior_kernel * bridge[:, noisy[0, column]]
        q = q / q.sum(-1, keepdim=True)
        p = logits[0, column].softmax(-1) @ q
        truth = q[clean[0, column]]
        expected.append(torch.sum(truth * (truth.log() - p.log())))
    result = schedule.step_loss(logits, clean, noisy, 2)
    torch.testing.assert_close(result[0], torch.stack(expected), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        schedule.step_loss(logits, clean, noisy, 1)[0], F.cross_entropy(logits[0], clean[0], reduction="none")
    )
    result.sum().backward()
    assert logits.grad.abs().sum().item() > 0

    def perfect(noisy, step):
        return torch.where(F.one_hot(clean, 3).bool(), 0.0, -torch.inf)

    assert schedule.loss(perfect, clean, 3, generator=torch.Generator().manual_seed(3)).item() == pytest.approx(
        0, abs=1e-7
    )


def test_mdmprime_digit_roundtrip_rejects_unused_and_masked_codes():
    codec = MDMPrime_Digits(17, 3)
    ids = torch.arange(17).view(1, 17)
    digits = codec.encode(ids)
    assert digits.shape == (1, 17, 3)
    assert digits[0, 16].tolist() == [1, 2, 1]
    assert torch.equal(codec.decode(digits), ids)
    for invalid in ([[2, 2, 2]], [[0, 3, 0]]):
        with pytest.raises(ValueError):
            codec.decode(torch.tensor(invalid))


@pytest.mark.parametrize("text", ["ababa", "中éa", b"\xffa", ""])
def test_bytepiece_viterbi_matches_exhaustive_segmentation_for_each_prior(text):
    model = BytePiece090_BoundaryCalibrator({"ab": 100, "a": 2, "é": 10, "中": 4}).fit(["abab abba", "中éa", "中ab"])
    for calibrated in (False, True):
        report = model.check_parity(text, calibrated=calibrated)
        raw = text.encode() if isinstance(text, str) else text
        assert report["passed"]
        assert report["segmentations_checked"] == 2 ** max(0, len(raw) - 1)
        assert b"".join(map(bytes.fromhex, report["pieces_hex"])) == raw
    matrix = model.transition_matrix(b"aab")
    assert all(sum(row) == pytest.approx(1) for row in matrix)
    assert matrix != model.transition_matrix(b"aab", calibrated=False)


def test_bytepiece_reestimated_boundaries_change_the_viterbi_path():
    model = BytePiece090_BoundaryCalibrator({"a": 100, "b": 100}).fit(["ababab" * 100])
    assert model.viterbi("abab", calibrated=False)[0] == (b"abab",)
    assert model.viterbi("abab")[0] == (b"a", b"b", b"a", b"b")


def test_bytepiece_boundary_rounded_to_one_has_finite_log_scores():
    model = BytePiece090_BoundaryCalibrator({"a": 1e20}).fit(["abab"])
    pieces, score = model.viterbi("aa")
    assert pieces == (b"a", b"a")
    assert math.isfinite(score)
    assert model.check_parity("aa")["passed"]


def test_gcllm_counts_unsupported_text_filter_errors_and_referrals():
    html = ["<p>real text</p>", "<p>spam</p>", "<p>other</p>", "<p>referred</p>"]
    scores = dict(zip(html, (0.9, 0.9, 0.1, 0.5)))
    rows = [
        {"id": i, "html": page, "reference_text": reference, "keep": keep}
        for i, (page, reference, keep) in enumerate(
            zip(html, ["real text", "", "other", "referred"], [True, False, True, True])
        )
    ]
    model = GCLLM_CascadeAudit(
        "extract-1",
        "filter-2",
        lambda page: "real added" if page == html[0] else "spam",
        [("fast", scores.__getitem__, 0.2, 0.8)],
    )
    report = model.audit(rows)
    assert report["filter_precision"] == 0.5 and report["filter_recall"] == pytest.approx(1 / 3)
    assert report["extraction_f1"] == pytest.approx(2 / 7)
    assert report["unsupported_token_rate"] == pytest.approx(1 / 3)
    assert report["referral_rate"] == 0.25 and report["items"][3]["keep"] is None
    assert (report["extraction_spec_version"], report["filter_spec_version"]) == ("extract-1", "filter-2")


def test_gcllm_grounding_preserves_inline_words_and_block_boundaries():
    html = "<p>exam<b>ple</b></p><p>next<br/>line</p><script>hidden</script>"
    model = GCLLM_CascadeAudit(
        "extract-1", "filter-2", lambda _: "example next line", [("fast", lambda _: 1.0, 0.2, 0.8)]
    )
    report = model.audit([{"id": "one", "html": html, "reference_text": "example next line", "keep": True}])
    assert report["unsupported_token_rate"] == 0.0
    assert report["extraction_f1"] == 1.0


def test_dedup_layers_propagate_contamination_across_families():
    train = [
        {"id": "a", "text": "Cat sits on blue mat", "split": "train"},
        {"id": "copy", "text": "Cat sits on blue mat", "split": "train"},
    ]
    benchmark = [
        {"id": "a", "text": "cat sits  on blue mat", "split": "test"},
        {"id": "near", "text": "cat sits on blue rug", "split": "test", "family": "f"},
        {"id": "paraphrase", "text": "fluffy animal resting", "split": "test", "family": "f"},
        {"id": "unrelated", "text": "pasta salad", "split": "test"},
    ]
    report = audit_benchmark_leakage(train, benchmark, shingle_size=2, threshold=0.6)
    assert report["affected_ids"] == ["a", "near", "paraphrase"]
    assert report["leakage_rate"] == 0.75
    benchmark[0] = {**benchmark[0], "id": "normalized"}
    audit = CorpusDedupCollisionAudit(shingle_size=2, threshold=0.6).audit(train + benchmark)
    assert not audit["family_disjoint"]
    assert set(audit["counts"]) == {"exact", "normalized", "near", "family"}


def test_fastmix_gradient_matches_analytic_direction_and_finite_difference():
    model = FastMix_Hypergradient([lambda t: t[0] ** 2, lambda t: 3 * t[1]], lambda t: t.square().sum(), lr=0.2)
    result = model.evaluate([3, 4], [0.0, 0.0])
    assert result["updated_parameters"] == pytest.approx([2.4, 3.7])
    assert result["weight_gradient"] == pytest.approx([-0.2 * 6 * 4.8, -0.2 * 3 * 7.4])
    assert result["logit_gradient"] == pytest.approx([-0.33, 0.33])
    assert result["finite_difference"] == pytest.approx(result["logit_gradient"], abs=1e-8)


def test_convextok_vocabulary_budget_is_shared_between_documents():
    report = ConvexTok_SharedBudget(["abab", "abab", "cdcd"], ["ab", "cd"], 1).solve()
    assert report["exact_vocabulary"] == (b"ab",)
    assert report["exact_cost"] == 8
    assert report["relaxed_cost"] <= report["exact_cost"] <= report["rounded_cost"]
    assert len(report["rounded_vocabulary"]) <= 1
    assert sum(report["relaxed_activations"]) <= 1 + 1e-8
    fractional = ConvexTok_SharedBudget([b"bcaaabc", b"bbbab"], [b"aa", b"abc", b"ba", b"bb", b"bc", b"bca"], 3).solve()
    assert [fractional[key] for key in ("relaxed_cost", "exact_cost", "rounded_cost")] == [6.5, 7, 8]


def test_tokenizer_audits_report_byte_fragments_bom_and_fertility():
    class StripBOM(ByteTokenizer):
        def encode(self, text, *, add_bos=False, add_eos=False):
            return super().encode(text.removeprefix("\ufeff"), add_bos=add_bos, add_eos=add_eos)

    byte = ByteTokenizer()
    fertility = audit_multilingual_fertility(byte, {"en": ["a word"], "zh": [("中文", 2)]})
    assert fertility["languages"]["en"]["tokens_per_word"] == 3
    assert fertility["languages"]["zh"]["tokens_per_codepoint"] == 3
    assert check_tokenizer_parity(byte, ByteTokenizer())["passed"]
    report = check_tokenizer_parity(byte, StripBOM(), ["\ufeff中"])
    assert not report["passed"]
    assert report["lossy_roundtrips"] == [{"sample": "\ufeff中", "reference": False, "candidate": True}]
    mismatch = report["differences"][0]
    assert mismatch["reference"]["fragment_hex"] == ["ef", "bb", "bf", "e4", "b8", "ad"]
    assert "explicit_special_ids" in mismatch["fields"]


def test_tokenizer_parity_supports_fast_tokenizers_with_bos():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<bos>": 0, "<eos>": 1, "hello": 2}, unk_token="hello"))
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<bos>", eos_token="<eos>")
    report = check_tokenizer_parity(tokenizer, tokenizer, ["hello"])
    assert report["passed"]
    assert report["reference_special_ids"] == {"bos": 0, "eos": 1, "pad": None}
    assert report["lossy_roundtrips"] == []


def test_contamination_calibration_uses_conservative_ties_and_mcnemar_is_exact():
    probe = calibrate_blackbox_contamination([0.0, 0.1, 0.2, 0.2], [0.2, 0.3], alpha=0.25)
    assert probe["p_values"] == [0.6, 0.2] and probe["flagged"] == [False, True]
    report = exact_mcnemar_matched_items([False] * 5 + [True], [True] * 6)
    assert report["candidate_only"] == 5 and report["both_correct"] == 1
    assert report["p_value"] == 0.0625


def test_bradley_terry_uncertainty_and_simpson_reversal():
    rows = []
    for group, model, wins, total in [
        ("easy", "A", 9, 10),
        ("easy", "B", 80, 100),
        ("hard", "A", 20, 100),
        ("hard", "B", 1, 10),
    ]:
        rows.extend((model, "C", int(i < wins), group) for i in range(total))
    report = fit_mixeval_bradley_terry(rows, ridge=0.05)
    ranking = report["ranking"]
    assert ranking[0]["model"] == "B" and ranking[-1]["model"] == "A"
    assert all(row["score_interval"][0] < row["score"] < row["score_interval"][1] for row in ranking)
    assert any(set(reversal["models"]) == {"A", "B"} for reversal in report["simpson_reversals"])


def test_farseer_same_model_differences_ignore_arbitrary_model_offsets():
    sizes = np.array([16, 32, 64, 128, 256])
    tokens = 64 * 2.0 ** np.arange(7)
    exponent = 0.25 * np.exp(0.4 * (sizes / 64) ** 0.2)
    amplitude = 3 * np.exp(0.2 * (sizes / 64) ** 0.3)
    records, shifted = [], []
    for n, a, b, offset in zip(sizes, exponent, amplitude, [2.0, -5.0, 1.0, 3.0, -2.0]):
        for d in tokens:
            loss = 1 + 2 / n**0.15 + b * d**-a
            records.append({"N": n, "D": d, "loss": loss})
            shifted.append({"N": n, "D": d, "loss": loss + offset})
    original = fit_farseer_difference_surface(records, ratio=2)
    other = fit_farseer_difference_surface(shifted, ratio=2)
    np.testing.assert_allclose(original.data_parameters(sizes), [exponent, amplitude], rtol=2e-5)
    np.testing.assert_allclose(original.data_parameters(sizes), other.data_parameters(sizes), rtol=2e-6)
    allocated = original.optimal_allocation(6 * 64 * 256, n_bounds=(32, 120), d_bounds=(128, 512))
    assert allocated["N"] * allocated["D"] * 6 == pytest.approx(allocated["C"])
    assert 32 <= allocated["N"] <= 120 and 128 <= allocated["D"] <= 512
    with pytest.raises(ValueError, match="feasible"):
        original.optimal_allocation(1)


def test_bnsl_rolls_over_whole_compute_levels_and_bootstraps_both_paths():
    compute = 2.0 ** np.arange(1, 11)
    repeated = np.repeat(compute, 2)
    losses = 1.8 + repeated**-0.35
    scores = 1.5 - 0.4 * losses
    fitted = BNSL_DownstreamExtrapolator(n_breaks=0).fit(repeated, scores, losses)
    compare = fitted.rolling_holdout(n_holdouts=2)
    assert [fold["compute"] for fold in compare["folds"]] == compute[-2:].tolist()
    assert all(fold["train_max_compute"] < fold["compute"] and len(fold["actual"]) == 2 for fold in compare["folds"])
    assert max(compare["direct_rmse"], compare["via_loss_rmse"]) < 1e-5
    for path in ("direct", "via_loss"):
        ci = fitted.bootstrap_ci(2048, path=path, n_bootstrap=8, seed=7)
        assert ci["lower"] <= ci["upper"] and ci["n_successful"] >= 2
        assert ci["prediction"] == pytest.approx(0.78 - 0.4 * 2048**-0.35, abs=1e-5)
    with pytest.raises(ValueError, match="distinct scales"):
        BNSL_DownstreamExtrapolator(n_breaks=2).fit(repeated[:14], scores[:14])


def test_bnsl_bootstrap_rejects_refits_with_an_unsupported_break():
    compute = 2.0 ** np.arange(1, 9)
    scores = 1.5 - compute**-0.3
    model = BNSL_DownstreamExtrapolator(n_breaks=1).fit(np.tile(compute, 2), np.tile(scores, 2))
    assert not model.fit_result_["direct"]["identifiable"]
    with pytest.raises(ValueError, match="Too few identifiable bootstrap"):
        model.bootstrap_ci(512, blocks=np.repeat([0, 1], 8), n_bootstrap=3)


def test_loss_to_loss_and_flp_recovers_shifted_power_then_compute_score():
    compute = np.geomspace(2, 512, 12)
    source = 1.2 + compute**-0.3
    target = 0.9 + 0.8 * (source - 1.2) ** 1.3
    scores = 1.2 - 0.4 * source
    model = LossToLoss_And_FLP().fit(
        source, target, source_floor=1.2, target_floor=0.9, compute=compute, scores=scores, chance_floor=0.5
    )
    assert model.predict_loss(1.5) == pytest.approx(0.9 + 0.8 * 0.3**1.3, abs=1e-6)
    assert model.predict(1024) == pytest.approx(1.2 - 0.4 * (1.2 + 1024**-0.3), abs=1e-5)


def test_neuneu_uses_probability_distributions_and_observed_prefix():
    nll = [[1.0, 1.0, 1.0], [0.2, 1.0, 1.8], [1.0, 1.0, 1.0], [0.2, 1.0, 1.8]]
    prefixes = [[0.2, 0.3], [0.2, 0.3], [0.4, 0.5], [0.4, 0.5]]
    targets = [0.2, 0.45, 0.55, 0.8]
    assert np.mean(nll, axis=1) == pytest.approx([1] * 4)
    model = NeuNeu_TokenProbForecast(quantiles=(0.1, 0.5, 0.9), epochs=240).fit(nll * 6, prefixes * 6, targets * 6)
    similar_unseen = [[0.99, 1.0, 1.01], [0.22, 1.0, 1.78], [0.99, 1.0, 1.01], [0.22, 1.0, 1.78]]
    p = model.predict(similar_unseen, prefixes)
    assert np.all(np.diff(p, axis=-1) >= 0)
    assert p[1, 1] > p[0, 1] + 0.15
    assert p[2, 1] > p[0, 1] + 0.15
    assert model.fit_result_["pinball"] < 0.03


def test_role_norm_reconstructs_growing_shrinking_and_zero_span():
    rows = [
        {"role": "attention", "steps": [0, 10, 20], "norms": [2, 3, 6]},
        {"role": "attention", "steps": [0, 20, 40], "norms": [9, 8, 5]},
        {"role": "attention", "steps": [0, 5, 10], "norms": [4, 4, 4]},
        {"role": "attention", "modality": "image", "steps": [0, 5, 10], "norms": [2, 5, 6]},
    ]
    fit = fit_universal_role_norm_scaling(rows)
    assert fit.predict("attention", [0, 0.5, 1], 9, 5) == pytest.approx([9, 8, 5])
    assert fit.predict("attention", 0.5, 20, 28) == pytest.approx(22)
    assert fit.predict("attention", 0.5, 20, 28, modality="image") == pytest.approx(26)
    assert [record["rmse"] for record in fit.runs] == pytest.approx([0, 0, 0, 0])
    assert fit.runs[2]["normalized"] is None and fit.runs[2]["reconstructed"] == [4, 4, 4]


def test_gaussian_measurement_noise_information_matches_orthogonal_sample():
    signal = np.array([-1, -1, 1, 1])
    noise = np.array([-2, 2, -2, 2])
    info = gaussian_measurement_noise_info(1.0, 3.0, 1.0, y=signal, observed=signal + noise)
    expected = 0.5 * math.log1p(1 / 4)
    assert info["theoretical_mi"] == pytest.approx(expected)
    assert info["empirical_mi"] == pytest.approx(expected)
    sweep = gaussian_measurement_noise_info(1, 1, [0, 2, 4])
    assert sweep["theoretical_mi"] == pytest.approx(0.5 * np.log1p(1 / np.array([1, 3, 5])))


def test_gaussian_empirical_mi_is_invariant_under_extreme_rescaling():
    y = np.array([-1, -1, 1, 1])
    observed = y + np.array([-2, 2, -2, 2])
    expected = 0.5 * math.log1p(1 / 4)
    for a, b in [(1e-200, 1e-200), (1e200, -1e-200), (1e200, 1e200)]:
        result = gaussian_measurement_noise_info(1, 3, 1, y=a * y, observed=b * observed)
        assert result["empirical_mi"] == pytest.approx(expected)


def test_bnsl_breaks_are_ordered_and_separately_supported():
    x = np.linspace(0.0, 9.0, 36)
    exponent = -0.15 * x
    for center, change, width in [(2.8, 0.35, 0.18), (6.1, -0.3, 0.25)]:
        exponent -= change * width * np.logaddexp(0, (x - center) / width)
    scores = 1.4 - np.exp(exponent)
    model = BNSL_DownstreamExtrapolator(n_breaks=2).fit(np.exp(x), scores)
    report = model.fit_result_["direct"]
    positions = np.log([one["d"] for one in report["breaks"]])
    assert report["identifiable"]
    assert positions == pytest.approx([2.8, 6.1], abs=0.12)


def test_selective_repetition_finds_interior_harm_and_fresh_token_tradeoff():
    counts = np.array([1, 2, 4, 8, 16, 24, 40, 64, 100])
    losses = 1.5 + 0.2 * np.exp(-0.5 * (np.log(counts / 16) / 0.55) ** 2)
    fresh = np.geomspace(8, 64, 12)
    law = SelectiveRepetitionDoseLaw().fit(counts, losses, fresh_tokens=fresh, fresh_losses=1.2 + 2 * fresh**-0.5)
    assert law.fit_result_["interior_harm_peak"]
    assert law.fit_result_["peak_repeats"] == pytest.approx(16, rel=0.02)
    exchange = law.fresh_token_exchange(16, 40)
    assert exchange["fresh_equivalent_tokens"] == pytest.approx(16, rel=0.02)
    assert exchange["fresh_tokens_lost"] == pytest.approx(24, rel=0.02)


def test_smelt_identifies_separate_compute_sparsity_and_data_effects():
    f, s, d = np.asarray(list(itertools.product([12, 40, 80], [0.0, 0.5, 0.85], [40, 160, 640]))).T
    loss = 1.2 + 2 * (1 - s) ** 0.4 * f**-0.3 + 3 * d**-0.25
    model = SMELT_MoEScaling().fit(f, s, d, loss)
    assert model.fit_result_["identifiable"]
    np.testing.assert_allclose(model.predict(f, s, d), loss, rtol=1e-5)
    assert model.fit_result_["b"] == pytest.approx(0.4, rel=1e-3)
    with pytest.raises(ValueError):
        SMELT_MoEScaling().fit(f, np.zeros_like(s), d, loss)


def test_step_law_reports_plateau_regret_at_measured_rates():
    rows = []
    for n, d in itertools.product([32, 128], [64, 512]):
        optimum = 0.5 * n**-0.25 * d**-0.15
        for factor, regret in [(0.3, 0.12), (0.7, 0.006), (1, 0), (1.4, 0.005), (3, 0.09)]:
            rows.append({"N": n, "D": d, "lr": factor * optimum, "loss": 2 + regret})
    law = StepLaw_LRSurface().fit(rows, regret_tolerance=0.01)
    assert law.fit_result_["b"] == pytest.approx(-0.25)
    assert law.fit_result_["c"] == pytest.approx(-0.15)
    optimum = law.predict(32, 64)
    result = law.plateau_regret(32, 64, 1.4 * optimum)
    assert result["regret"] == pytest.approx(0.005)
    assert result["in_plateau"] and not result["minimum_at_boundary"]
    assert law.plateau_regret(32, 64, 5 * optimum)["regret"] is None


def test_vocabulary_capacity_fits_vocabulary_and_non_vocabulary_terms():
    def loss(n, v, d):
        return -2.1 + 3 * n**-0.3 + 2 * v**-0.4 + 4 * d**-0.3

    rows = [
        {"N_nv": n, "N_v": v, "D": d, "loss": loss(n, v, d)}
        for n, v, d in itertools.product([32, 128, 512], [10, 40, 160], [64, 512, 4000])
    ]
    model = fit_vocabulary_capacity_law(rows)
    assert model["identifiable"]
    assert model["alpha2"] == pytest.approx(0.4, rel=1e-3)
    assert model.predict(48, 23, 100) == pytest.approx(loss(48, 23, 100), abs=1e-6)


def test_vocabulary_allocation_compares_interior_integers_near_a_bound():
    compute, n_fixed, width = 1e6, 1000, 16
    alpha, alpha_vocab, b = 0.3, 0.4, 4
    # Choose the vocabulary amplitude so the continuous optimum is at 1001.
    v_params = 1001 * width
    a_vocab = alpha * b * (6 / compute) ** alpha * (n_fixed + v_params) ** (alpha - 1)
    a_vocab *= v_params ** (alpha_vocab + 1) / alpha_vocab
    rows = [
        {"N_nv": n, "N_v": v, "D": d, "loss": -2.1 + 3 * n**-alpha + a_vocab * v**-alpha_vocab + b * d**-alpha}
        for n, v, d in itertools.product([32, 128, 512], [1024, 4096, 16384], [64, 512, 4000])
    ]
    model = fit_vocabulary_capacity_law(rows)
    plan = model.optimal_vocabulary(compute, n_fixed, width, vocab_bounds=(1000, 10000))
    vocab = np.arange(1000, 10001)
    actual_losses = model.predict(n_fixed, width * vocab, compute / (6 * (n_fixed + width * vocab)))
    assert plan["V"] == vocab[actual_losses.argmin()] == 1001
    assert plan["loss"] == pytest.approx(actual_losses.min())


def test_parcae_allocates_training_and_inference_under_one_lifetime_budget():
    def loss(n, d, mu, t):
        return 1.1 + 2 * n**-0.3 + 3 * d**-0.25 + 0.15 * math.exp(-0.8 * t / mu)

    rows = [
        {"effective_params": n, "D": d, "mu": mu, "T": t, "loss": loss(n, d, mu, t)}
        for n, d, mu, t in itertools.product([32, 128, 512], [64, 256, 1024], [2, 4], [1, 3, 6])
    ]
    model = fit_parcae_lifetime_compute(rows)
    assert model["identifiable"]
    assert model.predict(55, 300, 3, 5) == pytest.approx(loss(55, 300, 3, 5), abs=1e-6)
    plan = model.optimal_allocation(100_000, 50, loop_params=10, fixed_params=12, min_train_tokens=40)
    assert plan["train_compute"] + plan["inference_compute"] == pytest.approx(100_000)
    assert plan["inference_compute"] == 2 * (12 + 10 * plan["inference_recurrence"]) * 50
    assert 2 <= plan["train_recurrence"] <= 4 and plan["D"] >= 40
    with pytest.raises(ValueError, match="infeasible"):
        model.optimal_allocation(1_000, 50, loop_params=10, fixed_params=12, min_train_tokens=40)
