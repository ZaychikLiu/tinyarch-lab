"""Independent CPU oracles for frontier decoding and systems mechanisms."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from threading import Event

import pytest
import torch

from tinyarch_lab import inference, systems


def test_deepconf_offline_equivalence_and_early_pruning_saves_callback_work():
    def row(score):
        first = math.exp(-score)
        return torch.tensor([first, (1 - first) / 2, (1 - first) / 2], dtype=torch.float64).log()

    traces = (
        ((0.3, 0.3, 0.3), "a"),
        ((0.7, 0.7, 0.7), "b"),
        ((0.9, 0.1, 0.1, 0.9), "a"),
        ((0.6, 0.6, 0.6), "b"),
    )
    logp_and_answers = [(torch.stack([row(score) for score in scores]), answer) for scores, answer in traces]
    observed_steps = []

    def trace_factory(index):
        logprobs, answer = logp_and_answers[index]
        for position, logp in enumerate(logprobs):
            observed_steps.append((index, position))
            yield logp
        return answer

    controller = inference.DeepConf(top_k=1, window_size=2, warmup_traces=2, keep_fraction=0.5)
    expected_scores = (0.3, 0.7, 0.1, 0.6)
    for (logp, _), score in zip(logp_and_answers, expected_scores):
        assert controller.trace_score(logp) == pytest.approx(score)
    unpruned = controller.run(trace_factory, 4, prune_off=True)
    offline = controller.offline(logp_and_answers)
    assert unpruned.answer == offline.answer == "b"
    assert unpruned.threshold is None and offline.threshold is None
    assert unpruned.scores == pytest.approx(offline.scores)
    assert unpruned.votes == offline.votes
    assert (2, 3) in observed_steps

    observed_steps.clear()
    pruned = controller.run(trace_factory, 4, early_stop=False)
    assert pruned.answer == "b"
    assert pruned.threshold == pytest.approx(0.5)
    assert pruned.pruned_traces == 1
    assert (2, 2) in observed_steps and (2, 3) not in observed_steps


def test_multiverse_dag_masks_shared_ancestors_without_cross_branch_leaks():
    dag = inference.MultiverseDAG()
    dag.add_node("root", (10, 11))
    dag.add_node("left", (20, 21), parents=("root",))
    dag.add_node("right", (30,), parents=("root",))
    dag.add_node("join", (40,), parents=("left", "right"))
    assert dag.context("right") == (10, 11, 30)
    assert dag.context("join") == (10, 11, 20, 21, 30, 40)
    expected = torch.tensor(
        [
            [1, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 0, 0, 1, 0],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(dag.causal_mask(), expected)
    with pytest.raises(ValueError):
        dag.add_dependency("root", "join")
    assert torch.equal(dag.causal_mask(), expected)


def test_pacore_carries_prior_round_messages_and_enforces_callback_budgets():
    prompt = (4, 9)
    generation_budget, context_budget, message_budget = 12, 9, 1
    rounds, branches = 2, 2
    controller = inference.PaCoRe(rounds, branches, generation_budget, context_budget, message_budget)
    generated, compacted, synthesized = [], [], []

    def generate(context, limit, round_index, branch_index):
        assert len(context) + limit <= context_budget
        if round_index == 0:
            assert context == prompt
        else:
            assert context == (*prompt, 97)
        trajectory = (10 + round_index * branches + branch_index,) * limit
        generated.append(trajectory)
        return trajectory

    def compact(trajectory, limit):
        assert 0 <= limit <= message_budget
        message = trajectory[:limit]
        compacted.append(message)
        return message

    def synthesize(prefix, messages, limit):
        assert prefix == prompt
        count = sum(map(len, messages))
        assert count > 0 and len(prefix) + count + limit <= context_budget
        synthesized.append(messages)
        return (97,)[:limit]

    result = controller.run(prompt, generate, compact, synthesize)
    assert len(generated) == len(compacted) == rounds * branches
    assert result.generated_tokens == sum(map(len, generated)) + result.synthesis_tokens
    assert result.generated_tokens <= generation_budget
    assert synthesized == [((10,), (11,)), ((12,), (13,))]


def test_suffix_decoding_bounded_tree_and_wrong_branch_greedy_parity():
    decoder = inference.SuffixDecoding(max_context=3, max_depth=2, max_nodes=4)
    for trace in ((5, 7, 2, 4), (5, 7, 2, 9), (5, 7, 3, 1)):
        decoder.observe(trace)
    proposals = decoder.propose((5, 7))
    assert any(path[0] == 2 for path in proposals)
    assert all(0 < len(path) <= 2 for path in proposals)
    assert len({path[:i] for path in proposals for i in range(1, len(path) + 1)}) <= 4
    target = {(5, 7): 2, (5, 7, 2): 8, (5, 7, 2, 8): 9}
    result = decoder.decode((5, 7), target.__getitem__, 3)
    assert result.tokens == (2, 8, 9)
    assert 0 < result.accepted_tokens < len(result.tokens)


def test_sparse_repairer_replays_only_drift_from_dense_checkpoint():
    controller = inference.SparseRepairer_Controller(entropy_threshold=0.5, min_interval=2)
    refresh_calls = []
    prefill_cache = {"history": [("prefill", 0)]}

    def prefill(prompt):
        assert prompt == (0,)
        return prefill_cache, torch.eye(4)[1]

    def sparse(token, cache):
        cache["history"].append(("sparse", token))
        probs = torch.full((4,), 0.25) if token % 2 == 0 else torch.eye(4)[(token + 1) % 4]
        return cache, probs

    def refresh(suffix, cache):
        refresh_calls.append((suffix, list(cache["history"])))
        cache["history"].extend(("dense", token) for token in suffix)
        return cache, torch.eye(4)[(suffix[-1] + 1) % 4]

    result = controller.run((0,), prefill, sparse, refresh, 4)
    assert result.tokens == (1, 2, 3, 0)
    assert result.repair_steps == (2, 4)
    assert result.replayed_tokens == 4
    assert refresh_calls == [
        ((1, 2), [("prefill", 0)]),
        ((3, 0), [("prefill", 0), ("dense", 1), ("dense", 2)]),
    ]
    assert result.cache == {"history": [("prefill", 0), *[("dense", t) for t in result.tokens]]}
    assert prefill_cache == {"history": [("prefill", 0)]}


def test_sparse_repairer_snapshots_nonleaf_dataclass_cache():
    @dataclass(frozen=True)
    class Cache:
        kv: torch.Tensor
        shared: torch.Tensor

    kv = torch.ones(2, 3, requires_grad=True) * 2
    orig = Cache(kv, kv)
    controller = inference.SparseRepairer_Controller(entropy_threshold=0.5, min_interval=1)
    result = controller.run((0,), lambda _: (orig, torch.eye(2)[1]), None, None, 0)
    assert result.cache.kv is result.cache.shared
    assert not result.cache.kv.requires_grad
    result.cache.kv.zero_()
    torch.testing.assert_close(kv, torch.full((2, 3), 2.0))


def test_sparse_repairer_commits_eos_to_cache():
    controller = inference.SparseRepairer_Controller(entropy_threshold=0.5, min_interval=1)

    def sparse(token, cache):
        return cache + (token,), torch.eye(3)[2]

    result = controller.run((0,), lambda p: (p, torch.eye(3)[1]), sparse, None, 4, eos_token=2)
    assert result.tokens == (1, 2)
    assert result.cache == (0, 1, 2)
    assert result.repair_steps == ()


def test_twilight_reports_probability_mass_and_recovers_omitted_attention_keys():
    full = torch.tensor([0.5, 0.26, 0.16, 0.08], dtype=torch.float64)
    controller = inference.Twilight_vAttention_AdaptivePrune(top_p=0.7, min_retained_mass=0.7)
    result = controller.prune(full.log(), candidates=(0, 1, 3))
    assert tuple(result.indices) == (0, 1)
    assert result.retained_mass == pytest.approx(0.76)
    assert not result.used_fallback
    deficient = controller.prune(full.log(), candidates=(1, 2, 3))
    assert deficient.used_fallback
    assert deficient.indices.tolist() == [0, 1, 2, 3]
    assert deficient.retained_mass == 1


def test_pencil_discards_scratch_tokens_and_invalidates_from_call_boundary():
    controller = inference.PENCIL_ScratchReduction(90, 91, 92, prompt=(10, 11))
    for token in (90, 20, 21, 91, 30, 31):
        assert controller.step(token) is None
    assert controller.step(92) == 2
    assert tuple(controller.context) == (10, 11, 30, 31)
    assert controller.generated_tokens == 7
    assert controller.erased_tokens == 5
    assert controller.peak_context >= 8


def test_edited_context_cache_requires_explicit_approximation_and_realigns_suffix_keys():
    cache = inference.EditedContextSuffixCache()
    keys = torch.arange(8, dtype=torch.float64).reshape(4, 2)
    values = keys + 100
    cache.insert("doc", (7, 8, 9, 10), keys, values, positions=(10, 11, 12, 13))
    edit = (7, 1, 2, 9, 10)
    positions = (10, 11, 12, 13, 14)
    exact = cache.reuse("doc", edit, positions=positions)
    assert exact.exact
    assert exact.prefix_length == 1
    assert exact.suffix_length == 0
    torch.testing.assert_close(exact.keys, keys[:1])
    unaligned = cache.reuse("doc", edit, positions=positions, allow_approximate=True)
    assert unaligned.exact and unaligned.suffix_length == 0

    def rotate(old_keys, old_positions, new_positions):
        assert old_positions.tolist() == [12, 13]
        assert new_positions.tolist() == [13, 14]
        return old_keys + 50 * (new_positions - old_positions)[:, None]

    reuse = cache.reuse("doc", edit, positions=positions, rotate_keys=rotate, allow_approximate=True)
    assert not reuse.exact
    assert (reuse.prefix_length, reuse.suffix_length) == (1, 2)
    assert (reuse.old_suffix_start, reuse.new_suffix_start) == (2, 3)
    torch.testing.assert_close(reuse.keys, torch.cat((keys[:1], keys[2:] + 50)))
    torch.testing.assert_close(reuse.values, torch.cat((values[:1], values[2:])))
    assert cache.reuse("other", edit, positions=positions).prefix_length == 0


def test_schema_byte_recognizer_forks_and_rejects_invalid_tokens_atomically():
    schema = {
        "type": "object",
        "properties": {"status": {"enum": ["ready", "wait"]}},
        "required": ["status"],
        "additionalProperties": False,
    }
    recognizer = inference.SchemaConstrainedByteRecognizer(schema)
    assert recognizer.feed(b'{"status":"')
    assert not recognizer.accepting
    fork = recognizer.fork()
    assert set(recognizer.allowed_tokens({1: b'ready"}', 2: b'wait"}', 3: b'error"}'})) == {1, 2}
    assert not recognizer.feed(b'error"}')
    assert recognizer.feed(b'ready"}')
    assert recognizer.accepting
    assert not fork.accepting
    assert fork.feed(b'wait"}')
    assert fork.accepting
    assert not recognizer.feed(b"1")


def test_schema_byte_recognizer_rejects_impossible_number_prefixes():
    recognizer = inference.SchemaConstrainedByteRecognizer({"type": "integer", "const": 1})
    assert not recognizer.feed(b"1.1e-")
    assert recognizer.feed(b"10")
    assert recognizer.allowed_tokens({1: b"e+", 2: b"e-02", 3: b"e-0", 4: b".0"}) == (3, 4)
    assert recognizer.feed(b"e-001")
    assert recognizer.accepting

    nested = inference.SchemaConstrainedByteRecognizer({"items": {"enum": [-25, 0.2]}})
    assert nested.feed(b"[")
    assert not nested.feed(b"-2.1")
    assert nested.feed(b"-2.5e+1, 0.02e1]")
    assert nested.accepting

    integer = inference.SchemaConstrainedByteRecognizer({"type": "integer"})
    assert not integer.feed(b"1.2e-")
    assert integer.feed(b"1.2e+1")
    assert integer.accepting

    zero = inference.SchemaConstrainedByteRecognizer({"const": 0})
    assert not zero.feed(b"0e999999999999999999999999")
    assert zero.feed(b"-0.000e-001")
    assert zero.accepting


def test_dflash2_topk_support_and_exact_prefix_allocation():
    backbone_calls = []

    def backbone(block):
        backbone_calls.append(block.tolist())
        return torch.tensor([3.0, 2.0, -1.0]).expand(len(block), 3)

    output = torch.eye(3)
    left = torch.tensor([[0.0], [1.0], [0.0]])
    right = torch.tensor([[0.0, 0.0, 10.0]])
    unrestricted = inference.DSpark_Drafter(backbone, output, left, right)
    restricted = inference.DFlash2_Drafter(backbone, output, left, right, top_k=2)
    drafter_args = dict(anchor=1, mask_token=0, length=1)
    assert unrestricted.propose(**drafter_args).tokens.tolist() == [2]
    block = restricted.propose(**drafter_args)
    assert block.tokens.tolist() == [0]
    assert backbone_calls == [[1], [1, 0]]
    torch.testing.assert_close(
        block.probabilities, torch.tensor([[3.0, 2.0, -torch.inf]], dtype=torch.float64).softmax(-1)
    )

    p = torch.tensor([[0.6, 0.4, 0.0], [0.0, 0.25, 0.75]])
    q = torch.tensor([[0.5, 0.3, 0.2], [0.25, 0.75, 0.0]])
    torch.testing.assert_close(restricted.confidence(q, p), torch.tensor([0.8, 0.25], dtype=torch.float64))

    confidences = ((0.18, 0.98, 0.96), (0.49, 0.47, 0.02), (0.58, 0.43))
    n_requests = len(confidences)
    for rate in (lambda size: 10 / size**0.35, lambda size: 4 if size in (3, 7) else 3):

        def throughput(allocation, _rate=rate):
            expected = n_requests + sum(
                math.prod(row[:step]) for row, length in zip(confidences, allocation) for step in range(1, length + 1)
            )
            return expected * _rate(n_requests + sum(allocation))

        maximum = max(map(throughput, itertools.product(*(range(len(row) + 1) for row in confidences))))
        actual = restricted.allocate_prefixes(confidences, rate)
        assert throughput(actual) == pytest.approx(maximum)


def test_dflash2_verifier_matches_exact_stochastic_target_distribution(monkeypatch):
    q = torch.tensor([[0.5, 0.25, 0.25, 0.0]], dtype=torch.float64)
    p = torch.tensor([[0.25, 0.125, 0.375, 0.25], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    actual = defaultdict(Fraction)

    # One midpoint per constant-outcome interval integrates the uniform draw exactly.
    branches = (
        (0, 0.25, 0.2, Fraction(1, 4)),
        (0, 0.75, 0.2, Fraction(1, 12)),
        (0, 0.75, 0.8, Fraction(1, 6)),
        (1, 0.25, 0.2, Fraction(1, 8)),
        (1, 0.75, 0.2, Fraction(1, 24)),
        (1, 0.75, 0.8, Fraction(1, 12)),
        (2, 0.75, 0.2, Fraction(1, 4)),
    )
    for proposed, uniform, categorical, mass in branches:

        def rand(*shape, dtype=None, device=None, generator=None, _uniform=uniform):
            assert shape in ((), ((),))
            return torch.tensor(_uniform, dtype=dtype, device=device)

        def multinomial(probs, num_samples, generator=None, _categorical=categorical):
            assert num_samples == 1
            return (probs.cumsum(0) > _categorical).nonzero()[0]

        monkeypatch.setattr(torch, "rand", rand)
        monkeypatch.setattr(torch, "multinomial", multinomial)
        draft = inference.DraftBlock(torch.tensor([proposed]), q)
        result = inference.DFlash2_Drafter.verify(draft, p, stochastic=True)
        emitted = tuple(result["tokens"].tolist())
        assert len(emitted) == 1 + result["accepted_prefix_length"]
        if len(emitted) == 2:
            assert emitted[1] == 1
        actual[emitted[0]] += mass

    assert actual == {0: Fraction(1, 4), 1: Fraction(1, 8), 2: Fraction(3, 8), 3: Fraction(1, 4)}


def test_dspine_uses_only_adjacent_previous_layer_features():
    x = torch.tensor([[1.0, -1.0], [0.0, 2.0], [-1.0, 3.0]], requires_grad=True)
    projection = torch.tensor([[1.0, 2.0], [-1.0, 0.0]])
    weight = torch.tensor([0.5, -0.5, 0.0, 1.0])
    layers = ((projection, weight), (projection.T, -weight))
    expected = x
    for matrix, gate in layers:
        rows = [expected[0]]
        for previous, current in zip(expected[:-1], expected[1:]):
            scale = torch.sigmoid(torch.dot(torch.cat((previous, current)), gate))
            rows.append(current + scale * torch.mv(matrix, previous))
        expected = torch.stack(rows)

    output = inference.DSpine_Gate()(x, layers)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(output[0], x[0])
    observed_grad = torch.autograd.grad(output[-1].square().sum(), x)[0]
    expected_grad = torch.autograd.grad(expected[-1].square().sum(), x)[0]
    torch.testing.assert_close(observed_grad, expected_grad)
    assert torch.count_nonzero(observed_grad[0]) > 0


def test_jetspec_verification_matches_greedy_and_emits_bonus():
    draft_rows = {(): [2.0, 5.0, 0.0], (1,): [6.0, 4.0, 0.0], (0,): [0.0, 1.0, 6.0]}
    target_rows = {(): [2.0, 5.0, 0.0], (1,): [0.0, 6.0, 2.0], (1, 1): [4.0, 0.0, 2.0]}
    tree = inference.JetSpec_Tree.build(lambda prefix: torch.tensor(draft_rows[prefix]), max_depth=2, width=2, budget=6)
    assert (1, 1) in tree.paths
    assert all(len(path) <= 2 for path in tree.paths)
    reference = ()
    for _ in range(3):
        reference += (int(torch.tensor(target_rows[reference]).argmax()),)
    assert tree.verify(lambda prefix: torch.tensor(target_rows[prefix])) == reference


def test_triforce_greedy_rechecks_retrieved_prefix_and_emits_full_target_token():
    proposal = inference.DraftBlock(torch.tensor([0, 1]), torch.eye(3)[:2])
    retrieval_rows = {(7,): 0, (7, 0): 2, (7, 0, 1): 1}
    full_rows = {(7,): 0, (7, 0): 1, (7, 0, 2): 0}
    result = inference.TriForce_Hierarchy.verify(
        proposal,
        lambda prefix: torch.eye(3)[retrieval_rows[prefix]],
        lambda prefix: torch.eye(3)[full_rows[prefix]],
        prefix=(7,),
    )
    assert result["retrieval_accepted_prefix_length"] == 1
    assert result["accepted_prefix_length"] == 1
    assert result["tokens"].tolist() == [0, 1]


def test_speculative_speculative_decoding_reuses_only_matching_outcome():
    proposal = inference.DraftBlock(torch.tensor([0, 1]), torch.eye(3)[:2])
    target_rows = {(7,): 0, (7, 0): 2, (7, 0, 1): 1}
    draft_calls = []

    def draft(prefix):
        draft_calls.append(prefix)
        return inference.DraftBlock(torch.tensor([prefix[-1]]), torch.eye(3)[[prefix[-1]]])

    decoder = inference.SpeculativeSpeculativeDecoding()

    def target(prefix):
        return torch.eye(3)[target_rows[prefix]]

    result, following = decoder.step((7,), proposal, [(2, 1), (1, 2)], draft, target)
    assert result["tokens"].tolist() == [0, 2]
    assert following.tokens.tolist() == [2]
    assert draft_calls == [(7, 0, 1, 1), (7, 0, 2)]
    assert (decoder.hits, decoder.misses) == (1, 0)

    draft_calls.clear()
    result, following = decoder.step((7,), proposal, [(0, 0)], draft, target)
    assert result["tokens"].tolist() == [0, 2]
    assert following.tokens.tolist() == [2]
    assert draft_calls == [(7, 0), (7, 0, 2)]
    assert (decoder.hits, decoder.misses) == (1, 1)


def test_speculative_speculative_decoding_overlaps_draft_with_target_call():
    proposal = inference.DraftBlock(torch.tensor([0]), torch.eye(2)[:1])
    draft_started, target_started = Event(), Event()

    def draft(prefix):
        assert prefix == (7, 0, 1)
        draft_started.set()
        assert target_started.wait(5)
        return proposal

    def target(prefix):
        target_started.set()
        assert draft_started.wait(5)
        return torch.eye(2)[len(prefix) - 1]

    decoder = inference.SpeculativeSpeculativeDecoding()
    with ThreadPoolExecutor(max_workers=1) as executor:
        verified, next_proposal = decoder.step((7,), proposal, ((1, 1),), draft, target, executor=executor)
    assert verified["tokens"].tolist() == [0, 1]
    assert next_proposal is proposal
    assert (decoder.hits, decoder.misses) == (1, 0)


@pytest.mark.parametrize("beam_width", (0, 1, 4))
def test_specpilot_commits_exact_state_and_isolates_discarded_branches(beam_width):
    initial = inference.HybridState([0], torch.tensor([2]), torch.tensor([3, 4]))
    draft = inference.JetSpec_Tree([(0, 2), (1, 0), (1, 2)])

    def exact_step(state):
        prefix = tuple(state.kv)
        token = {(0,): 1, (0, 1): 0, (0, 1, 0): 2}.get(prefix, 0)
        logits = torch.eye(3)[token]

        def advance(emitted):
            state.kv.append(emitted)
            state.recurrent.mul_(3).add_(emitted)
            state.shortconv.copy_(torch.tensor([state.shortconv[-1], emitted]))
            return state

        return logits, advance

    def approximate_step(state):
        def advance(emitted):
            state.kv.append(emitted)
            state.recurrent.fill_(-99)
            state.shortconv.fill_(-99)
            return state

        return torch.tensor([0.0, 4.0, -1.0]), advance

    controller = inference.SpecPilot_HybridVerify(initial, exact_step, approximate_step)
    result = controller.verify(draft, beam_width=beam_width)
    assert result["tokens"] == (1, 0, 2)[: len(result["tokens"])]
    assert len(result["verified_paths"]) <= beam_width
    assert len(result["tokens"]) == result["accepted_prefix_length"] + 1
    tokens = result["tokens"]
    recurrent = 2
    for token in tokens:
        recurrent = 3 * recurrent + token
    committed = controller.state
    assert committed.kv == [0, *tokens]
    assert committed.recurrent.tolist() == [recurrent]
    assert committed.shortconv.tolist() == [4, *tokens][-2:]
    assert initial.kv == [0]
    assert initial.recurrent.tolist() == [2]
    assert initial.shortconv.tolist() == [3, 4]

    def raising_step(state):
        logits, advance = exact_step(state)

        def fail_after_mutation(token):
            advance(token)
            raise RuntimeError("synthetic target failure")

        return logits, fail_after_mutation

    controller.exact_step = raising_step
    with pytest.raises(RuntimeError, match="synthetic target failure"):
        controller.verify(draft, beam_width=beam_width)
    assert controller.state.kv == committed.kv
    torch.testing.assert_close(controller.state.recurrent, committed.recurrent)
    torch.testing.assert_close(controller.state.shortconv, committed.shortconv)


def test_marconi_radix_retention_matches_enumeration_and_beats_greedy():
    cache = systems.Marconi_PrefixCache(kv_bytes_per_token=2, ssm_bytes=3, flop_per_token=2, attention_flops=1)
    traces = ((1, 2, 4), (1, 2, 5), (1, 3, 6), (7, 8))
    for trace in traces:
        cache.admit(trace)
    assert cache.lookup((1, 3, 9)) == {"checkpoint_tokens": 1, "kv_tokens": 2, "saved_flops": 3}
    demand = {(1, 2, 4, 9): 3, (1, 2, 5): 2, (1, 2, 9): 7, (1, 3, 6): 6, (7, 8, 9): 4}
    checkpoints = ((1,), (1, 2), *traces)

    def retention(selected):
        edges = {path[:i] for path in selected for i in range(1, len(path) + 1)}
        # Branching checkpoints cannot be evicted as long as both children survive.
        for split in ((1,), (1, 2)):
            children = {edge for edge in edges if edge[:-1] == split}
            if len(children) > 1 and split not in selected:
                return None
        bytes_used = 2 * len(edges) + 3 * len(selected)
        saved_flops = 0
        for path, weight in demand.items():
            length = max((len(prefix) for prefix in selected if path[: len(prefix)] == prefix), default=0)
            saved_flops += weight * (2 * length + length * (length + 1) // 2)
        return saved_flops, bytes_used

    exhaustive = []
    for count in range(len(checkpoints) + 1):
        for selected in itertools.combinations(checkpoints, count):
            score = retention(selected)
            if score is not None:
                exhaustive.append(score)

    for budget in range(cache.bytes + 1):
        expected = max(
            (score for score in exhaustive if score[1] <= budget),
            key=lambda score: (score[0], -score[1]),
        )
        actual = cache.optimal_retention(budget, demand)
        assert (actual["retained_flops"], actual["bytes"]) == expected
        assert retention(actual["checkpoints"]) == expected

    gap = systems.Marconi_PrefixCache.greedy_counterexample()
    assert gap["optimal_bytes"] <= gap["budget_bytes"]
    assert gap["greedy_flops"] == 20
    assert gap["optimal_flops"] == 21


def test_marconi_partial_edge_lookup_refreshes_lru():
    cache = systems.Marconi_PrefixCache(recency_weight=1)
    cache.admit((1, 2, 3))
    cache.admit((4, 5, 6))
    assert cache.lookup((1, 2, 7))["kv_tokens"] == 2
    assert cache.evict()["prefix"] == (4, 5, 6)


def test_marconi_retention_handles_deep_radix_paths():
    cache = systems.Marconi_PrefixCache(ssm_bytes=0)
    path = tuple(range(550))
    for length in range(1, len(path) + 1):
        cache.admit(path[:length])
    result = cache.optimal_retention(549, [path])
    assert result == {"retained_flops": 549, "bytes": 549, "checkpoints": ()}


def test_mflashkv_queue_roofline_and_lookahead_overlap():
    args = dict(ssd_gb_s=1.0, iops=100_000, queue_depth=1, read_latency_us=100)
    serial = systems.MFlashKV_OffloadSim(**args, lookahead_layers=0)
    prefetch = systems.MFlashKV_OffloadSim(**args, lookahead_layers=1)
    trace = (("a", "b", "h", "b"), ("b", "c"), ("d", "h"))
    compute = (0.3, 0.2, 0.1)
    serial_result = serial.simulate(trace, compute, hot_pages=("h",))
    overlapped = prefetch.simulate(trace, compute, hot_pages=("h",))
    roofline = serial.roofline(2)
    assert roofline["bandwidth_ms"] == pytest.approx(2 * 4096 / 1e6)
    assert roofline["iops_ms"] == pytest.approx(0.02)
    assert roofline["service_ms"] == pytest.approx(0.2)
    assert serial_result["stall_ms"] == pytest.approx(0.4)
    assert overlapped["stall_ms"] == pytest.approx(0.2)
    assert overlapped["ssd_read_pages"] == serial_result["ssd_read_pages"] == 4
    assert overlapped["ssd_read_bytes"] == 4 * 4096
    assert overlapped["total_ms"] == pytest.approx(0.8)
    assert overlapped["hbm_index_bytes"] == 5 * 64
    assert overlapped["peak_hbm_bytes"] == 4 * 4096 + 5 * 64


def test_jenga_retypes_only_empty_pages_and_rejects_stale_handles():
    allocator = systems.Jenga_HeteroAllocator({"kv": 4, "state": 6}, num_pages=1)
    assert allocator.page_bytes == 12
    first, second = allocator.allocate("kv", 2)
    assert allocator.allocated_bytes == 8
    assert allocator.release([first]) == 4
    with pytest.raises(MemoryError):
        allocator.allocate("state")
    assert allocator.page_types == ("kv",)
    assert allocator.allocated_bytes == 4
    assert allocator.release([second]) == 4
    (state,) = allocator.allocate("state")
    with pytest.raises(ValueError):
        allocator.release([first])
    assert allocator.page_types == ("state",)
    assert allocator.allocated_bytes == 6
    assert allocator.release([state]) == 6
    assert allocator.page_types == (None,)


def test_flashstates_parent_eviction_preserves_slots_retained_by_child():
    allocator = systems.FlashStates_Allocator({"kv": 4, "state": 6}, num_pages=2)
    shared, parent_only = allocator.allocate("kv", 2)
    (child_state,) = allocator.allocate("state")
    allocator.snapshot("root", [shared, parent_only])
    dependencies = allocator.fork("root", "child", [child_state], inherit=[shared])
    assert dependencies == {shared, child_state}
    assert allocator.allocated_bytes == 14
    assert allocator.releasable_bytes("root") == 4
    assert allocator.evict("root") == 4
    assert allocator.allocated_bytes == 10
    assert allocator.releasable_bytes("child") == 10
    assert allocator.evict("child") == 10
    assert allocator.page_types == (None, None)


def test_turboquant_payload_has_exact_physical_size_and_scores_decoded_vectors():
    rng = torch.Generator().manual_seed(22)
    codec = systems.TurboQuantPhysicalKV(dim=13, bits=4, seed=39)
    keys = torch.randn((2, 3, 13), generator=rng, dtype=torch.float64)
    keys[0, 0].zero_()
    queries = torch.randn((4, 13), generator=rng, dtype=torch.float64)
    packet = codec.pack(keys)
    assert isinstance(packet.base, bytes) and len(packet.base) == 6 * 5
    assert isinstance(packet.signs, bytes) and len(packet.signs) == 6 * 2
    assert isinstance(packet.scales, bytes) and len(packet.scales) == 6 * 8
    assert packet.nbytes == 6 * codec.bytes_per_vector == 90
    assert codec.pack(keys) == packet
    decoded = codec.unpack(packet)
    assert decoded.shape == keys.shape
    assert not decoded[0, 0].any()
    torch.testing.assert_close(codec.inner_product(queries, packet), torch.einsum("qd,btd->qbt", queries, decoded))
    assert (codec.unpack(packet, qjl=False) - keys).square().sum() < 0.2 * keys.square().sum()


def test_cross_model_kv_transfer_undoes_and_reapplies_distinct_ropes():
    rng = torch.Generator().manual_seed(37)
    matrix_k = torch.randn((4, 6), generator=rng, dtype=torch.float64)
    matrix_v = torch.randn((3, 2), generator=rng, dtype=torch.float64)
    source_base, target_base = 100, 10_000

    def rotate(keys, positions, base):
        angles = torch.stack(
            [positions.double() / base ** (2 * i / keys.shape[-1]) for i in range(keys.shape[-1] // 2)], dim=1
        )
        pairs = torch.view_as_complex(keys.reshape(keys.shape[0], -1, 2))
        return torch.view_as_real(pairs * torch.exp(1j * angles)).flatten(1)

    def sample(count):
        k = torch.randn((count, 4), generator=rng, dtype=torch.float64)
        v = torch.randn((count, 3), generator=rng, dtype=torch.float64)
        source_positions = torch.arange(count) * 17
        target_positions = source_positions + 9
        return (
            rotate(k, source_positions, source_base),
            v,
            rotate(k @ matrix_k, target_positions, target_base),
            v @ matrix_v,
            source_positions,
            target_positions,
        )

    transfer = systems.CrossModelKVTransfer(ridge=0)
    calibration_k, calibration_v, target_k, target_v, source_pos, target_pos = sample(12)
    transfer.fit(
        calibration_k,
        calibration_v,
        target_k,
        target_v,
        source_pos,
        target_positions=target_pos,
        source_base=source_base,
        target_base=target_base,
    )
    k, v, expected_k, expected_v, source_pos, target_pos = sample(5)
    actual_k, actual_v = transfer.transfer(k, v, source_pos, target_positions=target_pos)
    torch.testing.assert_close(actual_k, expected_k, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual_v, expected_v, atol=1e-12, rtol=1e-12)


def test_cross_model_kv_transfer_ridge_scales_to_duplicate_large_columns():
    source = torch.tensor([[1e8, 1e8], [2e8, 2e8], [3e8, 3e8]], dtype=torch.float64)
    positions = torch.zeros(3, dtype=torch.long)
    ridge = 1e-6
    transfer = systems.CrossModelKVTransfer(ridge=ridge)
    transfer.fit(source, source, 3 * source, 2 * source, positions)
    keys, values = transfer.transfer(source, source, positions)
    shrinkage = 2 / (2 + ridge)
    torch.testing.assert_close(keys, 3 * source * shrinkage, atol=0, rtol=1e-12)
    torch.testing.assert_close(values, 2 * source * shrinkage, atol=0, rtol=1e-12)


def test_agent_elastic_pd_models_tool_waits_and_profitable_migrations():
    simulator = systems.AgentElasticPD_Simulator(
        workers=4,
        prefill_workers=2,
        prefill_tokens_s=1_000,
        decode_tokens_s=1_000,
        migration_ms=5,
        horizon_ms=1_000,
    )
    single = simulator.simulate((((2, 3, 20, 30), (5, 7, 0)),), elastic=False)
    assert single["latency_ms"] == (67,)
    sessions = (((1, 100, 0),),) * 4
    fixed = simulator.simulate(sessions, elastic=False)
    elastic = simulator.simulate(sessions)
    assert fixed["latency_ms"] == (101, 101, 201, 201)
    assert elastic["makespan_ms"] <= fixed["makespan_ms"]
    assert [(item["from"], item["to"]) for item in elastic["migrations"]] == [("P", "D")]
    assert elastic["migration_ms"] == 5


def test_forge_scheduler_drops_stale_rollouts_and_accounts_checkpoint_deltas():
    scheduler = systems.ForgeV2_Scheduler(
        max_policy_lag=1,
        checkpoint_bytes=1_000_000,
        checkpoint_gb_s=1,
        delta_fraction=0.2,
        score_ms=2,
        decompression_ms=0.5,
    )
    result = scheduler.simulate(((0, "a", 0), (0, "a", 0), (0, "b", 0), (2, "b", 8), (1, "c", 9)))
    assert result["scored"] == result["policy_version"] == 3
    assert result["stale_indices"] == (2, 4)
    assert result["policy_lags"] == (0, 1, 0)
    assert result["checkpoint_bytes"] == 1_200_000
    assert result["total_ms"] == pytest.approx(10.7)
    assert [switch["teacher"] for switch in result["teacher_switches"]] == ["a", "b"]
    with pytest.raises(ValueError, match="unpublished"):
        scheduler.simulate(((1, "a", 0),))


def test_forge_switch_amortizes_only_over_rollouts_that_will_be_scored():
    scheduler = systems.ForgeV2_Scheduler(max_policy_lag=0, checkpoint_bytes=2_000_000)
    result = scheduler.simulate(((1, "a", 0), (0, "a", 0), (1, "a", 0)), initial_policy=1)
    assert result["stale_indices"] == (1, 2)
    (switch,) = result["teacher_switches"]
    assert switch["mode"] == "blocking"
    assert switch["ready_run_score_ms"] == 1


def test_varlen_moe_schedule_matches_exhaustive_oracle_and_preserves_token_weights():
    lengths = (5, 1, 3, 4, 2)
    expert_costs = (9, 20, 12, 5, 9)
    costs = tuple(length * (length + 1) // 2 + expert for length, expert in zip(lengths, expert_costs))
    balancer = systems.VarlenMoE_LoadBalancer(world_size=2, window_size=3)

    def loads(assignments):
        return tuple(sum(cost for cost, rank in zip(costs, assignments) if rank == i) for i in range(2))

    exhaustive = min(max(loads(ranks)) for ranks in itertools.product(range(2), repeat=len(costs)))
    oracle = balancer.oracle(lengths, expert_costs)
    heuristic = balancer.assign(lengths, expert_costs)
    assert oracle["makespan"] == exhaustive == 45
    assert heuristic["makespan"] == 51
    assert heuristic["assignments"] == (0, 1, 1, 0, 0)
    for result in (oracle, heuristic):
        assert result["rank_costs"] == loads(result["assignments"])
        assert result["makespan"] == max(result["rank_costs"]) >= exhaustive
        assert sorted(itertools.chain.from_iterable(result["ranks"])) == list(range(len(lengths)))

    weights = tuple(tuple(100 * j + i + 1 for i in range(length)) for j, length in enumerate(lengths))
    packed = balancer.pack(lengths, loss_weights=weights)
    expected_doc = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    expected_pos = torch.cat([torch.arange(length) for length in lengths])
    expected_weight = torch.tensor([item for row in weights for item in (*row[:-1], 0)])
    expected_mask = (expected_doc[:, None] == expected_doc) & (expected_pos[:, None] >= expected_pos)
    assert torch.equal(packed["document_ids"], expected_doc)
    assert torch.equal(packed["position_ids"], expected_pos)
    assert torch.equal(packed["causal_mask"], expected_mask)
    assert torch.equal(packed["loss_weights"], expected_weight)
    assert torch.equal(packed["token_weights"], torch.tensor(list(itertools.chain.from_iterable(weights))))


def test_pd_mux_and_shift_account_backlog_and_charge_one_transition_per_boundary():
    result = systems.PDMux_And_ShiftParallelism.simulate(
        (9, 0, 3),
        (8, 6, 0),
        prefill_quantum_ms=4,
        decode_shards=2,
        context_fraction=0.5,
        shift_ms=2,
        collective_ms=1,
    )
    assert result["separated_ms"] == 14
    assert result["pdmux_ms"] == 18
    assert result["shift_ms"] == pytest.approx(20.5)
    assert [row["prefill_backlog_ms"] for row in result["steps"]] == [5, 1, 0]
    assert [row["transition_ms"] for row in result["steps"]] == [2, 0, 2]
    assert [row["shifted_decode_ms"] for row in result["steps"]] == [7, 5.5, 0]


def test_ep_fsdp_contention_respects_shared_link_and_exposed_overlap():
    contended = systems.EP_FSDP_ContentionModel.simulate(10_000_000, 30_000_000, 10, fsdp_overlap_ms=0.75)
    assert contended["overlap_ms"] == contended["ep_ms"] == 2
    assert contended["concurrent_ms"] == contended["fsdp_ms"] == contended["serialized_ms"] == 4
    assert contended["uncontended_ms"] == 3
    assert contended["exposed_ms"] == 3.25
    independent = systems.EP_FSDP_ContentionModel.simulate(6_000_000, 12_000_000, 10, ep_gb_s=2, fsdp_gb_s=4)
    assert independent["concurrent_ms"] == independent["uncontended_ms"] == 3


def test_minicpm5_prefetch_distinguishes_overlapped_hits_from_wasted_reads():
    routes = ((0,), (1,), (1,))
    durations = (3, 3, 0)
    cache = systems.MiniCPM5_ExpertPrefetchCache(capacity=2, load_ms=2, lookahead=1)
    exact = cache.simulate(routes, durations)
    wrong = cache.simulate(routes, durations, predicted=((0,), (2,), (2,)))
    baseline = systems.MiniCPM5_ExpertPrefetchCache(capacity=2, load_ms=2, lookahead=0).simulate(routes, durations)
    assert exact["prefetch_reads"] == exact["useful_prefetch_reads"] == 1
    assert exact["reads"] == baseline["reads"] == 2
    assert exact["stall_ms"] == 2 and baseline["stall_ms"] == 4
    assert wrong["prefetch_reads"] == 1 and wrong["useful_prefetch_reads"] == 0
    assert wrong["reads"] == 3 and wrong["stall_ms"] == baseline["stall_ms"]


@pytest.mark.parametrize("mode", ("linear", "gdn"))
@pytest.mark.parametrize("chunk_size", (1, 2, 4, 8))
def test_lasp2_chunk_composition_matches_serial_affine_values_and_gradients(mode, chunk_size):
    rng = torch.Generator().manual_seed(61)
    keys = (0.3 * torch.randn((5, 3), dtype=torch.float64, generator=rng)).requires_grad_()
    values = torch.randn((5, 2), dtype=torch.float64, generator=rng).requires_grad_()
    queries = torch.randn((5, 3), dtype=torch.float64, generator=rng).requires_grad_()
    initial = torch.randn((3, 2), dtype=torch.float64, generator=rng).requires_grad_()
    decay = torch.tensor([0.93, 0.7, 0.97, 0.9, 0.3], dtype=torch.float64, requires_grad=True)
    beta = torch.tensor([0.1, 0.6, 0.3, 0.2, 0.4], dtype=torch.float64, requires_grad=True)
    inputs = (keys, values, queries, initial, decay) + ((beta,) if mode == "gdn" else ())
    state = initial
    expected_rows = []
    for i in range(5):
        state = decay[i] * state
        update = values[i] - keys[i] @ state if mode == "gdn" else values[i]
        scaled_key = beta[i] * keys[i] if mode == "gdn" else keys[i]
        state = state + scaled_key[:, None] * update[None, :]
        expected_rows.append(queries[i] @ state)
    expected = torch.stack(expected_rows)

    actual, final = systems.LASP2_HybridCP_Compose.run(
        keys,
        values,
        mode=mode,
        chunk_size=chunk_size,
        decay=decay,
        beta=beta if mode == "gdn" else None,
        queries=queries,
        initial_state=initial,
    )
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(final, state, atol=1e-12, rtol=1e-12)
    expected_grad = torch.autograd.grad(expected.square().sum() + state.sin().sum(), inputs)
    actual_grad = torch.autograd.grad(actual.square().sum() + final.sin().sum(), inputs)
    for actual_tensor, expected_tensor in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual_tensor, expected_tensor, atol=1e-12, rtol=1e-12)
        assert torch.count_nonzero(actual_tensor) == actual_tensor.numel()


def test_differential_kernel_oracle_distinguishes_forward_and_gradient_mutants():
    oracle = systems.DifferentialKernelOracle()
    x = torch.tensor([[-2.0, 1.5, 0.7], [2.0, -1.0, 3.0]], dtype=torch.float64)
    y = torch.tensor([0.5, 1.0, -0.8], dtype=torch.float64)

    def reference(a, b):
        return a.square() * b + a

    def wrong_gradient(a, b):
        return a.detach().square() * b + a

    def disconnected(a, b):
        return (a.square() * b + a).detach()

    good = oracle.compare(reference, lambda a, b: a * (a * b + 1), (x, y))
    assert good["passed"]
    assert good["output_max_abs_diff"] < 1e-12
    assert good["gradient_max_abs_diff"] < 1e-12

    gradient = oracle.compare(reference, wrong_gradient, (x, y))
    assert not gradient["passed"]
    assert gradient["output_max_abs_diff"] == 0
    assert gradient["gradient_max_abs_diff"] > 0
    detached = oracle.compare(reference, disconnected, (x, y))
    assert not detached["passed"]
    assert detached["output_max_abs_diff"] == 0
    assert detached["detached_gradient"]


def test_differential_kernel_oracle_detects_canceling_output_jacobians():
    x = torch.arange(6, dtype=torch.float64).reshape(2, 3)

    def reference(a):
        return a.clone(), a.clone()

    def candidate(a):
        return 2 * a - a.detach(), a.detach() + 0 * a

    report = systems.DifferentialKernelOracle.compare(reference, candidate, (x,))
    assert report["output_max_abs_diff"] == 0
    assert report["gradient_max_abs_diff"] > 0
    assert not report["detached_gradient"]
    assert not report["passed"]


def test_differential_kernel_detects_state_mutation_and_one_token_drift():
    x = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    state = torch.tensor([1, 3, -7], dtype=torch.float64)

    def reference(a, previous):
        return a + previous

    def mutation(a, previous):
        result = a + previous
        previous.add_(1)
        return result

    mutated = systems.DifferentialKernelOracle.compare(reference, mutation, (x,), state)
    assert not mutated["passed"]
    assert mutated["output_max_abs_diff"] == mutated["gradient_max_abs_diff"] == 0
    assert mutated["mutated_state"]
    assert torch.equal(state, torch.tensor([1, 3, -7], dtype=torch.float64))

    def drift(a, previous):
        return (a + previous).roll(1, dims=0)

    shifted = systems.DifferentialKernelOracle.compare(reference, drift, (x,), state)
    assert not shifted["passed"]
    assert shifted["one_token_drift"]
    assert shifted["output_max_abs_diff"] == 9
    assert not shifted["mutated_state"]


def test_bf16_codec_roundtrips_raw_payloads_including_signed_zero_and_nan():
    bit_patterns = torch.tensor(
        [[0, -32768, 1, -32767, 32640, -128], [32704, -64, 32767, -1, 16256, -16512]],
        dtype=torch.int16,
    ).T
    every_pattern = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    for bits in (bit_patterns, every_pattern):
        restored = systems.DifferentialKernelOracle.bf16_roundtrip(bits.view(torch.bfloat16))
        assert restored.dtype == torch.bfloat16
        assert restored.shape == bits.shape
        assert torch.equal(restored.view(torch.int16), bits)
