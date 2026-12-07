"""Deterministic reference audits for user-supplied micro-scale data.

The BytePiece audit starts with an already pruned vocabulary. The curation
cascade replays injected extractors and classifiers. Dedup uses exact pairwise
surface comparisons and can consume externally supplied semantic families.
ConvexTok certifies only its finite candidate pool, and FastMix differentiates
one SGD update. None of these entry points loads a model or a corpus.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping
from hashlib import sha256
from html.parser import HTMLParser
from inspect import signature
from itertools import combinations
from numbers import Integral
from statistics import NormalDist
from typing import Any

from .tokenizer import _decode_clean, _encode_no_special


def _bytes(value):
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, bytes):
        return value
    raise TypeError("Expected text or bytes")


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


class BytePiece090_BoundaryCalibrator:
    """BNLM boundary reference for BytePiece 0.9.0 (kexue.fm/archives/12036).

    `fit` estimates byte emissions from raw text and BOW/EOW from the frequency
    weights of a supplied initial vocabulary. EOW smooths toward shorter
    suffixes and replaces the uniform legacy cut/continue probabilities.
    """

    def __init__(self, vocabulary, *, order=3, prior=1.0):
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            raise ValueError("order must be a positive integer")
        if not math.isfinite(prior) or prior <= 0:
            raise ValueError("prior must be finite and positive")
        self.order = order
        self.prior = prior
        self.vocabulary: dict[bytes, float] = {}
        for key, count in vocabulary.items():
            piece = _bytes(key)
            if not piece or piece in self.vocabulary or not math.isfinite(count) or count <= 0:
                raise ValueError("Vocabulary needs unique nonempty byte pieces and positive counts")
            self.vocabulary[piece] = float(count)
        if not self.vocabulary:
            raise ValueError("Initial vocabulary is empty")
        self.bow = None
        self.eow = {}
        self._emissions = {}

    def fit(self, corpus):
        """Fit byte-conditional counts and analytic boundary posteriors."""
        if isinstance(corpus, (str, bytes)):
            corpus = (corpus,)
        counts: dict[bytes, Counter[int]] = {}
        for text in corpus:
            raw = _bytes(text)
            for i, byte in enumerate(raw):
                for width in range(min(self.order - 1, i) + 1):
                    counts.setdefault(raw[i - width : i], Counter())[byte] += 1
        if not counts:
            raise ValueError("BNLM requires at least one training byte")
        start_counts: defaultdict[int, float] = defaultdict(float)
        end_counts: defaultdict[bytes, float] = defaultdict(float)
        exposure: defaultdict[bytes, float] = defaultdict(float)
        for piece, weight in self.vocabulary.items():
            start_counts[piece[0]] += weight
            for end in range(1, len(piece) + 1):
                for width in range(1, min(self.order, end) + 1):
                    context = piece[end - width : end]
                    exposure[context] += weight
                    if end == len(piece):
                        end_counts[context] += weight
        total_starts = sum(start_counts.values())
        total_exposure = sum(len(piece) * weight for piece, weight in self.vocabulary.items())
        if not math.isfinite(total_exposure + self.prior):
            raise ValueError("Vocabulary exposure exceeds finite precision")
        total_bytes = sum(counts[b""].values())
        base = [(counts[b""][byte] + 1) / (total_bytes + 256) for byte in range(256)]
        bow = tuple((start_counts[byte] + self.prior * base[byte]) / (total_starts + self.prior) for byte in range(256))
        eow = {b"": (total_starts + self.prior * 0.5) / (total_exposure + self.prior)}
        for context in sorted(exposure, key=lambda context: (len(context), context)):
            end_prior = eow[context[1:]]
            eow[context] = (end_counts[context] + self.prior * end_prior) / (exposure[context] + self.prior)
        self.bow = bow
        self.eow = eow
        self._base_emission = base
        self._emissions = {context: (row, sum(row.values())) for context, row in counts.items()}
        return self

    def _end_probability(self, history):
        while history not in self.eow:
            history = history[1:]
        return min(self.eow[history], 1.0 - 1e-12)

    def _byte_probability(self, history, byte):
        probability = self._base_emission[byte]
        history = history[-(self.order - 1) :] if self.order > 1 else b""
        for width in range(1, len(history) + 1):
            row = self._emissions.get(history[-width:])
            if row is not None:
                counts, total = row
                probability = (counts[byte] + self.prior * probability) / (total + self.prior)
        return probability

    def transition_matrix(self, history, *, calibrated=True):
        """Return probabilities for cut to length 1 or continue to capped length.

        Rows and columns index run lengths 1..order. At order 1 the two events
        share the same state, so their probabilities are added in that cell.
        """
        if self.bow is None:
            raise ValueError("fit the calibrator before computing transitions")
        history = _bytes(history)
        if len(history) < self.order:
            raise ValueError("history must contain at least order bytes")
        matrix = []
        for width in range(1, self.order + 1):
            end = self._end_probability(history[-width:]) if calibrated else 0.5
            row = [0.0] * self.order
            row[0] = end
            row[min(width, self.order - 1)] += 1 - end
            matrix.append(tuple(row))
        return tuple(matrix)

    def viterbi(self, text, *, calibrated=True):
        """Return byte pieces and max joint log score with at most order states."""
        if self.bow is None:
            raise ValueError("fit the calibrator before segmenting")
        raw = _bytes(text)
        if not raw:
            return (), 0.0
        first = self.bow if calibrated else self._base_emission
        states: dict[int, tuple[float, Any]] = {1: (math.log(first[raw[0]]), None)}
        for i, byte in enumerate(raw[1:], 1):
            next_states: dict[int, tuple[float, Any]] = {}
            for width, (score, trace) in states.items():
                history = raw[i - width : i]
                end = self._end_probability(history) if calibrated else 0.5
                for new_width, candidate in (
                    (1, (score + math.log(end) + math.log(first[byte]), (i, trace))),
                    (
                        min(self.order, width + 1),
                        (score + math.log1p(-end) + math.log(self._byte_probability(history, byte)), trace),
                    ),
                ):
                    if new_width not in next_states or candidate[0] > next_states[new_width][0]:
                        next_states[new_width] = candidate
            states = next_states
        score, trace = max(
            (
                (score + math.log(self._end_probability(raw[-width:]) if calibrated else 0.5), trace)
                for width, (score, trace) in states.items()
            ),
            key=lambda candidate: candidate[0],
        )
        cuts: list[int] = []
        while trace is not None:
            cut, trace = trace
            cuts.append(cut)
        cuts.reverse()
        return tuple(raw[a:b] for a, b in zip((0, *cuts), (*cuts, len(raw)))), score

    def check_parity(self, text, *, calibrated=True):
        """Compare Viterbi with every byte segmentation of a short input."""
        raw = _bytes(text)
        if len(raw) > 16:
            raise ValueError("Exhaustive parity is limited to 16 input bytes")
        pieces, score = self.viterbi(raw, calibrated=calibrated)
        assert self.bow is not None
        first = self.bow if calibrated else self._base_emission

        def piece_score(piece):
            probability = math.log(first[piece[0]])
            for i, byte in enumerate(piece[1:], 1):
                context = piece[max(i - self.order, 0) : i]
                end = self._end_probability(context) if calibrated else 0.5
                probability += math.log1p(-end) + math.log(self._byte_probability(context, byte))
            end = self._end_probability(piece[-self.order :]) if calibrated else 0.5
            return probability + math.log(end)

        brute_score = (
            max(
                sum(piece_score(raw[a:b]) for a, b in zip((0, *cuts), (*cuts, len(raw))))
                for count in range(len(raw))
                for cuts in combinations(range(1, len(raw)), count)
            )
            if raw
            else 0.0
        )
        return {
            "passed": b"".join(pieces) == raw and math.isclose(score, brute_score, abs_tol=1e-10),
            "pieces_hex": [piece.hex() for piece in pieces],
            "viterbi_score": score,
            "exhaustive_score": brute_score,
            "segmentations_checked": 1 << max(0, len(raw) - 1),
        }


def _words(text):
    if not isinstance(text, str):
        raise TypeError("Expected Unicode text")
    return tuple(re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFKC", text).casefold()))


class _VisibleHTML(HTMLParser):
    _break_tags = frozenset(
        {
            "address",
            "article",
            "aside",
            "blockquote",
            "br",
            "caption",
            "dd",
            "details",
            "dialog",
            "div",
            "dl",
            "dt",
            "fieldset",
            "figcaption",
            "figure",
            "footer",
            "form",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "header",
            "hgroup",
            "hr",
            "li",
            "main",
            "menu",
            "nav",
            "ol",
            "p",
            "pre",
            "section",
            "summary",
            "table",
            "tbody",
            "td",
            "tfoot",
            "th",
            "thead",
            "tr",
            "ul",
        }
    )

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "template"):
            self.hidden += 1
        elif tag in self._break_tags and not self.hidden:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "template"):
            self.hidden = max(0, self.hidden - 1)
        elif tag in self._break_tags and not self.hidden:
            self.parts.append(" ")

    def handle_startendtag(self, tag, attrs):
        if tag in self._break_tags and not self.hidden:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


class GCLLM_CascadeAudit:
    """Replay versioned GC-Cascade filtering and extraction (arXiv:2612.02061).

    Scorers take HTML and return a keep score in [0, 1]. A stage refers scores
    strictly between its two thresholds. The extractor processes the HTML of
    kept items. References provide the desired keep decision and extracted text.
    """

    def __init__(self, extraction_spec_version, filter_spec_version, extractor, stages):
        if not extraction_spec_version or not filter_spec_version or not callable(extractor):
            raise ValueError("Both spec versions and an extractor are required")
        self.extraction_spec_version = extraction_spec_version
        self.filter_spec_version = filter_spec_version
        self.extractor = extractor
        self.stages = tuple(stages)
        names = set()
        for name, scorer, drop_max, keep_min in self.stages:
            if not name or name in names or not callable(scorer) or not 0 <= drop_max < keep_min <= 1:
                raise ValueError("Each stage needs a unique name, scorer and ordered thresholds")
            names.add(name)
        if not names:
            raise ValueError("At least one cascade stage is required")

    def audit(self, rows):
        """Report full-set recall (including unresolved keep items) and review load."""
        seen = set()
        result = []
        totals: Counter[str] = Counter()
        stages = {name: Counter(reached=0, kept=0, dropped=0, referred=0) for name, _, _, _ in self.stages}
        for row in rows:
            item_id, html, reference, keep = (row[key] for key in ("id", "html", "reference_text", "keep"))
            if item_id in seen or type(keep) is not bool or not isinstance(html, str):
                raise ValueError("Each row needs a unique ID, string HTML and Boolean keep label")
            seen.add(item_id)
            target = Counter(_words(reference))
            decision = None
            route = []
            for name, scorer, drop_max, keep_min in self.stages:
                score = float(scorer(html))
                if not 0 <= score <= 1:
                    raise ValueError(f"Stage {name} returned an invalid keep score")
                counts = stages[name]
                counts["reached"] += 1
                route.append({"stage": name, "score": score})
                if score >= keep_min or score <= drop_max:
                    decision = score >= keep_min
                    counts["kept" if decision else "dropped"] += 1
                    break
                counts["referred"] += 1
            totals["positive"] += keep
            totals["true_positive"] += decision is True and keep
            totals["false_positive"] += decision is True and not keep
            totals["true_negative"] += decision is False and not keep
            totals["false_negative"] += decision is False and keep
            totals["unresolved"] += decision is None
            totals["unresolved_positive"] += decision is None and keep
            totals["referred"] += len(route) > 1 or decision is None
            extracted = Counter(_words(self.extractor(html))) if decision is True else Counter()
            parser = _VisibleHTML()
            parser.feed(html)
            parser.close()
            source = Counter(_words("".join(parser.parts)))
            unsupported = sum((extracted - source).values())
            overlap = sum((target & extracted).values()) if keep else 0
            ref_count = target.total() if keep else 0
            totals["matched_tokens"] += overlap
            totals["output_tokens"] += extracted.total()
            totals["reference_tokens"] += ref_count
            totals["unsupported_tokens"] += unsupported
            if decision is True and keep:
                totals["kept_matched_tokens"] += overlap
                totals["kept_total_tokens"] += ref_count + extracted.total()
            result.append(
                {
                    "id": item_id,
                    "keep": decision,
                    "reference_keep": keep,
                    "route": route,
                    "extraction_f1": _ratio(2 * overlap, ref_count + extracted.total()),
                    "unsupported_tokens": unsupported,
                }
            )
        if not result:
            raise ValueError("The cascade audit requires labeled HTML rows")
        return {
            "extraction_spec_version": self.extraction_spec_version,
            "filter_spec_version": self.filter_spec_version,
            "filter_precision": _ratio(totals["true_positive"], totals["true_positive"] + totals["false_positive"]),
            "filter_recall": _ratio(totals["true_positive"], totals["positive"]),
            "referral_rate": totals["referred"] / len(result),
            "extraction_f1": _ratio(2 * totals["matched_tokens"], totals["output_tokens"] + totals["reference_tokens"]),
            "kept_extraction_f1": _ratio(2 * totals["kept_matched_tokens"], totals["kept_total_tokens"]),
            "unsupported_token_rate": _ratio(totals["unsupported_tokens"], totals["output_tokens"]),
            "totals": dict(totals),
            "stages": {name: dict(counts) for name, counts in stages.items()},
            "items": result,
        }


def _normalized(text):
    if not isinstance(text, str):
        raise TypeError("Corpus documents must contain Unicode text")
    return " ".join(unicodedata.normalize("NFKC", text.removeprefix("\ufeff")).casefold().split())


def _shingles(text, size):
    tokens = _words(text)
    width = min(size, len(tokens))
    return {tokens[i : i + width] for i in range(len(tokens) - width + 1)} if width else set()


class CorpusDedupCollisionAudit:
    """Audit byte, normalized and shingle overlap plus supplied document families.

    The strongest matching layer is reported for each pair. Connected components
    join transitive matches, including supplied families for semantic duplicates.
    """

    def __init__(self, shingle_size=3, threshold=0.8):
        if isinstance(shingle_size, bool) or not isinstance(shingle_size, int) or shingle_size < 1:
            raise ValueError("shingle_size must be a positive integer")
        if not 0 < threshold <= 1:
            raise ValueError("threshold must lie in (0, 1]")
        self.shingle_size = shingle_size
        self.threshold = threshold

    def audit(self, rows):
        """Rows carry id/text and may supply a family ID and split label."""
        items = []
        identifiers = set()
        for row in rows:
            key, raw = row["id"], row["text"]
            if key in identifiers:
                raise ValueError(f"Duplicate corpus item ID {key!r}")
            identifiers.add(key)
            normalized = _normalized(raw)
            if not normalized:
                raise ValueError(f"Empty normalized text for item {key!r}")
            items.append(
                {
                    "id": key,
                    "split": row.get("split"),
                    "family": row.get("family"),
                    "raw_sha256": sha256(raw.encode()).hexdigest(),
                    "normalized_sha256": sha256(normalized.encode()).hexdigest(),
                    "shingles": _shingles(normalized, self.shingle_size),
                }
            )

        parents = list(range(len(items)))

        def find(node):
            while parents[node] != node:
                parents[node] = parents[parents[node]]
                node = parents[node]
            return node

        matches = []
        for i, j in combinations(range(len(items)), 2):
            a, b = items[i], items[j]
            score = len(a["shingles"] & b["shingles"]) / len(a["shingles"] | b["shingles"])
            if a["raw_sha256"] == b["raw_sha256"]:
                layer = "exact"
            elif a["normalized_sha256"] == b["normalized_sha256"]:
                layer = "normalized"
            elif score >= self.threshold:
                layer = "near"
            elif a["family"] is not None and a["family"] == b["family"]:
                layer = "family"
            else:
                continue
            matches.append({"left": a["id"], "right": b["id"], "layer": layer, "jaccard": score})
            parents[find(j)] = find(i)

        clusters: dict[int, list[dict[str, Any]]] = {}
        for i, item in enumerate(items):
            clusters.setdefault(find(i), []).append(item)
        cluster_reports = []
        for members in clusters.values():
            splits = sorted({item["split"] for item in members if item["split"] is not None})
            cluster_reports.append({"ids": [item["id"] for item in members], "splits": splits})
        collisions = [cluster for cluster in cluster_reports if len(cluster["splits"]) > 1]
        return {
            "counts": dict(Counter(match["layer"] for match in matches)),
            "document_hashes": [
                {key: item[key] for key in ("id", "raw_sha256", "normalized_sha256")} for item in items
            ],
            "matches": matches,
            "clusters": cluster_reports,
            "cross_split_clusters": collisions,
            "family_disjoint": not collisions,
        }


def audit_benchmark_leakage(training, benchmark, *, shingle_size=3, threshold=0.8):
    """Find benchmark overlap against training surfaces and supplied families.

    IDs may repeat across splits, but must be unique within each split. Output
    preserves the original namespaced pair IDs for tracing contamination.
    """
    training = list(training)
    benchmark = list(benchmark)
    if not training or not benchmark:
        raise ValueError("Training and benchmark must both contain documents")
    rows = [
        {**row, "split": split, "id": (split, row["id"])}
        for split, collection in (("train", training), ("benchmark", benchmark))
        for row in collection
    ]
    audit = CorpusDedupCollisionAudit(shingle_size, threshold).audit(rows)
    affected = {
        key for cluster in audit["cross_split_clusters"] for split, key in cluster["ids"] if split == "benchmark"
    }
    return {
        "benchmark_count": len(benchmark),
        "affected_ids": [row["id"] for row in benchmark if row["id"] in affected],
        "leakage_rate": len(affected) / len(benchmark),
        "cross_split_matches": [match for match in audit["matches"] if match["left"][0] != match["right"][0]],
        "cross_split_clusters": audit["cross_split_clusters"],
    }


class FastMix_Hypergradient:
    """One-step FastMix bilevel reference (arXiv:2606.14971).

    The Torch callables accept float64 parameters and return scalar losses.
    The data simplex is parameterized by logits, with no proxy sampling noise.
    """

    def __init__(self, domain_losses, validation_loss, *, lr):
        self.domain_losses = tuple(domain_losses)
        if len(self.domain_losses) < 2 or not all(callable(loss) for loss in self.domain_losses):
            raise ValueError("At least two callable source losses are required")
        if not callable(validation_loss) or not math.isfinite(lr) or lr <= 0:
            raise ValueError("A callable validation loss and positive finite lr are required")
        self.validation_loss = validation_loss
        self.lr = lr

    def evaluate(self, theta, logits, *, eps=1e-5):
        """Return direct, simplex and logit gradients, with centered differences."""
        import torch

        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        theta = torch.as_tensor(theta, dtype=torch.float64).detach().clone().requires_grad_()
        logits = torch.as_tensor(logits, dtype=torch.float64, device=theta.device).detach()
        if logits.shape != (len(self.domain_losses),) or not theta.numel():
            raise ValueError("Use one logit per source and at least one model parameter")
        if not torch.isfinite(logits).all() or not torch.isfinite(theta).all():
            raise ValueError("Model parameters and logits must be finite")

        def scalar(loss, params):
            value = loss(params)
            if not isinstance(value, torch.Tensor) or value.ndim or not torch.isfinite(value):
                raise ValueError("Each loss must return a finite scalar Torch tensor")
            return value

        def gradient(value, params):
            if value.requires_grad:
                (grad,) = torch.autograd.grad(value, params, allow_unused=True)
                if grad is not None:
                    return grad
            return torch.zeros_like(params)

        source_grad = torch.stack([gradient(scalar(loss, theta), theta).flatten() for loss in self.domain_losses])
        weights = logits.softmax(dim=0)

        def update(mixture):
            return theta.detach() - self.lr * (mixture @ source_grad).reshape(theta.shape)

        updated = update(weights).requires_grad_()
        validation = scalar(self.validation_loss, updated)
        direct = -self.lr * (source_grad @ gradient(validation, updated).flatten())
        logit_gradient = weights * (direct - weights @ direct)
        with torch.no_grad():
            directions = torch.eye(len(weights), dtype=weights.dtype, device=weights.device) * eps
            fd = torch.stack(
                [
                    (
                        scalar(self.validation_loss, update((logits + direction).softmax(0)))
                        - scalar(self.validation_loss, update((logits - direction).softmax(0)))
                    )
                    / (2 * eps)
                    for direction in directions
                ]
            )
            simplex_checks = []
            for i in range(len(weights) - 1):
                direction = directions[i] - directions[-1]
                if torch.any(weights - direction < 0) or torch.any(weights + direction < 0):
                    continue
                difference = (
                    scalar(self.validation_loss, update(weights + direction))
                    - scalar(self.validation_loss, update(weights - direction))
                ) / (2 * eps)
                projected = direct[i] - direct[-1]
                if not torch.isfinite(difference):
                    raise ValueError("Simplex finite difference is nonfinite")
                simplex_checks.append(
                    {
                        "source": i,
                        "against": len(weights) - 1,
                        "finite_difference": difference.item(),
                        "analytical": projected.item(),
                    }
                )
        if not all(torch.isfinite(value).all() for value in (source_grad, updated, direct, logit_gradient, fd)):
            raise ValueError("One-step update produced a nonfinite derivative")
        return {
            "weights": weights.tolist(),
            "updated_parameters": updated.tolist(),
            "validation_loss": validation.item(),
            "weight_gradient": direct.tolist(),
            "simplex_gradient": (direct - direct.mean()).tolist(),
            "logit_gradient": logit_gradient.tolist(),
            "finite_difference": fd.tolist(),
            "max_abs_error": (fd - logit_gradient).abs().max().item(),
            "simplex_finite_differences": simplex_checks,
        }


class ConvexTok_SharedBudget:
    """Micro colored-flow LP and integer oracle (arXiv:2605.22821).

    Single bytes are always available. Candidate multistrings share a single
    activation variable per byte piece, across every document and occurrence.
    """

    def __init__(self, documents, candidates, budget):
        self.documents = tuple(raw for doc in documents if (raw := _bytes(doc)))
        self.candidates = tuple(sorted({_bytes(candidate) for candidate in candidates}))
        if not self.documents:
            raise ValueError("At least one nonempty document is required")
        if any(len(piece) < 2 for piece in self.candidates):
            raise ValueError("Priced pieces must span at least two bytes")
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError("budget must be a nonnegative integer")
        self.budget = min(budget, len(self.candidates))

    def solve(self):
        """Solve fractional flow and enumerate tiny vocabularies."""
        import numpy as np

        size = len(self.candidates)
        budget = self.budget
        if math.comb(size, budget) > 100_000:
            raise ValueError("The integer oracle is limited to 100,000 candidate subsets")
        graphs = []
        edges = []
        byte_count = 0
        for raw in self.documents:
            graph: list[list[tuple[int, int | None]]] = [[] for _ in raw]
            for start in range(len(raw)):
                graph[start].append((start + 1, None))
                for piece_id, piece in enumerate(self.candidates):
                    if raw.startswith(piece, start):
                        end = start + len(piece)
                        graph[start].append((end, piece_id))
                        edges.append((byte_count + start, byte_count + end, piece_id))
            byte_count += len(raw)
            graphs.append(graph)

        # Each byte cut must carry one unit of flow. Its free edge fills the
        # gap left by priced edges, so only the latter need explicit variables.
        edge_count = len(edges)
        variables = edge_count + size
        constraints = byte_count + edge_count + size + 1
        if (constraints + 1) * (variables + constraints + 1) > 4_000_000:
            raise ValueError("The micro flow LP tableau is limited to 4,000,000 cells")
        tableau = np.zeros((constraints + 1, variables + constraints + 1))
        constraint_ids = np.arange(constraints)
        basis = variables + constraint_ids
        tableau[constraint_ids, basis] = 1
        tableau[:byte_count, -1] = 1
        for edge, (source, target, piece) in enumerate(edges):
            tableau[source:target, edge] = 1
            tableau[byte_count + edge, edge] = 1
            tableau[byte_count + edge, edge_count + piece] = -1
            tableau[-1, edge] = -(target - source - 1)
        indices = np.arange(size)
        tableau[byte_count + edge_count + indices, edge_count + indices] = 1
        tableau[byte_count + edge_count + indices, -1] = 1
        tableau[-2, edge_count:variables] = 1
        tableau[-2, -1] = budget

        # Byte-only segmentation gives an initial feasible slack basis.
        # Bland's rule makes degenerate pivots deterministic and avoids cycles.
        tol = 1e-9
        for _ in range(10_000):
            improving = np.flatnonzero(tableau[-1, :-1] < -tol)
            if not improving.size:
                break
            column = improving[0]
            eligible = np.flatnonzero(tableau[:-1, column] > tol)
            if not eligible.size:
                raise RuntimeError("Shared vocabulary LP is unexpectedly unbounded")
            ratios = tableau[eligible, -1] / tableau[eligible, column]
            tied = eligible[ratios <= ratios.min() + tol]
            row = tied[basis[tied].argmin()]
            pivot = tableau[row] / tableau[row, column]
            tableau -= tableau[:, column, None] * pivot
            tableau[row] = pivot
            basis[row] = column
        else:
            raise RuntimeError("Shared vocabulary LP did not converge")

        def path_cost(selection):
            active = set(selection)
            total = 0
            for graph in graphs:
                distance = [0] + [len(graph) + 1] * len(graph)
                for start, outgoing in enumerate(graph):
                    for end, piece in outgoing:
                        if piece is None or piece in active:
                            distance[end] = min(distance[end], distance[start] + 1)
                total += distance[-1]
            return total

        # Adding vocabulary entries preserves feasibility and never increases
        # shortest-path cost, so enumerating exactly budget entries suffices.
        exact_cost, exact_ids = min(
            (path_cost(selection), selection) for selection in combinations(range(size), budget)
        )
        solution = np.zeros(variables + constraints)
        solution[basis] = tableau[:-1, -1]
        activations = solution[edge_count:variables]
        rounded_ids = sorted(range(size), key=lambda piece: (-activations[piece], piece))[:budget]
        rounded_cost = path_cost(rounded_ids)
        relaxed_cost = float(byte_count - tableau[-1, -1])
        if relaxed_cost > exact_cost + 1e-8 or exact_cost > rounded_cost or activations.sum() > budget + 1e-8:
            raise RuntimeError("Shared vocabulary bounds or budget violated")
        return {
            "relaxed_cost": relaxed_cost,
            "exact_cost": exact_cost,
            "rounded_cost": rounded_cost,
            "exact_vocabulary": tuple(self.candidates[piece] for piece in exact_ids),
            "rounded_vocabulary": tuple(self.candidates[piece] for piece in rounded_ids),
            "relaxed_activations": activations.tolist(),
            "candidate_order_hex": [piece.hex() for piece in self.candidates],
            "priced_budget": budget,
            "independent_byte_cost": byte_count,
        }


def audit_multilingual_fertility(tokenizer, samples_by_language):
    """Report aggregate token fertility by language and the exact denominators.

    Samples are strings or (text, word_count) pairs for languages where
    whitespace is an unsuitable word boundary. Byte and codepoint metrics
    always count the original source, including whitespace and BOM.
    """
    if not samples_by_language:
        raise ValueError("At least one language is required")
    results = {}
    for language, samples in samples_by_language.items():
        if isinstance(samples, str):
            raise TypeError("Each language must contain a sequence of samples")
        words = tokens = source_bytes = codepoints = documents = whitespace_estimates = 0
        for sample in samples:
            if isinstance(sample, str):
                text, count = sample, len(sample.split())
                whitespace_estimates += 1
            else:
                text, count = sample
                if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
                    raise ValueError("Reference word counts must be nonnegative integers")
            if not isinstance(text, str):
                raise TypeError("Fertility samples must contain Unicode text")
            tokens += len(_encode_no_special(tokenizer, text))
            words += int(count)
            source_bytes += len(text.encode("utf-8"))
            codepoints += len(text)
            documents += 1
        if not documents or not source_bytes:
            raise ValueError(f"Language {language!r} needs at least one source byte")
        results[language] = {
            "documents": documents,
            "tokens": tokens,
            "words": words,
            "utf8_bytes": source_bytes,
            "codepoints": codepoints,
            "tokens_per_word": _ratio(tokens, words),
            "bytes_per_token": _ratio(source_bytes, tokens),
            "tokens_per_codepoint": tokens / codepoints,
            "whitespace_word_estimates": whitespace_estimates,
        }
    return {"languages": results}


def _tokenizer_bytes(tokenizer, ids, *, fragment=False):
    if callable(getattr(tokenizer, "decode_bytes", None)):
        return tokenizer.decode_bytes(ids, skip_special_tokens=True).hex()
    encoding = getattr(tokenizer, "encoding", None)
    if encoding is not None and callable(getattr(encoding, "decode_bytes", None)):
        special_ids = getattr(tokenizer, "_special_ids", ())
        return encoding.decode_bytes([id_ for id_ in ids if id_ not in special_ids]).hex()
    try:
        decoded = _decode_clean(tokenizer, ids)
    except UnicodeDecodeError:
        if not fragment:
            raise
        return None
    return decoded.encode("utf-8").hex()


def check_tokenizer_parity(reference, candidate, samples=None):
    """Compare IDs, special insertion and decoded bytes on deterministic probes.

    Each full encode checks merge order via ID sequence equality. Single-token
    fragments are inspected separately and use lossless byte decode when exposed.
    """
    if samples is None:
        samples = ("", "\ufeffhello", "aaba ababa", "<bos><eos><pad>", "中🙂e\u0301", " a\r\n\t")
    elif isinstance(samples, str):
        samples = (samples,)
    special_names = ("bos", "eos", "pad")
    tokenizers = (reference, candidate)
    specials = [
        {name: getattr(tokenizer, f"{name}_id", getattr(tokenizer, f"{name}_token_id", None)) for name in special_names}
        for tokenizer in tokenizers
    ]

    def probe(tokenizer, known, text):
        ids = _encode_no_special(tokenizer, text)
        encode_params: Mapping[str, Any]
        try:
            encode_params = signature(tokenizer.encode).parameters
        except (TypeError, ValueError):
            encode_params = {}
        insertions = {}
        for name in ("bos", "eos"):
            special = known[name]
            if special is None:
                continue
            flag = f"add_{name}"
            if flag in encode_params:
                insertions[name] = list(tokenizer.encode(text, **{flag: True}))
            else:
                # HF fast tokenizers expose declared IDs and a joint special-token switch.
                insertions[name] = [special, *ids] if name == "bos" else [*ids, special]
        return {
            "ids": ids,
            "decoded_hex": _tokenizer_bytes(tokenizer, ids),
            "fragment_hex": [_tokenizer_bytes(tokenizer, [id_], fragment=True) for id_ in ids],
            "explicit_special_ids": insertions,
        }

    differences = []
    lossy = []
    checked = 0
    for text in samples:
        expected = text.encode("utf-8").hex()
        ref, new = (probe(tokenizer, known, text) for tokenizer, known in zip(tokenizers, specials))
        checked += 1
        keys = [key for key in ref if ref[key] != new[key]]
        if keys:
            differences.append({"sample": text, "fields": keys, "reference": ref, "candidate": new})
        if ref["decoded_hex"] != expected or new["decoded_hex"] != expected:
            lossy.append(
                {
                    "sample": text,
                    "reference": ref["decoded_hex"] != expected,
                    "candidate": new["decoded_hex"] != expected,
                }
            )
    if not checked:
        raise ValueError("At least one tokenizer probe is required")
    return {
        "passed": not differences and specials[0] == specials[1],
        "checked": checked,
        "differences": differences,
        "lossy_roundtrips": lossy,
        "reference_special_ids": specials[0],
        "candidate_special_ids": specials[1],
        "native_fragment_bytes": [
            callable(getattr(tokenizer, "decode_bytes", None))
            or callable(getattr(getattr(tokenizer, "encoding", None), "decode_bytes", None))
            for tokenizer in tokenizers
        ],
    }


def calibrate_blackbox_contamination(negative_scores, probe_scores, *, positive_scores=None, alpha=0.05):
    """Calibrate high contamination scores using held-out clean controls.

    One-sided conformal p-values use conservative tie handling. Error control
    is per probe and requires exchangeability with the clean controls. Positive
    controls estimate power, while detections alone do not identify prevalence.
    """
    from bisect import bisect_left

    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")

    def finite_scores(values):
        scores = [float(score) for score in values]
        if not scores or not all(math.isfinite(score) for score in scores):
            raise ValueError("Each score set must be nonempty and finite")
        return scores

    negatives = sorted(finite_scores(negative_scores))

    def pvalues(scores):
        return [
            (len(negatives) - bisect_left(negatives, score) + 1) / (len(negatives) + 1)
            for score in finite_scores(scores)
        ]

    p = pvalues(probe_scores)
    flags = [value <= alpha for value in p]
    positive = None if positive_scores is None else pvalues(positive_scores)
    return {
        "negative_controls": len(negatives),
        "alpha": alpha,
        "attainable_resolution": 1 / (len(negatives) + 1),
        "can_flag": 1 / (len(negatives) + 1) <= alpha,
        "p_values": p,
        "flagged": flags,
        "flag_rate": sum(flags) / len(flags),
        "positive_controls": len(positive) if positive is not None else 0,
        "positive_control_recall": (
            sum(value <= alpha for value in positive) / len(positive) if positive is not None else None
        ),
    }


def exact_mcnemar_matched_items(reference, candidate):
    """Compute two-sided exact McNemar p for paired Boolean item outcomes."""
    if isinstance(reference, Mapping) or isinstance(candidate, Mapping):
        if (
            not isinstance(reference, Mapping)
            or not isinstance(candidate, Mapping)
            or reference.keys() != candidate.keys()
        ):
            raise ValueError("Matched outcome mappings must have identical item IDs")
        pairs = [(reference[key], candidate[key]) for key in reference]
    else:
        reference = list(reference)
        candidate = list(candidate)
        if len(reference) != len(candidate):
            raise ValueError("Matched outcome vectors must have the same length")
        pairs = list(zip(reference, candidate))
    if not pairs or any(type(outcome) is not bool for pair in pairs for outcome in pair):
        raise ValueError("A nonempty set of paired Boolean outcomes is required")
    counts = Counter(pairs)
    reference_only = counts[True, False]
    candidate_only = counts[False, True]
    discordant = reference_only + candidate_only
    term = tail = 1
    for i in range(1, min(reference_only, candidate_only) + 1):
        term = term * (discordant - i + 1) // i
        tail += term
    return {
        "n_items": len(pairs),
        "both_correct": counts[True, True],
        "both_incorrect": counts[False, False],
        "reference_only": reference_only,
        "candidate_only": candidate_only,
        "discordant": discordant,
        "accuracy_delta": (candidate_only - reference_only) / len(pairs),
        "p_value": min(1.0, (2 * tail) / (1 << discordant)),
    }


def fit_mixeval_bradley_terry(comparisons, *, ridge=1.0, confidence=0.95):
    """Fit regularized Bradley–Terry scores with Laplace posterior uncertainty.

    Comparisons are (A, B, outcome[, stratum]) with A outcomes 0, 0.5, or 1.
    Ties count as half a win. A reversal occurs when the pooled score
    difference has the opposite sign from those in all eligible strata.
    A stratum is eligible only when its comparison graph connects the pair.
    """
    import numpy as np

    if not math.isfinite(ridge) or ridge <= 0 or not 0 < confidence < 1:
        raise ValueError("ridge must be positive and confidence must lie in (0, 1)")
    pooled: dict[tuple[str, str], list[Any]] = {}
    strata: dict[str, dict[tuple[str, str], list[Any]]] = {}
    unstratified = 0
    for row in comparisons:
        if len(row) not in (3, 4):
            raise ValueError("Comparisons need two models, an outcome and optional stratum")
        a, b, outcome, *stratum_labels = row
        stratum = stratum_labels[0] if stratum_labels else None
        if not isinstance(a, str) or not isinstance(b, str) or a == b:
            raise ValueError("Comparisons need distinct string model labels and optional stratum")
        if outcome not in (0, 0.5, 1):
            raise ValueError("Outcomes must be 0, 0.5, or 1")
        if stratum is not None and not isinstance(stratum, str):
            raise ValueError("Stratum labels must be strings")
        if a > b:
            a, b, outcome = b, a, 1 - outcome
        group_counts = [pooled.setdefault((a, b), [0, 0.0])]
        if stratum is not None:
            group_counts.append(strata.setdefault(stratum, {}).setdefault((a, b), [0, 0.0]))
        else:
            unstratified += 1
        for pair in group_counts:
            pair[0] += 1
            pair[1] += outcome
    if not pooled:
        raise ValueError("At least one comparison is required")

    names = sorted({model for pair in pooled for model in pair})

    def fit(observations, models):
        index = {model: i for i, model in enumerate(models)}
        design = np.zeros((len(observations), len(models)))
        for i, (a, b) in enumerate(observations):
            design[i, index[a]] = 1
            design[i, index[b]] = -1
        matches, wins = np.asarray(list(observations.values()), dtype=float).T
        identity = np.eye(len(models))
        scores = np.zeros(len(models))

        def objective(params):
            diff = design @ params
            return float(matches @ np.logaddexp(0, diff) - wins @ diff + 0.5 * ridge * (params @ params))

        for _ in range(100):
            diff = design @ scores
            predicted = np.exp(-np.logaddexp(0, -diff))
            gradient = design.T @ (matches * predicted - wins) + ridge * scores
            hessian = (design.T * (matches * predicted * (1 - predicted))) @ design + ridge * identity
            step = np.linalg.solve(hessian, gradient)
            if np.max(np.abs(step)) < 1e-9:
                return scores, hessian
            previous = objective(scores)
            for _ in range(35):
                proposal = scores - step
                if objective(proposal) <= previous + 1e-12 * max(1, abs(previous)):
                    scores = proposal
                    break
                step = step / 2
            else:
                raise RuntimeError("Bradley–Terry line search failed")
        raise RuntimeError("Bradley–Terry fit did not converge")

    def components(observations, models):
        members = {model: {model} for model in models}
        for a, b in observations:
            if members[a] is members[b]:
                continue
            combined = members[a] | members[b]
            for model in combined:
                members[model] = combined
        return members

    scores, hessian = fit(pooled, names)
    pooled_components = components(pooled, names)
    by_stratum = {}
    for label, group in strata.items():
        models = sorted({model for pair in group for model in pair})
        group_scores, _ = fit(group, models)
        by_stratum[label] = (dict(zip(models, group_scores)), components(group, models))

    # The prior anchors the common offset. Rank comparisons use centered scores.
    center = np.eye(len(names)) - 1 / len(names)
    covariance = center @ np.linalg.inv(hessian) @ center
    standard_error = np.sqrt(np.maximum(covariance.diagonal(), 0))
    normal = NormalDist()
    z = normal.inv_cdf(0.5 + confidence / 2)
    ranking = sorted(range(len(names)), key=lambda i: (-scores[i], names[i]))
    expected_ranks = np.ones(len(names))
    pair_results = []
    reversals = []
    for i, j in combinations(ranking, 2):
        a, b = names[i], names[j]
        difference = float(scores[i] - scores[j])
        se = math.sqrt(covariance[i, i] + covariance[j, j] - 2 * covariance[i, j])
        probability = normal.cdf(difference / se)
        expected_ranks[i] += 1 - probability
        expected_ranks[j] += probability
        pair_results.append(
            {
                "model_a": a,
                "model_b": b,
                "probability_a_ranks_higher": probability,
                "score_difference_interval": [difference - z * se, difference + z * se],
                "connected_by_comparisons": b in pooled_components[a],
            }
        )
        differences = {
            label: float(group_scores[a] - group_scores[b])
            for label, (group_scores, members) in by_stratum.items()
            if a in members and b in members[a]
        }
        if len(differences) >= 2 and difference > 1e-9 and all(value < -1e-9 for value in differences.values()):
            reversals.append(
                {
                    "models": [a, b],
                    "pooled_score_difference": difference,
                    "stratum_score_differences": differences,
                }
            )
    return {
        "ranking": [
            {
                "model": names[i],
                "score": float(scores[i]),
                "expected_rank": float(expected_ranks[i]),
                "score_interval": [float(scores[i] - z * standard_error[i]), float(scores[i] + z * standard_error[i])],
            }
            for i in ranking
        ],
        "pairwise_uncertainty": pair_results,
        "simpson_reversals": reversals,
        "comparisons": sum(count for count, _ in pooled.values()),
        "unstratified_comparisons": unstratified,
        "ridge": ridge,
        "confidence": confidence,
    }
