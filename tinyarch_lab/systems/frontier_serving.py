"""CPU references and analytical estimates for hybrid inference and scheduling.

Experimental extension to core ``tinyarch_lab.systems`` modules (``hardware``,
``kv_cache``, ``roofline``, ``serving``, ``parallelism``, ``throughput``),
reusing shared validation helpers without altering core serving contracts.
Marconi (§4, arXiv:2411.19379), Jenga (arXiv:2503.18292), FlashStates,
MiniMax M4 (§3.3.2), TurboQuant (§3.2, arXiv:2504.19874), Cross-Model KV
Transfer (arXiv:2608.03893), and LASP-2 (arXiv:2502.07563) motivate the
corresponding mechanisms. The trace inputs and explicit capacities model
costs without inferring measured throughput.
"""

from __future__ import annotations

import math
from collections import Counter, OrderedDict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product
from statistics import NormalDist

import numpy as np
import torch
from torch import Tensor

from .serving import _positive_int


def _nonnegative(name: str, value: float, *, positive: bool = False) -> None:
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'} and finite")


@dataclass
class _RadixNode:
    edge: tuple[int, ...]
    checkpoint: bool = False
    accessed: int = 0
    children: dict[int, _RadixNode] = field(default_factory=dict)


class Marconi_PrefixCache:
    """Store KV on radix edges and SSM checkpoints at prompt splits and decode ends."""

    def __init__(
        self,
        kv_bytes_per_token: int = 1,
        ssm_bytes: int = 1,
        flop_per_token: float = 1,
        attention_flops: float = 0,
        *,
        recency_weight: float = 0.5,
    ):
        _positive_int("kv_bytes_per_token", kv_bytes_per_token, zero=True)
        _positive_int("ssm_bytes", ssm_bytes, zero=True)
        _nonnegative("flop_per_token", flop_per_token)
        _nonnegative("attention_flops", attention_flops)
        if kv_bytes_per_token == ssm_bytes == 0 or not 0 <= recency_weight <= 1:
            raise ValueError("cache entries need positive storage and recency weight must be in [0, 1]")
        self.kv_bytes_per_token = kv_bytes_per_token
        self.ssm_bytes = ssm_bytes
        self.flop_per_token = flop_per_token
        self.attention_flops = attention_flops
        self.recency_weight = recency_weight
        self._root = _RadixNode(())
        self._clock = 0

    def _flops(self, length: int) -> float:
        return self.flop_per_token * length + self.attention_flops * length * (length + 1) / 2

    @staticmethod
    def _common(left: tuple[int, ...], right: tuple[int, ...]) -> int:
        for index, (first, second) in enumerate(zip(left, right)):
            if first != second:
                return index
        return min(len(left), len(right))

    def lookup(self, tokens: Sequence[int]) -> dict:
        """Report recoverable checkpoint length and independently matching KV length."""
        node = self._root
        tokens = tuple(tokens)
        matched = checkpoint = 0
        self._clock += 1
        while matched < len(tokens) and tokens[matched] in node.children:
            node = node.children[tokens[matched]]
            shared = self._common(tokens[matched:], node.edge)
            matched += shared
            node.accessed = self._clock
            if shared != len(node.edge):
                break
            if node.checkpoint:
                checkpoint = matched
        if self.ssm_bytes == 0:
            checkpoint = matched
        return {"checkpoint_tokens": checkpoint, "kv_tokens": matched, "saved_flops": self._flops(checkpoint)}

    def admit(self, tokens: Sequence[int], prompt_length: int | None = None) -> dict:
        """Insert a completed trace and report reuse available before insertion."""
        tokens = tuple(tokens)
        prompt_length = len(tokens) if prompt_length is None else prompt_length
        _positive_int("prompt_length", prompt_length, zero=True)
        if not tokens or prompt_length > len(tokens):
            raise ValueError("admission needs a nonempty sequence and a valid prompt length")
        hit = self.lookup(tokens)
        node = self._root
        depth = 0
        admitted = []
        while depth < len(tokens):
            suffix = tokens[depth:]
            old = node.children.get(suffix[0])
            if old is None:
                if depth and depth <= prompt_length and node.children and not node.checkpoint:
                    node.checkpoint = True
                    admitted.append(depth)
                node.children[suffix[0]] = node = _RadixNode(suffix, accessed=self._clock)
                depth = len(tokens)
                break
            shared = self._common(suffix, old.edge)
            depth += shared
            if shared < len(old.edge):
                branch = _RadixNode(old.edge[:shared], accessed=self._clock)
                node.children[suffix[0]] = branch
                old.edge = old.edge[shared:]
                branch.children[old.edge[0]] = old
                node = branch
                if depth <= prompt_length:
                    node.checkpoint = True
                    admitted.append(depth)
            else:
                node = old
        if not node.checkpoint:
            admitted.append(len(tokens))
        node.checkpoint = True
        node.accessed = self._clock
        return {**hit, "admitted_checkpoints": tuple(admitted), "bytes": self.bytes}

    def _nodes(self, parent: _RadixNode, prefix: tuple[int, ...] = (), ancestor: int = 0):
        stack = [(parent, node, prefix, ancestor) for node in reversed(parent.children.values())]
        while stack:
            parent, node, prefix, ancestor = stack.pop()
            path = prefix + node.edge
            yield parent, node, path, ancestor
            nearest = len(path) if node.checkpoint else ancestor
            stack.extend((node, child, path, nearest) for child in reversed(node.children.values()))

    @property
    def bytes(self) -> int:
        return sum(
            len(node.edge) * self.kv_bytes_per_token + node.checkpoint * self.ssm_bytes
            for _, node, _, _ in self._nodes(self._root)
        )

    def evict(self) -> dict | None:
        """Evict one leaf or unary checkpoint using normalized recency and FLOP density."""
        candidates = []
        for parent, node, path, ancestor in self._nodes(self._root):
            leaf = not node.children
            if len(node.children) > 1:
                continue
            saved_bytes = node.checkpoint * self.ssm_bytes
            if leaf:
                saved_bytes += len(node.edge) * self.kv_bytes_per_token
            if saved_bytes:
                end = len(path)
                if self.ssm_bytes == 0:
                    ancestor = end - len(node.edge)
                marginal = self._flops(end) - self._flops(ancestor) if node.checkpoint or self.ssm_bytes == 0 else 0.0
                candidates.append((parent, node, path, saved_bytes, marginal))
        if not candidates:
            return None
        recency = [item[1].accessed for item in candidates]
        density = [item[4] / item[3] for item in candidates]

        def normalize(values: list) -> list[float]:
            low, high = min(values), max(values)
            return [(value - low) / (high - low) if high > low else 0.0 for value in values]

        recency = normalize(recency)
        density = normalize(density)
        weight = self.recency_weight
        scores = [weight * age + (1 - weight) * utility for age, utility in zip(recency, density)]
        index = min(range(len(candidates)), key=lambda i: (scores[i], candidates[i][1].accessed, candidates[i][2]))
        parent, node, path, saved_bytes, marginal = candidates[index]
        edge_start = node.edge[0]
        if node.children:
            (child,) = node.children.values()
            child.edge = node.edge + child.edge
            parent.children[edge_start] = child
        else:
            del parent.children[edge_start]
        return {
            "prefix": path,
            "freed_bytes": saved_bytes,
            "marginal_flops": marginal,
            "operation": "merge" if node.children else "leaf",
            "score": scores[index],
        }

    def optimal_retention(
        self, budget_bytes: int, requests: Iterable[Sequence[int]] | Mapping[tuple[int, ...], float]
    ) -> dict:
        """Exact sparse tree DP over resident KV paths and checkpoint retention."""
        _positive_int("budget_bytes", budget_bytes, zero=True)
        demand = dict(requests) if isinstance(requests, Mapping) else Counter(map(tuple, requests))
        for weight in demand.values():
            _nonnegative("request weight", weight)
        prefix_demand: Counter[tuple[int, ...]] = Counter()
        for request, weight in demand.items():
            for length in range(1, len(request) + 1):
                prefix_demand[request[:length]] += weight
        pure_kv = self.ssm_bytes == 0
        nodes = [((), self._root)]
        nodes.extend(
            (path, node)
            for _, node, path, _ in self._nodes(self._root)
            if len(path) * self.kv_bytes_per_token <= budget_bytes
        )
        ancestors: dict[tuple[int, ...], set[int]] = {(): {0}}
        for path, node in nodes:
            nearest = ancestors[path]
            checkpoint_cost = len(path) * self.kv_bytes_per_token + self.ssm_bytes
            if node.checkpoint and not pure_kv and checkpoint_cost <= budget_bytes:
                nearest = nearest | {len(path)}
            for child in node.children.values():
                ancestors[path + child.edge] = nearest

        def solve(
            path: tuple[int, ...],
            node: _RadixNode,
            ancestor: int,
            children: list[dict[int, dict[int, tuple[float, tuple[tuple[int, ...], ...]]]]],
        ) -> dict[int, tuple[float, tuple[tuple[int, ...], ...]]]:
            edge_bytes = len(node.edge) * self.kv_bytes_per_token
            results: dict[int, tuple[float, tuple[tuple[int, ...], ...]]] = {0: (0.0, ())}
            retain_options = (False, True) if node.checkpoint and not pure_kv else (False,)
            for retain in retain_options:
                end = len(path)
                used = edge_bytes + retain * self.ssm_bytes
                checkpoint = end if retain else ancestor
                if end * self.kv_bytes_per_token + retain * self.ssm_bytes > budget_bytes:
                    continue
                if pure_kv:
                    savings = sum(
                        (self._flops(depth) - self._flops(depth - 1)) * prefix_demand[path[:depth]]
                        for depth in range(end - len(node.edge) + 1, end + 1)
                    )
                else:
                    savings = (self._flops(checkpoint) - self._flops(ancestor)) * prefix_demand[path]
                combinations: dict[tuple[int, int], tuple[float, tuple[tuple[int, ...], ...]]] = {
                    (used, 0): (savings, (path,) if retain else ())
                }
                for frontiers in children:
                    options = frontiers[checkpoint]
                    merged: dict[tuple[int, int], tuple[float, tuple[tuple[int, ...], ...]]] = {}
                    for (cost, active_children), (value, kept) in combinations.items():
                        for extra, (gain, selected) in options.items():
                            total = cost + extra
                            key = (total, min(2, active_children + bool(selected)))
                            if total <= budget_bytes and (key not in merged or value + gain > merged[key][0]):
                                merged[key] = (value + gain, kept + selected)
                    combinations = merged
                for (cost, active_children), candidate in combinations.items():
                    # Online eviction cannot drop a checkpoint while both branches survive.
                    if node.checkpoint and not retain and not pure_kv and active_children == 2:
                        continue
                    if cost not in results or candidate[0] > results[cost][0]:
                        results[cost] = candidate
            return results

        # Reverse preorder visits children before parents and releases their DP
        # tables after merging. Long chains never consume Python stack frames.
        solved: dict[tuple[int, ...], dict[int, dict[int, tuple[float, tuple[tuple[int, ...], ...]]]]] = {}
        for path, node in reversed(nodes):
            children = [
                solved.pop(path + child.edge)
                for child in node.children.values()
                if len(path + child.edge) * self.kv_bytes_per_token <= budget_bytes
            ]
            solved[path] = {ancestor: solve(path, node, ancestor, children) for ancestor in ancestors[path]}
        frontier = solved[()][0]
        used = max(frontier, key=lambda cost: (frontier[cost][0], -cost))
        savings, checkpoints = frontier[used]
        return {"retained_flops": savings, "bytes": used, "checkpoints": checkpoints}

    @staticmethod
    def greedy_counterexample() -> dict:
        """Three disjoint branches defeat best-first retained FLOPs per byte."""
        cache = Marconi_PrefixCache()
        requests = {(1, 1): 4, (2, 2, 2): 3, (3, 3, 3, 3): 3}
        for sequence in requests:
            cache.admit(sequence)
        budget = 9
        cost = savings = 0
        ranked = sorted(requests, key=lambda seq: len(seq) * requests[seq] / (len(seq) + 1), reverse=True)
        for sequence in ranked:
            branch_bytes = len(sequence) + 1
            if cost + branch_bytes <= budget:
                cost += branch_bytes
                savings += len(sequence) * requests[sequence]
        optimum = cache.optimal_retention(budget, requests)
        return {
            "budget_bytes": budget,
            "greedy_flops": savings,
            "optimal_flops": optimum["retained_flops"],
            "optimal_bytes": optimum["bytes"],
        }


class MFlashKV_OffloadSim:
    """Model one SSD queue and HBM-resident indices, recent pages and lookahead reads."""

    tokens_per_page = 16
    page_bytes = 4096

    def __init__(
        self,
        ssd_gb_s: float = 7,
        iops: float = 1e6,
        queue_depth: int = 64,
        read_latency_us: float = 50,
        lookahead_layers: int = 2,
        *,
        index_bytes_per_page: int = 64,
    ):
        _nonnegative("ssd_gb_s", ssd_gb_s, positive=True)
        _nonnegative("iops", iops, positive=True)
        _nonnegative("read_latency_us", read_latency_us)
        _positive_int("queue_depth", queue_depth)
        _positive_int("lookahead_layers", lookahead_layers, zero=True)
        _positive_int("index_bytes_per_page", index_bytes_per_page, zero=True)
        self.ssd_gb_s = ssd_gb_s
        self.iops = iops
        self.queue_depth = queue_depth
        self.read_latency_us = read_latency_us
        self.lookahead_layers = lookahead_layers
        self.index_bytes_per_page = index_bytes_per_page

    def roofline(self, pages: int) -> dict:
        _positive_int("pages", pages, zero=True)
        bw = pages * self.page_bytes / (self.ssd_gb_s * 1e6)
        iops = 1000 * pages / self.iops
        queue = math.ceil(pages / self.queue_depth) * self.read_latency_us / 1000
        return {"bandwidth_ms": bw, "iops_ms": iops, "queue_depth_ms": queue, "service_ms": max(bw, iops, queue)}

    def simulate(
        self,
        layer_pages: Sequence[Iterable[Hashable]],
        layer_compute_ms: Sequence[float],
        hot_pages: Iterable[Hashable] = (),
        local_pages: Iterable[Hashable] = (),
        *,
        index_pages: int | None = None,
        index_ms: float = 0.0,
    ) -> dict:
        """Reuse equal physical IDs and release speculative pages at their final use."""
        if len(layer_pages) != len(layer_compute_ms):
            raise ValueError("each layer requires a compute duration")
        for duration in layer_compute_ms:
            _nonnegative("layer compute", duration)
        _nonnegative("index_ms", index_ms)
        needed = [set(pages) for pages in layer_pages]
        hot = set(hot_pages) | set(local_pages)
        if index_pages is None:
            index_pages = len(set.union(set(hot), *needed))
        _positive_int("index_pages", index_pages, zero=True)
        last_use = {page: index for index, pages in enumerate(needed) for page in pages}
        pending: dict[Hashable, float] = {}
        now = io_ready = 0.0
        reads = 0
        stalls = 0.0
        peak = len(hot)
        rows = []
        for index, pages in enumerate(needed):
            target = min(index + self.lookahead_layers, len(needed) - 1)
            # Prioritize already-needed pages over the speculative batch.
            batches = [pages]
            if target > index:
                batches.append(set.union(set(), *needed[index + 1 : target + 1]))
            for batch in batches:
                misses = batch - hot - pending.keys()
                if misses:
                    io_ready = max(now + index_ms, io_ready) + self.roofline(len(misses))["service_ms"]
                    pending.update(dict.fromkeys(misses, io_ready))
                    reads += len(misses)
            ready = max((pending[page] for page in pages - hot), default=now)
            stall = max(0.0, ready - now)
            now += stall + layer_compute_ms[index]
            stalls += stall
            peak = max(peak, len(hot) + len(pending))
            rows.append({"layer": index, "stall_ms": stall, "ssd_pages": len(pages - hot)})
            for page in pages - hot:
                if last_use[page] == index:
                    del pending[page]
        index_bytes = index_pages * self.index_bytes_per_page
        return {
            "layers": rows,
            "ssd_read_pages": reads,
            "ssd_read_bytes": reads * self.page_bytes,
            "stall_ms": stalls,
            "total_ms": now,
            "hbm_index_bytes": index_bytes,
            "peak_hbm_bytes": peak * self.page_bytes + index_bytes,
        }


@dataclass(frozen=True)
class _Slot:
    page: int
    index: int
    generation: int
    owner: object = field(repr=False)


@dataclass
class _Page:
    kind: str | None = None
    slots: dict[int, _Slot] = field(default_factory=dict)


class Jenga_HeteroAllocator:
    """Two-level LCM allocator. A page changes type only after its last slot frees."""

    def __init__(self, slot_bytes: Mapping[str, int], num_pages: int):
        _positive_int("num_pages", num_pages)
        if not slot_bytes:
            raise ValueError("slot types are required")
        for kind, size in slot_bytes.items():
            _positive_int(f"{kind} slot size", size)
        self.slot_bytes = dict(slot_bytes)
        self.page_bytes = math.lcm(*slot_bytes.values())
        self._pages = [_Page() for _ in range(num_pages)]
        self._owner = object()
        self._generation = 0
        self._unbound: set[_Slot] = set()

    @property
    def page_types(self) -> tuple[str | None, ...]:
        return tuple(page.kind for page in self._pages)

    @property
    def allocated_bytes(self) -> int:
        return sum(len(page.slots) * self.slot_bytes[page.kind] for page in self._pages if page.kind is not None)

    def allocate(self, kind: str, count: int = 1) -> tuple[_Slot, ...]:
        _positive_int("count", count, zero=True)
        per_page = self.page_bytes // self.slot_bytes[kind]
        pages = [(idx, page) for idx, page in enumerate(self._pages) if page.kind == kind]
        pages.extend((idx, page) for idx, page in enumerate(self._pages) if page.kind is None)
        if sum(per_page - len(page.slots) for _, page in pages) < count:
            raise MemoryError(f"insufficient page slots for {kind}")
        allocated: list[_Slot] = []
        for page_id, page in pages:
            if len(allocated) == count:
                break
            for index in range(per_page):
                if index in page.slots:
                    continue
                self._generation += 1
                slot = _Slot(page_id, index, self._generation, self._owner)
                page.kind = kind
                page.slots[index] = slot
                allocated.append(slot)
                if len(allocated) == count:
                    break
        self._unbound.update(allocated)
        return tuple(allocated)

    def _free(self, slots: Iterable[_Slot]) -> int:
        released_bytes = 0
        for slot in slots:
            page = self._pages[slot.page]
            assert page.kind is not None
            released_bytes += self.slot_bytes[page.kind]
            del page.slots[slot.index]
            if not page.slots:
                page.kind = None
        return released_bytes

    def release(self, slots: Iterable[_Slot]) -> int:
        slots = set(slots)
        if not slots <= self._unbound:
            raise ValueError("release needs live, unbound slots")
        self._unbound -= slots
        return self._free(slots)


class FlashStates_Allocator(Jenga_HeteroAllocator):
    """A snapshot holds a dependency set across typed pages and shares it on fork."""

    def __init__(self, slot_bytes: Mapping[str, int], num_pages: int):
        super().__init__(slot_bytes, num_pages)
        self._snapshots: dict[Hashable, frozenset[_Slot]] = {}
        self._references: Counter[_Slot] = Counter()

    def snapshot(
        self,
        name: Hashable,
        slots: Iterable[_Slot],
        parent: Hashable | None = None,
        *,
        inherit: Iterable[_Slot] | None = None,
    ) -> frozenset[_Slot]:
        """Adopt newly allocated slots and optionally retain a subset of the parent."""
        if name in self._snapshots:
            raise ValueError(f"snapshot {name!r} already exists")
        parents = self._snapshots[parent] if parent is not None else frozenset()
        inherited = parents if inherit is None else frozenset(inherit)
        if not inherited <= parents:
            raise ValueError("inherited slots must belong to parent")
        dependencies = inherited | frozenset(slots)
        if not dependencies <= self._unbound | self._references.keys():
            raise ValueError("snapshot needs live slots")
        self._unbound -= dependencies
        self._references.update(dependencies)
        self._snapshots[name] = dependencies
        return dependencies

    def fork(
        self, parent: Hashable, child: Hashable, slots: Iterable[_Slot] = (), *, inherit: Iterable[_Slot] | None = None
    ) -> frozenset[_Slot]:
        return self.snapshot(child, slots, parent, inherit=inherit)

    def releasable_bytes(self, name: Hashable) -> int:
        total = 0
        for slot in self._snapshots[name]:
            if self._references[slot] == 1:
                kind = self._pages[slot.page].kind
                assert kind is not None
                total += self.slot_bytes[kind]
        return total

    def evict(self, name: Hashable) -> int:
        released = []
        for slot in self._snapshots.pop(name):
            self._references[slot] -= 1
            if self._references[slot] == 0:
                del self._references[slot]
                released.append(slot)
        return self._free(released)


@dataclass(frozen=True)
class _QuantizedKV:
    shape: tuple[int, ...]
    base: bytes
    signs: bytes
    scales: bytes

    @property
    def nbytes(self) -> int:
        return len(self.base) + len(self.signs) + len(self.scales)


class TurboQuantPhysicalKV:
    """Packed TurboQuant_prod reference with Gaussian Lloyd-Max base and QJL signs.

    Shared rotation, codebook and projection are model-level metadata. Each key
    vector owns separately byte-aligned base codes and residual signs plus two
    little-endian IEEE FP32 norms. QJL is unbiased over the random projection.
    """

    def __init__(self, dim: int, bits: int = 4, seed: int = 0):
        _positive_int("dim", dim)
        if not isinstance(bits, int) or isinstance(bits, bool) or not 1 <= bits <= 8:
            raise ValueError("bits must be an integer in [1, 8]")
        self.dim = dim
        self.bits = bits
        rng = np.random.default_rng(seed)
        orthogonal, triangular = np.linalg.qr(rng.standard_normal((dim, dim)))
        self._rotation = orthogonal * np.sign(np.diag(triangular))
        self._projection = rng.standard_normal((dim, dim))
        self._centroids = self._codebook(1 << (bits - 1)) / math.sqrt(dim)

    @staticmethod
    @lru_cache(maxsize=8)
    def _codebook(levels: int) -> np.ndarray:
        normal = NormalDist()
        centroids = np.array([normal.inv_cdf((i + 0.5) / levels) for i in range(levels)])
        for _ in range(80):
            boundaries = np.r_[-np.inf, (centroids[:-1] + centroids[1:]) / 2, np.inf]
            density = np.exp(-(boundaries**2) / 2) / math.sqrt(2 * math.pi)
            masses = np.diff([normal.cdf(float(boundary)) for boundary in boundaries])
            centroids = (density[:-1] - density[1:]) / masses
        return centroids

    @property
    def bytes_per_vector(self) -> int:
        return math.ceil(self.dim * (self.bits - 1) / 8) + math.ceil(self.dim / 8) + 8

    @staticmethod
    def _pack(values: np.ndarray, bits: int) -> bytes:
        if bits == 0:
            return b""
        shifts = np.arange(bits, dtype=np.uint8)
        bit_rows = ((values[..., None] >> shifts) & 1).reshape(len(values), values.shape[1] * bits)
        return bytes(np.packbits(bit_rows, axis=1, bitorder="little").tobytes())

    @staticmethod
    def _unpack(data: bytes, rows: int, width: int, bits: int) -> np.ndarray:
        if bits == 0:
            if data:
                raise ValueError("a one-bit key cannot contain base codes")
            return np.zeros((rows, width), dtype=np.intp)
        encoded = np.frombuffer(data, dtype=np.uint8).reshape(rows, math.ceil(width * bits / 8))
        flat = np.unpackbits(encoded, axis=1, count=width * bits, bitorder="little")
        return np.sum(flat.reshape(rows, width, bits) << np.arange(bits), axis=-1)

    def pack(self, keys: Tensor | np.ndarray) -> _QuantizedKV:
        array = np.asarray(keys.detach().double().cpu() if isinstance(keys, Tensor) else keys, dtype=np.float64)
        if array.ndim < 1 or array.shape[-1] != self.dim or not np.isfinite(array).all():
            raise ValueError("keys must be finite with the configured final dimension")
        rotated = array.reshape(-1, self.dim) @ self._rotation
        norms = np.linalg.norm(rotated, axis=-1)
        unit = rotated / np.where(norms > 0, norms, 1)[:, None]
        boundaries = (self._centroids[:-1] + self._centroids[1:]) / 2
        indices = np.searchsorted(boundaries, unit).astype(np.uint8)
        stored_norms = norms.astype("<f4")
        if not np.isfinite(stored_norms).all():
            raise ValueError("vector norms must fit the FP32 metadata")
        residual = rotated - stored_norms[:, None] * self._centroids[indices]
        residual_norms = np.linalg.norm(residual, axis=-1)
        signs = ((residual @ self._projection.T) >= 0).astype(np.uint8)
        scales = np.column_stack((stored_norms, residual_norms)).astype("<f4")
        if not np.isfinite(scales).all():
            raise ValueError("vector norms must fit the FP32 metadata")
        return _QuantizedKV(array.shape, self._pack(indices, self.bits - 1), self._pack(signs, 1), scales.tobytes())

    def _coordinates(self, packet: _QuantizedKV) -> tuple[np.ndarray, np.ndarray]:
        if packet.shape[-1] != self.dim:
            raise ValueError("packet dimension differs from codec dimension")
        rows = math.prod(packet.shape[:-1])
        scalars = np.frombuffer(packet.scales, dtype="<f4").reshape(rows, 2)
        indices = self._unpack(packet.base, rows, self.dim, self.bits - 1)
        signs = 2.0 * self._unpack(packet.signs, rows, self.dim, 1) - 1.0
        base = scalars[:, :1] * self._centroids[indices]
        correction = signs * scalars[:, 1:] * (math.sqrt(math.pi / 2) / self.dim)
        return base, correction

    def unpack(self, packet: _QuantizedKV, *, qjl: bool = True) -> Tensor:
        """Reconstruct vectors used by the dot-product estimator, with optional base only."""
        base, correction = self._coordinates(packet)
        rotated = base + correction @ self._projection if qjl else base
        return torch.from_numpy((rotated @ self._rotation.T).reshape(packet.shape))

    def inner_product(self, query: Tensor | np.ndarray, packet: _QuantizedKV) -> Tensor:
        """Score all stored vectors against each query in the leading query batch."""
        query = torch.as_tensor(query, dtype=torch.float64, device="cpu")
        if query.ndim < 1 or query.shape[-1] != self.dim or not torch.isfinite(query).all():
            raise ValueError("queries must be finite with the configured final dimension")
        base, correction = self._coordinates(packet)
        rotated = query @ torch.from_numpy(self._rotation)
        score = rotated @ torch.from_numpy(base.T)
        score += (rotated @ torch.from_numpy(self._projection.T)) @ torch.from_numpy(correction.T)
        return score.reshape(query.shape[:-1] + packet.shape[:-1])


class CrossModelKVTransfer:
    """Fit ridge maps for unrotated K and V, then re-rotate mapped K for the target."""

    def __init__(self, ridge: float = 1e-6):
        _nonnegative("ridge", ridge)
        self.ridge = ridge
        self._maps: tuple[Tensor, Tensor] | None = None

    @staticmethod
    def _rotate(keys: Tensor, positions: Tensor, base: float, direction: int) -> Tensor:
        """Use TinyArch Lab's adjacent coordinate pairing on [tokens, ..., head_dim]."""
        length, width = keys.shape[0], keys.shape[-1]
        if keys.ndim < 2 or width % 2 or positions.shape != (length,):
            raise ValueError("RoPE expects [tokens, ..., even head_dim] and [tokens] positions")
        frequency = base ** (-torch.arange(0, width, 2, dtype=keys.dtype, device=keys.device) / width)
        angles = direction * positions.to(keys).unsqueeze(-1) * frequency
        angles = angles.reshape(length, *([1] * (keys.ndim - 2)), width // 2)
        even, odd = keys[..., ::2], keys[..., 1::2]
        cos, sin = angles.cos(), angles.sin()
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def _fit_map(self, source: Tensor, target: Tensor) -> Tensor:
        inputs = source.flatten(1)
        outputs = target.flatten(1)
        if self.ridge == 0:
            return torch.linalg.lstsq(inputs, outputs).solution
        gram = inputs.T @ inputs
        identity = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
        ridge = self.ridge * gram.diagonal().max().clamp_min(1.0)
        return torch.linalg.solve(gram + ridge * identity, inputs.T @ outputs)

    def fit(
        self,
        source_k: Tensor,
        source_v: Tensor,
        target_k: Tensor,
        target_v: Tensor,
        positions: Tensor,
        *,
        target_positions: Tensor | None = None,
        source_base: float = 10_000,
        target_base: float = 10_000,
    ) -> CrossModelKVTransfer:
        _nonnegative("source_base", source_base, positive=True)
        _nonnegative("target_base", target_base, positive=True)
        if (
            source_k.ndim < 2
            or source_v.ndim < 2
            or target_k.ndim < 2
            or target_v.ndim < 2
            or not source_k.shape[0]
            or any(x.shape[0] != source_k.shape[0] for x in (source_v, target_k, target_v))
        ):
            raise ValueError("fit requires aligned nonempty K/V calibration tokens")
        source = self._rotate(source_k.double(), positions, source_base, -1)
        target = self._rotate(
            target_k.double(), positions if target_positions is None else target_positions, target_base, -1
        )
        self._maps = (self._fit_map(source, target), self._fit_map(source_v.double(), target_v.double()))
        self._source_shapes = (source_k.shape[1:], source_v.shape[1:])
        self._target_shapes = (target_k.shape[1:], target_v.shape[1:])
        self._bases = source_base, target_base
        return self

    def transfer(
        self, source_k: Tensor, source_v: Tensor, positions: Tensor, *, target_positions: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        if self._maps is None:
            raise ValueError("fit the K/V maps before transfer")
        if (source_k.shape[1:], source_v.shape[1:]) != self._source_shapes or source_k.shape[0] != source_v.shape[0]:
            raise ValueError("source K/V shapes must match calibration")
        source_base, target_base = self._bases
        keys = self._rotate(source_k.double(), positions, source_base, -1)
        keys = (keys.flatten(1) @ self._maps[0]).reshape(-1, *self._target_shapes[0])
        values = (source_v.double().flatten(1) @ self._maps[1]).reshape(-1, *self._target_shapes[1])
        target_positions = positions if target_positions is None else target_positions
        return self._rotate(keys, target_positions, target_base, 1).to(source_k), values.to(source_v)


class AgentElasticPD_Simulator:
    """Event-driven P/D worker model with explicit tool and inter-turn waits."""

    def __init__(
        self,
        workers: int = 4,
        prefill_workers: int = 2,
        prefill_tokens_s: float = 1000,
        decode_tokens_s: float = 250,
        migration_ms: float = 10,
        horizon_ms: float = 1000,
    ):
        _positive_int("workers", workers)
        _positive_int("prefill_workers", prefill_workers)
        if prefill_workers >= workers:
            raise ValueError("both P and D need at least one worker")
        for name, value in (
            ("prefill rate", prefill_tokens_s),
            ("decode rate", decode_tokens_s),
            ("horizon", horizon_ms),
        ):
            _nonnegative(name, value, positive=True)
        _nonnegative("migration_ms", migration_ms)
        self.workers = workers
        self.prefill_workers = prefill_workers
        self.rates = (prefill_tokens_s, decode_tokens_s)
        self.migration_ms = migration_ms
        self.horizon_ms = horizon_ms

    def simulate(self, sessions: Sequence[Sequence[Sequence[float]]], *, elastic: bool = True) -> dict:
        """Each session contains turns (prefill tokens, decode tokens, tool ms, think ms)."""
        timeline: list[list[tuple[int, float, float]]] = []
        pending: list[tuple[float, int, int]] = []
        for session, turns in enumerate(sessions):
            phases: list[tuple[int, float, float]] = []
            for turn in turns:
                if len(turn) not in (3, 4):
                    raise ValueError("expected (prefill, decode, tool wait[, think wait])")
                for tokens in turn[:2]:
                    _positive_int("token count", tokens, zero=True)
                for wait in turn[2:]:
                    _nonnegative("wait", wait)
                phases.extend(
                    ((0, 1000 * turn[0] / self.rates[0], 0), (1, 1000 * turn[1] / self.rates[1], sum(turn[2:])))
                )
            if phases:
                pending.append((0.0, session, 0))
            timeline.append(phases)
        roles = [0] * self.prefill_workers + [1] * (self.workers - self.prefill_workers)
        available = [0.0] * self.workers
        completed = [0.0] * len(sessions)
        migrations = []
        clock = 0.0
        while pending:
            ready = [item for item in pending if item[0] <= clock]
            if not ready:
                clock = min(item[0] for item in pending)
                continue
            workloads = [0.0, 0.0]
            for at, session, stage in pending:
                predicted = max(at, clock)
                for role, work, pause in timeline[session][stage:]:
                    if predicted > clock + self.horizon_ms:
                        break
                    workloads[role] += work
                    predicted += work + pause
            if elastic:
                current = roles.count(0)

                def time_to_drain(split: int, loads: list[float] = workloads) -> float:
                    return float(max(loads[0] / split, loads[1] / (self.workers - split)))

                alternatives = []
                for worker, role in enumerate(roles):
                    split = current + (1 if role == 1 else -1)
                    if available[worker] <= clock and 0 < split < self.workers:
                        benefit = time_to_drain(current) - time_to_drain(split)
                        alternatives.append((benefit, worker, role))
                if alternatives:
                    benefit, worker, role = max(alternatives)
                    if min(benefit, self.horizon_ms) > self.migration_ms:
                        roles[worker] = 1 - role
                        available[worker] = clock + self.migration_ms
                        migrations.append(
                            {
                                "time_ms": clock,
                                "from": "P" if role == 0 else "D",
                                "to": "D" if role == 0 else "P",
                                "benefit_ms": benefit,
                            }
                        )
            for item in sorted(ready):
                at, session, stage = item
                role, work, pause = timeline[session][stage]
                worker = min(
                    (worker for worker, assigned in enumerate(roles) if assigned == role), key=available.__getitem__
                )
                if available[worker] > clock:
                    continue
                available[worker] = finish = clock + work
                pending.remove(item)
                if stage + 1 < len(timeline[session]):
                    pending.append((finish + pause, session, stage + 1))
                else:
                    completed[session] = finish
            future = [at for at, _, _ in pending if at > clock]
            future.extend(value for value in available if value > clock)
            if pending and not any(
                at <= clock
                and any(
                    assigned == timeline[session][stage][0] and available[worker] <= clock
                    for worker, assigned in enumerate(roles)
                )
                for at, session, stage in pending
            ):
                clock = min(future)
        return {
            "latency_ms": tuple(completed),
            "makespan_ms": max(completed, default=0.0),
            "migrations": migrations,
            "migration_ms": len(migrations) * self.migration_ms,
        }


class ForgeV2_Scheduler:
    """Bounded FIFO rollout lag and checkpoint-delta teacher switches."""

    def __init__(
        self,
        max_policy_lag: int = 2,
        checkpoint_bytes: int = 1024,
        checkpoint_gb_s: float = 1,
        *,
        delta_fraction: float = 0.05,
        score_ms: float = 1,
        decompression_ms: float = 0,
        batch_size: int = 1,
    ):
        _positive_int("max_policy_lag", max_policy_lag, zero=True)
        _positive_int("checkpoint_bytes", checkpoint_bytes)
        _positive_int("batch_size", batch_size)
        _nonnegative("checkpoint_gb_s", checkpoint_gb_s, positive=True)
        _nonnegative("score_ms", score_ms)
        _nonnegative("decompression_ms", decompression_ms)
        if not 0 < delta_fraction <= 1:
            raise ValueError("delta_fraction must be in (0, 1]")
        self.max_policy_lag = max_policy_lag
        self.checkpoint_bytes = checkpoint_bytes
        self.delta_bytes = math.ceil(checkpoint_bytes * delta_fraction)
        self.bytes_per_ms = checkpoint_gb_s * 1e6
        self.score_ms = score_ms
        self.decompression_ms = decompression_ms
        self.batch_size = batch_size

    def simulate(
        self,
        rollouts: Sequence[tuple[int, Hashable, float]],
        *,
        initial_policy: int = 0,
        initial_teacher: Hashable | None = None,
    ) -> dict:
        """Score FIFO rollouts and charge full switch time on the scoring worker.

        The ready same-teacher run determines whether the switch amortizes or
        happens because the head of the batch blocks on that teacher.
        """
        _positive_int("initial_policy", initial_policy, zero=True)
        for version, _, ready in rollouts:
            _positive_int("policy version", version, zero=True)
            _nonnegative("rollout ready time", ready)
        policy = initial_policy
        teacher = initial_teacher
        clock = 0.0
        scored = transfers = 0
        lags = []
        switches = []
        stale = []
        for index, (version, required, ready) in enumerate(rollouts):
            clock = max(clock, ready)
            if version > policy:
                raise ValueError("rollout references an unpublished policy")
            lag = policy - version
            if lag > self.max_policy_lag:
                stale.append(index)
                continue
            if teacher != required:
                incoming = self.checkpoint_bytes if teacher is None else self.delta_bytes
                cost = incoming / self.bytes_per_ms
                if teacher is not None:
                    cost += self.decompression_ms
                consecutive = 0
                projected_policy = policy
                for later_version, wanted, available in rollouts[index:]:
                    if available > clock or later_version > projected_policy:
                        break
                    if projected_policy - later_version > self.max_policy_lag:
                        continue
                    if wanted != required:
                        break
                    consecutive += 1
                    if (scored + consecutive) % self.batch_size == 0:
                        projected_policy += 1
                switches.append(
                    {
                        "teacher": required,
                        "time_ms": clock,
                        "mode": "amortized" if consecutive * self.score_ms >= cost else "blocking",
                        "bytes": incoming,
                        "switch_ms": cost,
                        "ready_run_score_ms": consecutive * self.score_ms,
                    }
                )
                transfers += incoming
                clock += cost
                teacher = required
            clock += self.score_ms
            lags.append(lag)
            scored += 1
            if scored % self.batch_size == 0:
                policy += 1
        return {
            "scored": scored,
            "stale_indices": tuple(stale),
            "policy_lags": tuple(lags),
            "policy_version": policy,
            "checkpoint_bytes": transfers,
            "teacher_switches": switches,
            "total_ms": clock,
        }


class VarlenMoE_LoadBalancer:
    """Assign whole documents from bounded windows using causal work and EP cost."""

    def __init__(self, world_size: int, window_size: int, *, attention_weight: float = 1, expert_weight: float = 1):
        _positive_int("world_size", world_size)
        _positive_int("window_size", window_size)
        _nonnegative("attention_weight", attention_weight)
        _nonnegative("expert_weight", expert_weight)
        self.world_size = world_size
        self.window_size = window_size
        self.attention_weight = attention_weight
        self.expert_weight = expert_weight

    def _costs(self, lengths: Sequence[int], expert_costs: Sequence[float] | None) -> list[float]:
        expert_costs = lengths if expert_costs is None else expert_costs
        if len(lengths) != len(expert_costs):
            raise ValueError("each document needs an expert cost")
        costs = []
        for length, expert in zip(lengths, expert_costs):
            _positive_int("document length", length)
            _nonnegative("expert cost", expert)
            costs.append(self.attention_weight * length * (length + 1) / 2 + self.expert_weight * expert)
        return costs

    def _result(self, assignments: Iterable[int], costs: Sequence[float]) -> dict:
        assignments = tuple(assignments)
        ranks: list[list[int]] = [[] for _ in range(self.world_size)]
        rank_costs = [0.0] * self.world_size
        for index, (rank, cost) in enumerate(zip(assignments, costs)):
            ranks[rank].append(index)
            rank_costs[rank] += cost
        return {
            "assignments": assignments,
            "ranks": tuple(map(tuple, ranks)),
            "rank_costs": tuple(rank_costs),
            "makespan": max(rank_costs),
        }

    def assign(self, lengths: Sequence[int], expert_costs: Sequence[float] | None = None) -> dict:
        costs = self._costs(lengths, expert_costs)
        assignments = [0] * len(costs)
        loads = [0.0] * self.world_size
        for start in range(0, len(costs), self.window_size):
            window = range(start, min(start + self.window_size, len(costs)))
            for document in sorted(window, key=lambda doc: -costs[doc]):
                rank = min(range(self.world_size), key=lambda idx: (loads[idx], idx))
                assignments[document] = rank
                loads[rank] += costs[document]
        return self._result(assignments, costs)

    def oracle(self, lengths: Sequence[int], expert_costs: Sequence[float] | None = None) -> dict:
        """Unrestricted exhaustive makespan oracle, limited to one million assignments."""
        costs = self._costs(lengths, expert_costs)
        if self.world_size ** len(costs) > 1_000_000:
            raise ValueError("oracle is restricted to tiny instances")
        return min(
            (self._result(ranks, costs) for ranks in product(range(self.world_size), repeat=len(costs))),
            key=lambda row: row["makespan"],
        )

    @staticmethod
    def pack(lengths: Sequence[int], loss_weights: Sequence[Sequence[float]] | None = None) -> dict:
        """Preserve raw weights and mask cross-document next-token targets."""
        if loss_weights is not None and len(loss_weights) != len(lengths):
            raise ValueError("each packed document needs a weight vector")
        documents: list[int] = []
        positions: list[int] = []
        weights: list[float] = []
        token_weights: list[float] = []
        for doc, length in enumerate(lengths):
            _positive_int("document length", length)
            row = [1.0] * length if loss_weights is None else list(loss_weights[doc])
            if len(row) != length or any(weight < 0 or not math.isfinite(weight) for weight in row):
                raise ValueError("loss weights must be finite, nonnegative, and token-aligned")
            token_weights.extend(row)
            row[-1] = 0.0
            documents.extend([doc] * length)
            positions.extend(range(length))
            weights.extend(row)
        document_ids = torch.tensor(documents, dtype=torch.long)
        position_ids = torch.tensor(positions, dtype=torch.long)
        causal_mask = (document_ids[:, None] == document_ids[None, :]) & (
            position_ids[:, None] >= position_ids[None, :]
        )
        return {
            "document_ids": document_ids,
            "position_ids": position_ids,
            "causal_mask": causal_mask,
            "loss_weights": torch.tensor(weights, dtype=torch.float64),
            "token_weights": torch.tensor(token_weights, dtype=torch.float64),
        }


class PDMux_And_ShiftParallelism:
    """Compare separated P/D with decode-priority multiplexing and sharded decode."""

    @staticmethod
    def simulate(
        prefill_ms: Sequence[float],
        decode_ms: Sequence[float],
        *,
        prefill_quantum_ms: float,
        decode_shards: int = 1,
        context_fraction: float = 0.5,
        shift_ms: float = 0,
        collective_ms: float = 0,
    ) -> dict:
        """Pair arrivals by step. Charge shard transition once per decode burst."""
        if len(prefill_ms) != len(decode_ms):
            raise ValueError("one prefill and decode duration per scheduling step")
        _nonnegative("prefill_quantum_ms", prefill_quantum_ms, positive=True)
        _positive_int("decode_shards", decode_shards)
        _nonnegative("shift_ms", shift_ms)
        _nonnegative("collective_ms", collective_ms)
        if not 0 <= context_fraction <= 1:
            raise ValueError("context fraction must be in [0, 1]")
        backlog = 0.0
        colocated = 0.0
        switched = 0.0
        was_decoding = False
        rows = []
        for p_ms, d_ms in zip(prefill_ms, decode_ms):
            _nonnegative("prefill duration", p_ms)
            _nonnegative("decode duration", d_ms)
            backlog += p_ms
            concurrent = min(prefill_quantum_ms, backlog)
            backlog -= concurrent
            shifting = d_ms > 0 and decode_shards > 1
            d_shifted = d_ms
            transition = 0.0
            if shifting:
                d_shifted = d_ms * (1 - context_fraction + context_fraction / decode_shards) + collective_ms
                transition = shift_ms if not was_decoding else 0.0
            if was_decoding and not shifting:
                transition = shift_ms
            was_decoding = shifting
            colocated += max(concurrent, d_ms)
            switched += transition + max(concurrent, d_shifted)
            rows.append(
                {
                    "prefill_ms": concurrent,
                    "decode_ms": d_ms,
                    "shifted_decode_ms": d_shifted,
                    "prefill_backlog_ms": backlog,
                    "transition_ms": transition,
                }
            )
        if was_decoding and backlog:
            switched += shift_ms
        return {
            "separated_ms": max(sum(prefill_ms), sum(decode_ms)),
            "pdmux_ms": colocated + backlog,
            "shift_ms": switched + backlog,
            "steps": rows,
        }


class LASP2_HybridCP_Compose:
    """Compose token/chunk state maps in dependency order for linear attention and GDN."""

    @staticmethod
    def compose(later: tuple[Tensor, Tensor], earlier: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        matrix_after, bias_after = later
        matrix_before, bias_before = earlier
        return matrix_after @ matrix_before, matrix_after @ bias_before + bias_after

    @staticmethod
    def _inputs(
        keys: Tensor,
        values: Tensor,
        mode: str,
        queries: Tensor | None,
        decay: Tensor | float | None,
        beta: Tensor | float | None,
        initial_state: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if keys.ndim != 2 or values.ndim != 2 or keys.shape[0] != values.shape[0] or mode not in {"linear", "gdn"}:
            raise ValueError("expected keys [T,K], values [T,V], and a linear or gdn mode")
        queries = keys if queries is None else queries
        shape = (keys.shape[1], values.shape[1])
        state = keys.new_zeros(shape) if initial_state is None else initial_state
        if queries.shape != keys.shape or state.shape != shape:
            raise ValueError("query and initial state shapes must match K/V")
        decay_t = torch.as_tensor(1 if decay is None else decay, device=keys.device, dtype=keys.dtype)
        beta_t = torch.as_tensor(1 if beta is None else beta, device=keys.device, dtype=keys.dtype)
        return queries, decay_t.broadcast_to((len(keys),)), beta_t.broadcast_to((len(keys),)), state

    @classmethod
    def serial(
        cls,
        keys: Tensor,
        values: Tensor,
        *,
        mode: str = "linear",
        queries: Tensor | None = None,
        decay: Tensor | float | None = None,
        beta: Tensor | float | None = None,
        initial_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        queries_t, decay_t, beta_t, state_t = cls._inputs(keys, values, mode, queries, decay, beta, initial_state)
        outputs = []
        for key, value, query, factor, rate in zip(keys, values, queries_t, decay_t, beta_t):
            state_t = factor * state_t
            update = value if mode == "linear" else rate * (value - key @ state_t)
            state_t = state_t + torch.outer(key, update)
            outputs.append(query @ state_t)
        return (torch.stack(outputs) if outputs else values[:0]), state_t

    @classmethod
    def run(
        cls,
        keys: Tensor,
        values: Tensor,
        *,
        chunk_size: int = 4,
        mode: str = "linear",
        queries: Tensor | None = None,
        decay: Tensor | float | None = None,
        beta: Tensor | float | None = None,
        initial_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        _positive_int("chunk_size", chunk_size)
        queries_t, decay_t, beta_t, state_t = cls._inputs(keys, values, mode, queries, decay, beta, initial_state)
        identity = torch.eye(keys.shape[1], dtype=keys.dtype, device=keys.device)
        empty = torch.zeros_like(state_t)
        chunks = []
        prefixes = []
        for start in range(0, len(keys), chunk_size):
            prefix = identity, empty
            local = []
            stop = min(start + chunk_size, len(keys))
            for key, value, factor, rate in zip(
                keys[start:stop], values[start:stop], decay_t[start:stop], beta_t[start:stop]
            ):
                matrix = identity if mode == "linear" else identity - rate * torch.outer(key, key)
                bias = torch.outer(key, value if mode == "linear" else rate * value)
                prefix = cls.compose((factor * matrix, bias), prefix)
                local.append(prefix)
            chunks.append(local)
            prefixes.append(prefix)
        outputs = []
        global_prefix = identity, empty
        for start, (local, summary) in enumerate(zip(chunks, prefixes)):
            chunk_initial = global_prefix[0] @ state_t + global_prefix[1]
            for offset, (matrix, bias) in enumerate(local):
                outputs.append(queries_t[start * chunk_size + offset] @ (matrix @ chunk_initial + bias))
            global_prefix = cls.compose(summary, global_prefix)
        return ((torch.stack(outputs) if outputs else values[:0]), global_prefix[0] @ state_t + global_prefix[1])


class EP_FSDP_ContentionModel:
    """Model simultaneous EP and FSDP transfers sharing a bandwidth bottleneck."""

    @staticmethod
    def simulate(
        ep_bytes: float,
        fsdp_bytes: float,
        shared_gb_s: float,
        *,
        ep_gb_s: float | None = None,
        fsdp_gb_s: float | None = None,
        fsdp_overlap_ms: float = 0,
    ) -> dict:
        """Use a fair fluid allocation capped by each operation's solo link rate."""
        _nonnegative("EP bytes", ep_bytes)
        _nonnegative("FSDP bytes", fsdp_bytes)
        _nonnegative("shared bandwidth", shared_gb_s, positive=True)
        _nonnegative("FSDP overlap", fsdp_overlap_ms)
        ep_gb_s = shared_gb_s if ep_gb_s is None else ep_gb_s
        fsdp_gb_s = shared_gb_s if fsdp_gb_s is None else fsdp_gb_s
        _nonnegative("EP bandwidth", ep_gb_s, positive=True)
        _nonnegative("FSDP bandwidth", fsdp_gb_s, positive=True)
        shared = shared_gb_s * 1e6
        ep = min(ep_gb_s * 1e6, shared)
        fsdp = min(fsdp_gb_s * 1e6, shared)
        a, b = ep_bytes / ep, fsdp_bytes / fsdp
        overlap = 0.0
        if ep_bytes and fsdp_bytes:
            first = min(ep, max(shared / 2, shared - fsdp))
            second = min(fsdp, shared - first)
            overlap = min(ep_bytes / first, fsdp_bytes / second)
            ep_finish = overlap + max(0.0, ep_bytes - first * overlap) / ep
            fsdp_finish = overlap + max(0.0, fsdp_bytes - second * overlap) / fsdp
        else:
            ep_finish, fsdp_finish = a, b
        return {
            "ep_ms": ep_finish,
            "fsdp_ms": fsdp_finish,
            "concurrent_ms": max(ep_finish, fsdp_finish),
            "uncontended_ms": max(a, b),
            "serialized_ms": a + b,
            "overlap_ms": overlap,
            "exposed_ms": max(ep_finish, fsdp_finish - fsdp_overlap_ms),
        }


class MiniCPM5_ExpertPrefetchCache:
    """Bounded LRU expert cache with transfer/compute overlap and prediction errors."""

    def __init__(self, capacity: int, load_ms: float, lookahead: int = 1):
        _positive_int("capacity", capacity)
        _positive_int("lookahead", lookahead, zero=True)
        _nonnegative("load_ms", load_ms)
        self.capacity = capacity
        self.load_ms = load_ms
        self.lookahead = lookahead

    def simulate(
        self,
        routes: Sequence[Iterable[Hashable]],
        compute_ms: Sequence[float],
        *,
        predicted: Sequence[Iterable[Hashable]] | None = None,
    ) -> dict:
        if len(routes) != len(compute_ms) or (predicted is not None and len(predicted) != len(routes)):
            raise ValueError("routes, predictions and compute durations must align")
        normalized_routes: list[tuple[Hashable, ...]] = [tuple(dict.fromkeys(route)) for route in routes]
        predictions = normalized_routes if predicted is None else [tuple(dict.fromkeys(route)) for route in predicted]
        cache: OrderedDict[Hashable, tuple[float, bool]] = OrderedDict()
        no_victim = object()
        now = dma_ready = stalls = 0.0
        hits = reads = prefetched = useful = 0

        def load(expert: Hashable, speculative: bool, pinned: set[Hashable]) -> bool:
            nonlocal reads, prefetched, dma_ready
            if len(cache) == self.capacity:
                victim = next((key for key in cache if key not in pinned), no_victim)
                if victim is no_victim:
                    return False
                del cache[victim]
            dma_ready = max(now, dma_ready) + self.load_ms
            cache[expert] = (dma_ready, speculative)
            reads += 1
            prefetched += speculative
            return True

        for index, (route, duration) in enumerate(zip(normalized_routes, compute_ms)):
            _nonnegative("compute duration", duration)
            if len(route) > self.capacity:
                raise ValueError("step requires more experts than the cache can hold")
            active = set(route)
            ready = now
            for expert in route:
                was_resident = expert in cache
                if not was_resident:
                    load(expert, False, active)
                completion, speculative = cache[expert]
                useful += speculative
                hits += was_resident and completion <= now
                ready = max(ready, completion)
                cache[expert] = (completion, False)
                cache.move_to_end(expert)
            stalls += ready - now
            now = ready
            seen: set[Hashable] = set()
            for later in predictions[index + 1 : index + self.lookahead + 1]:
                for expert in later:
                    if expert not in seen and expert not in cache:
                        load(expert, True, active | seen)
                    seen.add(expert)
            now += duration
        return {
            "hits": hits,
            "reads": reads,
            "prefetch_reads": prefetched,
            "useful_prefetch_reads": useful,
            "stall_ms": stalls,
            "total_ms": now,
        }


class DifferentialKernelOracle:
    """Compare CPU outputs, gradients and input-state mutation without aliasing traces."""

    @staticmethod
    def compare(
        reference: Callable,
        candidate: Callable,
        inputs: Sequence[Tensor],
        state: Tensor | None = None,
        *,
        atol: float = 1e-5,
        rtol: float = 1e-5,
        token_axis: int = -2,
    ) -> dict:
        _nonnegative("atol", atol)
        _nonnegative("rtol", rtol)
        probe_count = 3

        def evaluate(kernel: Callable) -> tuple:
            originals = tuple(inputs) + (() if state is None else (state,))
            variables = tuple(
                tensor.detach().cpu().clone().requires_grad_(tensor.is_floating_point()) for tensor in originals
            )
            arguments = tuple(variable.clone() for variable in variables)
            saved_args = tuple(value.detach().clone() for value in arguments)
            versions = tuple(value._version for value in arguments)
            output = kernel(*arguments)
            outputs = (output,) if isinstance(output, Tensor) else tuple(output)
            changed = tuple(
                value._version != version or not _exact_tensor(value, saved)
                for value, saved, version in zip(arguments, saved_args, versions)
            )
            used = [variable for variable in variables if variable.requires_grad]
            tracked = tuple(result for result in outputs if result.requires_grad)
            gradients = (None,) * (probe_count * len(used))
            gradient_failure = False
            if tracked and used:
                generator = torch.Generator(device="cpu").manual_seed(0)
                try:
                    probes = []
                    for index in range(probe_count):
                        cotangents = tuple(
                            torch.randn(result.shape, generator=generator, dtype=torch.float64, device="cpu")
                            for result in outputs
                        )
                        probes.extend(
                            torch.autograd.grad(
                                tracked,
                                used,
                                grad_outputs=[
                                    v.to(result) for v, result in zip(cotangents, outputs) if result.requires_grad
                                ],
                                allow_unused=True,
                                retain_graph=index + 1 < probe_count,
                            )
                        )
                    gradients = tuple(probes)
                except RuntimeError as error:
                    if not any(changed) or "modified by an inplace operation" not in str(error):
                        raise
                    gradient_failure = True
            return (
                tuple(result.detach() for result in outputs),
                gradients,
                changed,
                tuple(value.detach() for value in arguments),
                tuple(result.requires_grad for result in outputs),
                gradient_failure,
            )

        def metrics(expected: Tensor, actual: Tensor) -> tuple[bool, float]:
            if expected.shape != actual.shape or expected.dtype != actual.dtype:
                return False, math.inf
            if not expected.numel():
                return True, 0.0
            if not torch.isfinite(expected).all() or not torch.isfinite(actual).all():
                return False, math.inf
            return torch.allclose(expected, actual, atol=atol, rtol=rtol), float(
                (expected.double() - actual.double()).abs().max()
            )

        expected, expected_grads, expected_mutations, expected_inputs, expected_tracking, failed = evaluate(reference)
        if failed:
            raise ValueError("reference mutation invalidates its backward pass")
        actual, actual_grads, actual_mutations, actual_inputs, actual_tracking, gradient_failure = evaluate(candidate)
        output_metrics = [metrics(x, y) for x, y in zip(expected, actual)]
        if len(expected) != len(actual):
            output_metrics.append((False, math.inf))
        detached = any(x is not None and y is None for x, y in zip(expected_grads, actual_grads))
        detached |= any(x and not y for x, y in zip(expected_tracking, actual_tracking))
        gradient_metrics = [
            (x is None and y is None, 0.0 if x is None and y is None else math.inf)
            if x is None or y is None
            else metrics(x, y)
            for x, y in zip(expected_grads, actual_grads)
        ]
        drift = False
        if expected and actual:
            wanted, observed = expected[0], actual[0]
            if (
                wanted.ndim == observed.ndim
                and -wanted.ndim <= token_axis < wanted.ndim
                and min(wanted.shape[token_axis], observed.shape[token_axis]) > 0
                and not output_metrics[0][0]
            ):
                axis = token_axis % wanted.ndim
                size = min(wanted.shape[axis], observed.shape[axis])
                if wanted.shape == observed.shape and size > 1:
                    first = wanted.narrow(axis, 0, size - 1)
                    second = wanted.narrow(axis, 1, size - 1)
                    drift = not metrics(first, second)[0] and (
                        metrics(first, observed.narrow(axis, 1, size - 1))[0]
                        or metrics(second, observed.narrow(axis, 0, size - 1))[0]
                    )
                elif abs(wanted.shape[axis] - observed.shape[axis]) == 1:
                    short, long = sorted((wanted, observed), key=lambda value: value.shape[axis])
                    drift = any(metrics(short, long.narrow(axis, offset, size))[0] for offset in (0, 1))
        mutations = tuple(
            index
            for index, (before, after, wanted, observed) in enumerate(
                zip(expected_mutations, actual_mutations, expected_inputs, actual_inputs)
            )
            if before != after or (before and not _exact_tensor(wanted, observed))
        )
        mutated_state = state is not None and len(inputs) in mutations
        return {
            "passed": all(ok for ok, _ in output_metrics + gradient_metrics)
            and not (mutations or detached or gradient_failure),
            "output_max_abs_diff": max((diff for _, diff in output_metrics), default=0.0),
            "gradient_max_abs_diff": max((diff for _, diff in gradient_metrics), default=0.0),
            "detached_gradient": detached,
            "mutated_state": mutated_state,
            "mutated_inputs": mutations,
            "one_token_drift": drift,
            "gradient_failure": gradient_failure,
        }

    @staticmethod
    def pack_bf16(weights: Tensor) -> bytes:
        """Encode W12 BF16 weights as little-endian payloads without floating-point conversion."""
        if weights.dtype != torch.bfloat16:
            raise ValueError("W12 roundtrip expects BF16 weights")
        bits = weights.detach().cpu().contiguous().view(torch.int16)
        return bytes(bits.numpy().astype("<i2", copy=False).tobytes())

    @staticmethod
    def unpack_bf16(packet: bytes, shape: Sequence[int]) -> Tensor:
        """Restore every BF16 payload bit, including signed zeros and NaNs."""
        for dimension in shape:
            _positive_int("dimension", dimension, zero=True)
        if len(packet) != 2 * math.prod(shape):
            raise ValueError("W12 BF16 payload size does not match shape")
        encoded = np.frombuffer(packet, dtype="<i2").astype(np.int16, copy=True)
        return torch.from_numpy(encoded).view(torch.bfloat16).reshape(tuple(shape))

    @classmethod
    def bf16_roundtrip(cls, weights: Tensor) -> Tensor:
        return cls.unpack_bf16(cls.pack_bf16(weights), weights.shape)


def _exact_tensor(left: Tensor, right: Tensor) -> bool:
    return bool(
        torch.equal(
            left.detach().contiguous().reshape(-1).view(torch.uint8),
            right.detach().contiguous().reshape(-1).view(torch.uint8),
        )
    )
