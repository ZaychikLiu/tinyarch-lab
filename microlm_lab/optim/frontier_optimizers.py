"""Opt-in research optimizer references, with state owned by each optimizer.

Matrix methods operate on two-dimensional parameters. Where a vector fallback
is provided, it uses the method's momentum or Adam direction. Learning rates
multiply the directions as returned, without automatic shape-based LR scaling.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.optim import Optimizer

from ..models._utils import safe_autocast_disabled
from .optimizers import _POLAR_COEFFICIENTS, _adam_direction, msign, polar_express_msign


def _work(x: Tensor) -> Tensor:
    return x if x.dtype == torch.float64 else x.float()


def _matrix(x: Tensor) -> None:
    if x.ndim != 2 or not x.numel():
        raise ValueError("Expected a nonempty matrix")


def _momentum(g, state, beta, *, nesterov=False):
    m = state.setdefault("momentum_buffer", torch.zeros_like(g))
    m.lerp_(g, 1 - beta)
    return g.lerp(m, beta) if nesterov else m


def _polar(x: Tensor) -> Tensor:
    return msign(x) if x.ndim == 2 else x


class _FrontierOptimizer(Optimizer):
    """Dense reference steps preserve FP64 controls and checkpoint state dtypes."""

    def __init__(self, params, lr, weight_decay=0.0, **options):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, **options))

    def add_param_group(self, param_group):
        group = self.defaults | param_group
        for name in ("lr", "weight_decay", "eps"):
            value = group.get(name, 1.0)
            if not math.isfinite(value) or value < 0 or (name == "eps" and value == 0):
                raise ValueError(f"Invalid {name}")
        for name in ("momentum", "beta", "damping_beta", "outer_momentum"):
            if name in group and not 0 <= group[name] < 1:
                raise ValueError(f"Invalid {name}")
        if "betas" in group and (len(group["betas"]) != 2 or not all(0 <= beta < 1 for beta in group["betas"])):
            raise ValueError("betas must contain two values in [0, 1)")
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict casts floating buffers to the parameter
        # dtype. That would change FP32 scales and BF16 momentum on resume.
        super().load_state_dict(state_dict)
        for saved, live in zip(state_dict["param_groups"], self.param_groups):
            for key, p in zip(saved["params"], live["params"]):
                for name, value in state_dict["state"].get(key, {}).items():
                    if isinstance(value, Tensor):
                        self.state[p][name] = value.to(device=p.device, copy=True)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None and p.numel():
                    if p.grad.layout != torch.strided:
                        raise ValueError("Dense gradients required")
                    self._validate_param(p)
        self._begin_step()
        for group in self.param_groups:
            self._begin_group(group)
            for p in group["params"]:
                if p.grad is None or not p.numel():
                    continue
                state = self.state[p]
                state["step"] = state.get("step", 0) + 1
                with safe_autocast_disabled(p.device.type):
                    self._step_param(p, _work(p.grad), state, group)
        return loss

    def _begin_group(self, group):
        pass

    def _begin_step(self):
        pass

    def _validate_param(self, p):
        pass

    def _step_param(self, p, g, state, group):
        update = self._direction(g, state, group)
        p.mul_(1 - group["lr"] * group["weight_decay"])
        p.add_(update, alpha=-group["lr"])


def gram_newton_schulz(x: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Gram Newton–Schulz with a restart before the third polynomial."""
    _matrix(x)
    if steps < 1 or eps <= 0:
        raise ValueError("Expected positive steps and eps")
    transposed = x.shape[0] > x.shape[1]
    x = _work(x.mT if transposed else x)
    x = x / (1.01 * x.norm()).clamp_min(eps)
    eye = torch.eye(x.shape[0], dtype=x.dtype, device=x.device)
    gram, product = x @ x.mT, eye
    for i in range(steps):
        if i == 2:
            x = product @ x
            gram, product = x @ x.mT, eye
        a, b, c = _POLAR_COEFFICIENTS[min(i, len(_POLAR_COEFFICIENTS) - 1)]
        if i < len(_POLAR_COEFFICIENTS) - 1:
            a, b, c = a / 1.01, b / 1.01**3, c / 1.01**5
        transform = a * eye + b * gram + c * (gram @ gram)
        product = transform @ product
        if i + 1 < steps:
            gram = transform @ gram @ transform
    result = product @ x
    return result.mT if transposed else result


def dion3_update(
    buffer: Tensor, grad: Tensor, *, fraction=0.25, axis=0, momentum=0.95, ns_steps=5
) -> tuple[Tensor, Tensor]:
    """Accumulate gradients and damp selected rows by the momentum coefficient."""
    _matrix(grad)
    if buffer.shape != grad.shape or not 0 < fraction <= 1 or axis not in (0, 1, -1, -2):
        raise ValueError("Invalid Dion3 shape, selection fraction or axis")
    work = buffer + grad
    transpose = axis % 2 == 1
    rows = work.mT if transpose else work
    count = math.ceil(fraction * len(rows))
    if count == len(rows):
        return gram_newton_schulz(work, ns_steps), work * momentum
    indices = rows.abs().sum(dim=1).argsort(descending=True, stable=True)[:count]
    selected = rows.index_select(0, indices)
    projected = gram_newton_schulz(selected, ns_steps)
    direction = projected.new_zeros(rows.shape).index_copy_(0, indices, projected)
    rows.index_copy_(0, indices, selected * momentum)
    return (direction.mT if transpose else direction), work


class Dion3(_FrontierOptimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, fraction=0.25, axis=0, ns_steps=5, weight_decay=0.0):
        super().__init__(params, lr, weight_decay, momentum=momentum, fraction=fraction, axis=axis, ns_steps=ns_steps)

    def _direction(self, g, state, group):
        if g.ndim != 2:
            return _momentum(g, state, group["momentum"])
        buffer = state.get("momentum_buffer", torch.zeros_like(g))
        direction, state["momentum_buffer"] = dion3_update(
            buffer,
            g,
            fraction=group["fraction"],
            axis=group["axis"],
            momentum=group["momentum"],
            ns_steps=group["ns_steps"],
        )
        return direction


def auon_direction(momentum: Tensor, *, eps=1e-8, hybrid_ns=False) -> Tensor:
    x = momentum / momentum.norm().clamp_min(eps)
    direction = x / (x.cosh().square().mean().sqrt() + eps)
    return gram_newton_schulz(direction, 1) if hybrid_ns and x.ndim == 2 else direction


class AuON(_FrontierOptimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, eps=1e-8, hybrid_ns=False, weight_decay=0.0):
        super().__init__(params, lr, weight_decay, momentum=momentum, eps=eps, hybrid_ns=hybrid_ns)

    def _direction(self, g, state, group):
        return auon_direction(_momentum(g, state, group["momentum"]), eps=group["eps"], hybrid_ns=group["hybrid_ns"])


def magma_block_update(
    update: Tensor,
    momentum: Tensor,
    grad: Tensor,
    *,
    block_size: int,
    keep_prob: float,
    tau: float,
    damping_beta: float,
    previous: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Damp each contiguous block and draw one keep bit per block."""
    if block_size < 1 or not 0 <= keep_prob <= 1 or tau <= 0:
        raise ValueError("Invalid Magma block size, probability or temperature")
    n = update.numel()

    def blocks(x):
        return F.pad(x.reshape(-1), (0, (-n) % block_size)).reshape(-1, block_size)

    score = (F.cosine_similarity(blocks(momentum), blocks(grad), dim=1) / tau).sigmoid()
    damp = score if previous is None else previous.lerp(score, 1 - damping_beta)
    draw_device = score.device if generator is None else generator.device
    keep = torch.rand(score.shape, device=draw_device, generator=generator).to(score.device) < keep_prob
    masked = blocks(update) * (damp * keep).unsqueeze(-1)
    return masked.reshape(-1)[:n].reshape_as(update), damp


class Magma(_FrontierOptimizer):
    """AdamW/Muon directions with independent masking state and a saved RNG counter."""

    def __init__(
        self,
        params,
        lr=1e-3,
        *,
        base="adamw",
        betas=(0.9, 0.999),
        momentum=0.95,
        weight_decay=0.01,
        eps=1e-8,
        block_size=32,
        keep_prob=0.9,
        tau=1.0,
        damping_beta=0.9,
        seed=0,
    ):
        if base not in ("adamw", "muon"):
            raise ValueError("Magma base must be adamw or muon")
        super().__init__(
            params,
            lr,
            weight_decay,
            base=base,
            betas=betas,
            momentum=momentum,
            eps=eps,
            block_size=block_size,
            keep_prob=keep_prob,
            tau=tau,
            damping_beta=damping_beta,
            seed=seed,
            draws=0,
        )

    def _direction(self, g, state, group):
        if group["base"] == "adamw" or g.ndim != 2:
            direction = _adam_direction(g, state, group)
            m = state["exp_avg"]
        else:
            m = _momentum(g, state, group["momentum"])
            direction = _polar(g.lerp(m, group["momentum"]))
        generator = torch.Generator(device="cpu").manual_seed((group["seed"] + group["draws"]) % (1 << 64))
        direction, state["damping"] = magma_block_update(
            direction,
            m,
            g,
            block_size=group["block_size"],
            keep_prob=group["keep_prob"],
            tau=group["tau"],
            damping_beta=group["damping_beta"],
            previous=state.get("damping"),
            generator=generator,
        )
        group["draws"] += 1
        return direction


def _eigh(cov: Tensor) -> tuple[Tensor, Tensor]:
    source = cov.cpu() if cov.device.type in ("mps", "xla") else cov
    values, vectors = torch.linalg.eigh((source + source.mT) * 0.5)
    return values.to(cov.device), vectors.to(cov.device)


def _psd_power(cov: Tensor, power: float, eps: float) -> Tensor:
    values, vectors = _eigh(cov)
    return (vectors * values.clamp_min(eps).pow(power)) @ vectors.mT


def coupled_kronecker_update(g: Tensor, left: Tensor, right: Tensor, *, beta: float, eps=1e-6) -> tuple[Tensor, Tensor]:
    """Update both factors from the same old pair of inverse square roots."""
    _matrix(g)
    n, m = g.shape
    whitened_right = g @ _psd_power(right, -0.5, eps)
    whitened_left = _psd_power(left, -0.5, eps) @ g
    left_sample = whitened_right @ whitened_right.mT / m
    right_sample = whitened_left.mT @ whitened_left / n
    return left.lerp(left_sample, 1 - beta), right.lerp(right_sample, 1 - beta)


class KLShampoo(_FrontierOptimizer):
    def __init__(self, params, lr=0.01, *, betas=(0.9, 0.99), eps=1e-6, weight_decay=0.0):
        super().__init__(params, lr, weight_decay, betas=betas, eps=eps)

    def _covariances(self, g, state, group):
        n, m = g.shape
        if "left_cov" not in state:
            state["left_cov"] = torch.eye(n, dtype=g.dtype, device=g.device)
            state["right_cov"] = torch.eye(m, dtype=g.dtype, device=g.device)
        left, right = coupled_kronecker_update(
            g, state["left_cov"], state["right_cov"], beta=group["betas"][1], eps=group["eps"]
        )
        state.update(left_cov=left, right_cov=right)
        return left, right

    def _direction(self, g, state, group):
        if g.ndim != 2:
            return _adam_direction(g, state, group)
        left, right = self._covariances(g, state, group)
        m = _momentum(g, state, group["betas"][0])
        eps = group["eps"]
        return _psd_power(left, -0.5, eps) @ m @ _psd_power(right, -0.5, eps)


class OKLS(KLShampoo):
    """Nesterov direction with both inverse roots refreshed from the current sample."""

    def _direction(self, g, state, group):
        if g.ndim != 2:
            return _adam_direction(g, state, group)
        left, right = self._covariances(g, state, group)
        m = _momentum(g, state, group["betas"][0], nesterov=True)
        eps = group["eps"]
        return _psd_power(left, -0.5, eps) @ m @ _psd_power(right, -0.5, eps)


class KLSOAP(KLShampoo):
    def _direction(self, g, state, group):
        if g.ndim != 2:
            return _adam_direction(g, state, group)
        left, right = self._covariances(g, state, group)
        u, v = _eigh(left)[1], _eigh(right)[1]
        projected = u.mT @ g @ v
        old = state.get("basis_second_moment")
        if old is None:
            old = torch.zeros_like(g)
        else:
            # Transport the diagonal covariance estimate to the refreshed basis.
            old = (u.mT @ state["left_basis"]).square() @ old @ (state["right_basis"].mT @ v).square()
        b1, b2 = group["betas"]
        second = old.lerp(projected.square(), 1 - b2)
        state.update(left_basis=u, right_basis=v, basis_second_moment=second)
        m = _momentum(g, state, b1) / (1 - b1 ** state["step"])
        denom = (second / (1 - b2 ** state["step"])).sqrt() + group["eps"]
        return u @ ((u.mT @ m @ v) / denom) @ v.mT


def apply_independent_wd(weight: Tensor, update: Tensor, lr: float, delta: float) -> Tensor:
    """Apply a dimensionless per-step decay independently of the update LR."""
    if not 0 <= delta <= 1:
        raise ValueError("delta must be in [0, 1]")
    return weight.mul(1 - delta).add(update, alpha=-lr)


class IndependentWD(_FrontierOptimizer):
    def __init__(self, params, lr=0.01, *, delta=0.001, total_steps=None, momentum=0.0):
        if not 0 <= delta <= 1 or (total_steps is not None and total_steps < 1):
            raise ValueError("Invalid independent decay schedule")
        super().__init__(params, lr, momentum=momentum, delta=delta, total_steps=total_steps, decay_step=0)

    def _begin_group(self, group):
        group["decay_step"] += 1

    def _step_param(self, p, g, state, group):
        delta, duration = group["delta"], group["total_steps"]
        if duration is not None:
            progress = min((group["decay_step"] - 1) / duration, 1.0)
            delta *= 0.5 * (1 + math.cos(math.pi * progress))
        update = _momentum(g, state, group["momentum"])
        p.copy_(apply_independent_wd(_work(p), update, group["lr"], delta))


def amuse_beta(step: int, warmup_steps: int, beta_init: float, rho: float) -> float:
    if warmup_steps < 1 or step < 1 or not 0 <= beta_init <= 1 or rho < 0:
        raise ValueError("Invalid AMUSE schedule")
    if step <= warmup_steps:
        return beta_init
    return float(1 - (warmup_steps / step) ** rho * (1 - beta_init))


class AMUSE(_FrontierOptimizer):
    """Parameters hold the next gradient evaluation point. Use average_parameters
    to read X for evaluation or export without altering the training trajectory.
    """

    def __init__(self, params, lr=0.02, *, momentum=0.95, beta_init=0.1, rho=0.5, warmup_steps=1, weight_decay=0.0):
        amuse_beta(1, warmup_steps, beta_init, rho)
        super().__init__(
            params,
            lr,
            weight_decay,
            momentum=momentum,
            beta_init=beta_init,
            rho=rho,
            warmup_steps=warmup_steps,
            amuse_step=0,
        )

    def _begin_group(self, group):
        group["amuse_step"] += 1

    @staticmethod
    def _lr(group):
        return group["lr"] * min(1.0, group["amuse_step"] / group["warmup_steps"])

    def _step_param(self, p, g, state, group):
        z = state.setdefault("fast", _work(p).clone())
        x = state.setdefault("average", z.clone())
        direction = _polar(_momentum(g, state, group["momentum"], nesterov=True))
        lr = self._lr(group)
        z.mul_(1 - lr * group["weight_decay"]).add_(direction, alpha=-lr)
        x.lerp_(z, 1 / state["step"])
        beta = amuse_beta(group["amuse_step"] + 1, group["warmup_steps"], group["beta_init"], group["rho"])
        p.copy_(z.lerp(x, beta))

    @torch.no_grad()
    def average_parameters(self) -> tuple[Tensor, ...]:
        return tuple(
            self.state[p].get("average", p).detach().clone() for group in self.param_groups for p in group["params"]
        )


@dataclass(frozen=True)
class PackedMomentum:
    codes: Tensor
    scales: Tensor
    shape: tuple[int, ...]
    bits: int
    block_size: int

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.scales.nbytes)


class LowBitMuonMomentum(_FrontierOptimizer):
    """Block quantization stores only real byte/nibble codes and FP32 scales."""

    def __init__(self, params, lr=0.02, *, bits=8, block_size=64, momentum=0.95, ns_steps=5, weight_decay=0.0):
        if bits not in (4, 8) or block_size < 1:
            raise ValueError("Expected 4/8 bits and a positive block size")
        super().__init__(
            params, lr, weight_decay, bits=bits, block_size=block_size, momentum=momentum, ns_steps=ns_steps
        )

    @staticmethod
    def pack(x: Tensor, bits=8, block_size=64) -> PackedMomentum:
        if bits not in (4, 8) or block_size < 1 or not x.numel():
            raise ValueError("Expected nonempty momentum, 4/8 bits and a positive block size")
        n = x.numel()
        flat = x.detach().float().reshape(-1)
        blocks = F.pad(flat, (0, (-n) % block_size)).reshape(-1, block_size)
        limit = (1 << (bits - 1)) - 1
        peak = blocks.abs().amax(1)
        info = torch.finfo(blocks.dtype)
        step = info.tiny * info.eps
        scales = (peak / limit).clamp_min(step)
        # Rounding a subnormal scale down can put the block peak outside the code range.
        scales = torch.where((scales < info.tiny) & (scales * limit < peak), scales + step, scales)
        scales = torch.where(peak > 0, scales, 1.0)
        codes = (blocks / scales[:, None]).round().clamp(-limit, limit)
        codes = codes.reshape(-1)[:n].to(torch.int8)
        if bits == 4:
            nibbles = F.pad((codes + 8).to(torch.uint8), (0, n % 2))
            codes = nibbles[::2] | (nibbles[1::2] << 4)
        return PackedMomentum(codes, scales, tuple(x.shape), bits, block_size)

    @staticmethod
    def unpack(packed: PackedMomentum) -> Tensor:
        n = math.prod(packed.shape)
        codes = packed.codes
        if packed.bits == 4:
            codes = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(-1)[:n].float() - 8
        return (codes * packed.scales.repeat_interleave(packed.block_size)[:n]).reshape(packed.shape)

    def _direction(self, g, state, group):
        bits, size = group["bits"], group["block_size"]
        if "codes" in state:
            old = self.unpack(PackedMomentum(state["codes"], state["scales"], tuple(g.shape), bits, size))
        else:
            old = torch.zeros_like(g, dtype=torch.float32)
        m = old.lerp(g.float(), 1 - group["momentum"])
        direction = polar_express_msign(m, steps=group["ns_steps"]) if g.ndim == 2 else m
        packed = self.pack(m, bits, size)
        state.update(codes=packed.codes, scales=packed.scales)
        return direction


def muloco_pseudogradient(shared: Tensor, local_weights: Sequence[Tensor]) -> Tensor:
    if not local_weights or any(w.shape != shared.shape for w in local_weights):
        raise ValueError("Expected at least one local weight matching the shared shape")
    return shared - torch.stack(tuple(local_weights)).mean(0)


class MuLoCo(_FrontierOptimizer):
    """Single-process simulation of persistent worker momentum and outer Nesterov SGD.

    Set inner_lr and inner_steps for simulate(), whose callbacks take a tuple
    of local parameter tensors and return local gradients. step() uses the
    standard optimizer interface with gradients supplied as pseudo-gradients.
    """

    def __init__(
        self, params, lr=0.7, *, outer_momentum=0.9, inner_lr=0.02, inner_steps=1, momentum=0.95, weight_decay=0.0
    ):
        if inner_steps < 1 or inner_lr < 0:
            raise ValueError("Invalid local Muon schedule")
        super().__init__(
            params,
            lr,
            weight_decay,
            outer_momentum=outer_momentum,
            inner_lr=inner_lr,
            inner_steps=inner_steps,
            momentum=momentum,
        )

    def _direction(self, g, state, group):
        mu = group["outer_momentum"]
        velocity = state.setdefault("outer_velocity", torch.zeros_like(g))
        velocity.mul_(mu).add_(g)
        return g + mu * velocity

    @torch.no_grad()
    def simulate(self, gradient_fns: Sequence) -> None:
        if not gradient_fns:
            raise ValueError("At least one worker is required")
        layout = [(p, group) for group in self.param_groups for p in group["params"]]
        trajectories = []
        pending = []
        for worker, fn in enumerate(gradient_fns):
            weights = tuple(_work(p).clone() for p, _ in layout)
            name = f"worker_momentum_{worker}"
            buffers = [self.state[p].get(name, torch.zeros_like(w)).clone() for w, (p, _) in zip(weights, layout)]
            for tick in range(max(group["inner_steps"] for _, group in layout)):
                with torch.enable_grad():
                    grads = tuple(fn(tuple(w.detach().requires_grad_(True) for w in weights)))
                if len(grads) != len(weights) or any(g.shape != w.shape for g, w in zip(grads, weights)):
                    raise ValueError("Expected one matching gradient per local parameter")
                for w, g, m, (_, group) in zip(weights, grads, buffers, layout):
                    if tick < group["inner_steps"]:
                        m.lerp_(_work(g), 1 - group["momentum"])
                        w.add_(_polar(_work(g).lerp(m, group["momentum"])), alpha=-group["inner_lr"])
            trajectories.append(weights)
            pending.append((name, buffers))
        for i, (p, group) in enumerate(layout):
            state = self.state[p]
            for name, buffers in pending:
                state[name] = buffers[i]
            pseudo = muloco_pseudogradient(_work(p), [weights[i] for weights in trajectories])
            self._step_param(p, pseudo, state, group)


def _rms_direction(x, target, eps):
    return x * (target * math.sqrt(x.numel()) / x.norm().clamp_min(eps))


class Aurora(_FrontierOptimizer):
    """Balance polar-factor row leverage on tall matrices by reweighting its input."""

    def __init__(self, params, lr=0.02, *, momentum=0.95, balance_steps=2, eps=1e-8, weight_decay=0.0):
        if balance_steps < 0:
            raise ValueError("balance_steps must be nonnegative")
        super().__init__(params, lr, weight_decay, momentum=momentum, balance_steps=balance_steps, eps=eps)

    def _direction(self, g, state, group):
        m = _momentum(g, state, group["momentum"])
        out = _polar(m)
        if g.ndim == 2 and g.shape[0] > g.shape[1]:
            for _ in range(group["balance_steps"]):
                m = m / out.norm(dim=1, keepdim=True).clamp_min(group["eps"])
                out = _polar(m)
        return out * math.sqrt(g.shape[1]) if g.ndim == 2 else out


class UNorMuon(_FrontierOptimizer):
    """Stateless normalization of the polar update on tall matrices."""

    def __init__(self, params, lr=0.02, *, momentum=0.95, scale="polar", eps=1e-8, weight_decay=0.0):
        if scale not in ("polar", "spectral"):
            raise ValueError("Expected polar or spectral scaling")
        super().__init__(params, lr, weight_decay, momentum=momentum, eps=eps, scale=scale)

    def _direction(self, g, state, group):
        q = _polar(_momentum(g, state, group["momentum"]))
        if g.ndim != 2:
            return q
        rows, cols = g.shape
        if rows <= cols:
            return q * math.sqrt(cols)
        q = q / (q.square().mean(1, keepdim=True).sqrt() + group["eps"])
        return q / math.sqrt(rows) if group["scale"] == "polar" else q


def _sinkhorn(x, steps, eps):
    for _ in range(steps):
        norms = x.norm(dim=0, keepdim=True) * x.norm(dim=1, keepdim=True)
        x = x / norms.clamp_min(eps)
        x = x / x.norm().clamp_min(eps)
    return x


class ARO(_FrontierOptimizer):
    """ARO-Sinkhorn with one alternating orthogonal Procrustes rotation update."""

    def __init__(self, params, lr=0.02, *, momentum=0.95, sinkhorn_steps=5, target_rms=0.2, eps=1e-8, weight_decay=0.0):
        if sinkhorn_steps < 1 or target_rms <= 0:
            raise ValueError("Expected positive Sinkhorn steps and target RMS")
        super().__init__(
            params, lr, weight_decay, momentum=momentum, sinkhorn_steps=sinkhorn_steps, target_rms=target_rms, eps=eps
        )

    def _direction(self, g, state, group):
        m = _momentum(g, state, group["momentum"])
        if g.ndim != 2:
            return m
        transposed = m.shape[0] > m.shape[1]
        m = m.mT if transposed else m
        steps, eps = group["sinkhorn_steps"], group["eps"]
        rotation = state.get("rotation")
        if rotation is None:
            rotation = torch.eye(m.shape[0], dtype=m.dtype, device=m.device)
        transform = m @ _sinkhorn(rotation.mT @ m, steps, eps).mT
        source = transform.cpu() if m.device.type in ("mps", "xla") else transform
        u, _, vh = torch.linalg.svd(source, full_matrices=False)
        rotation = (u @ vh).to(m.device)
        state["rotation"] = rotation
        out = rotation @ _sinkhorn(rotation.mT @ m, steps, eps)
        out = _rms_direction(out, group["target_rms"], eps)
        return out.mT if transposed else out


class BAM(_FrontierOptimizer):
    """Nesterov momentum with alternating row/column L2 balancing."""

    def __init__(
        self, params, lr=0.02, *, momentum=0.95, balance_steps=1, eps=1e-8, betas=(0.9, 0.999), weight_decay=0.0
    ):
        if balance_steps < 0:
            raise ValueError("balance_steps must be nonnegative")
        super().__init__(params, lr, weight_decay, momentum=momentum, balance_steps=balance_steps, betas=betas, eps=eps)

    def _direction(self, g, state, group):
        if g.ndim != 2:
            return _adam_direction(g, state, group)
        x = _momentum(g, state, group["momentum"], nesterov=True)
        first, second = (0, 1) if g.shape[0] > g.shape[1] else (1, 0)
        for _ in range(group["balance_steps"]):
            x = x / (x.norm(dim=first, keepdim=True) + group["eps"])
            x = x / (x.norm(dim=second, keepdim=True) + group["eps"])
        return x


class Conda(_FrontierOptimizer):
    """One-sided SVD basis of momentum with projected gradient second moments."""

    def __init__(self, params, lr=0.001, *, betas=(0.9, 0.99), refresh_interval=10, eps=1e-8, weight_decay=0.0):
        if refresh_interval < 1:
            raise ValueError("refresh_interval must be positive")
        super().__init__(params, lr, weight_decay, betas=betas, eps=eps, refresh_interval=refresh_interval)

    def _direction(self, g, state, group):
        if g.ndim != 2:
            return _adam_direction(g, state, group)
        b1, b2 = group["betas"]
        m = _momentum(g, state, b1)
        transposed = g.shape[0] > g.shape[1]
        if transposed:
            g, m = g.mT, m.mT
        basis = state.get("basis")
        second = state.get("projected_second", torch.zeros_like(g))
        if basis is None or state["step"] % group["refresh_interval"] == 0:
            source = m.cpu() if m.device.type in ("mps", "xla") else m
            new_basis = torch.linalg.svd(source, full_matrices=False).U.to(g.device)
            if basis is not None:
                second = (new_basis.mT @ basis).square() @ second
            basis = state["basis"] = new_basis
        second = second.lerp((basis.mT @ g).square(), 1 - b2)
        state["projected_second"] = second
        step = state["step"]
        direction = basis @ ((basis.mT @ m / (1 - b1**step)) / ((second / (1 - b2**step)).sqrt() + group["eps"]))
        return direction.mT if transposed else direction


class AdaMuon(_FrontierOptimizer):
    """Polar factor of signed momentum, adaptive RMS scaling, and RMS alignment."""

    def __init__(self, params, lr=0.001, *, betas=(0.95, 0.95), target_rms=0.2, eps=1e-8, weight_decay=0.0):
        if target_rms <= 0:
            raise ValueError("target_rms must be positive")
        super().__init__(params, lr, weight_decay, betas=betas, eps=eps, target_rms=target_rms)

    def _direction(self, g, state, group):
        if g.ndim != 2:
            return _adam_direction(g, state, group)
        b1, b2 = group["betas"]
        o = _polar(_momentum(g, state, b1).sign())
        v = state.setdefault("exp_avg_sq", torch.zeros_like(g))
        v.lerp_(o.square(), 1 - b2)
        return _rms_direction(o / (v.sqrt() + group["eps"]), group["target_rms"], group["eps"])


def pisa_local_step(
    shared: Tensor, grad: Tensor, dual: Tensor, diagonal: Tensor, *, penalty: float, rho: float
) -> tuple[Tensor, Tensor]:
    """PISA local primal/dual equations with a diagonal PSD preconditioner."""
    offset = -(dual + grad) / (penalty + rho * diagonal)
    return shared + offset, dual + penalty * offset


class PISA(_FrontierOptimizer):
    """PISA with a bounded EMA diagonal preconditioner.

    The live parameter is the current consensus iterate where the stochastic
    gradient is evaluated. A normal step uses one partition. Pass gradient
    callbacks and optional partition weights for a simulated multi-partition step.
    """

    def __init__(self, params, lr=0.01, *, gamma=0.99, rho=1.0, beta=0.99, max_diagonal=1.0, weight_decay=0.0):
        if lr <= 0 or not 0.75 <= gamma <= 1 or rho < 0 or max_diagonal <= 0:
            raise ValueError("Invalid PISA schedule or preconditioner")
        super().__init__(params, lr, weight_decay, gamma=gamma, rho=rho, beta=beta, max_diagonal=max_diagonal)

    @staticmethod
    def _penalty(step, group):
        if group["lr"] <= 0:
            raise ValueError("PISA requires positive lr (initial inverse penalty)")
        return group["lr"] ** -1 * group["gamma"] ** -step

    @staticmethod
    def _local(w, g, state, group, penalty, suffix=""):
        dual_key, primal_key = "dual" + suffix, "primal" + suffix
        second_key = "exp_avg_sq" + suffix
        dual = state.get(dual_key, torch.zeros_like(g))
        second = state.get(second_key, torch.zeros_like(g)).lerp(g.square(), 1 - group["beta"])
        diagonal = second.sqrt().clamp_max(group["max_diagonal"])
        primal, dual = pisa_local_step(w, g, dual, diagonal, penalty=penalty, rho=group["rho"])
        state.update({primal_key: primal, dual_key: dual, second_key: second})
        return primal + dual / penalty

    def _validate_param(self, p):
        if "partition_count" in self.state.get(p, {}):
            raise ValueError("Resume multi-partition PISA with partition callbacks")

    def _step_param(self, p, g, state, group):
        penalty = self._penalty(state["step"], group)
        local = self._local(_work(p), g, state, group, penalty)
        p.copy_(local / (1 + group["weight_decay"] / penalty))

    @torch.no_grad()
    def step(self, closure=None, *, partitions=None, partition_weights=None):
        if partitions is None:
            if partition_weights is not None:
                raise ValueError("Partition weights require partition callbacks")
            return super().step(closure)
        count = len(partitions)
        if closure is not None or not count:
            raise ValueError("Pass nonempty partition callbacks or a closure")
        weights = tuple(1.0 for _ in partitions) if partition_weights is None else tuple(partition_weights)
        if len(weights) != count or any(not math.isfinite(v) or v <= 0 for v in weights):
            raise ValueError("Expected a positive weight for each partition")
        total = sum(weights)
        layout = [(p, group) for group in self.param_groups for p in group["params"]]
        grads = []
        for callback in partitions:
            with torch.enable_grad():
                sample = tuple(callback(tuple(_work(p).detach().clone().requires_grad_(True) for p, _ in layout)))
            if len(sample) != len(layout) or any(
                g.shape != p.shape or g.layout != torch.strided for g, (p, _) in zip(sample, layout)
            ):
                raise ValueError("Expected one matching dense gradient per partition parameter")
            grads.append(sample)
        for p, group in layout:
            state = self.state.get(p, {})
            if state and state.get("partition_count") != count:
                raise ValueError("PISA must keep the same partition count across steps")
            self._penalty(state.get("step", 0) + 1, group)
        for i, (p, group) in enumerate(layout):
            state = self.state[p]
            state["partition_count"] = count
            state["step"] = state.get("step", 0) + 1
            penalty = self._penalty(state["step"], group)
            w = _work(p)
            consensus = torch.zeros_like(w)
            for j, weight in enumerate(weights):
                local = self._local(w, _work(grads[j][i]), state, group, penalty, f"_{j}")
                consensus.add_(local, alpha=weight / total)
            p.copy_(consensus / (1 + group["weight_decay"] / penalty))
        return None


class NexusSGD(_FrontierOptimizer):
    """Nexus normalized inner SGD with AdamW or SGD on the outer pseudo-gradient.

    Pass minibatch gradient callbacks with step(minibatches=...). Each callback
    receives the current inner parameters and returns one gradient per parameter.
    A normal step accepts a pseudo-gradient already computed by the caller.
    """

    def __init__(
        self,
        params,
        lr=0.001,
        *,
        inner_lr=0.01,
        outer="adamw",
        betas=(0.9, 0.999),
        momentum=0.0,
        eps=1e-8,
        weight_decay=0.0,
    ):
        if inner_lr <= 0 or outer not in ("adamw", "sgd"):
            raise ValueError("Expected positive inner_lr and an AdamW or SGD outer optimizer")
        super().__init__(
            params, lr, weight_decay, inner_lr=inner_lr, outer=outer, betas=betas, momentum=momentum, eps=eps
        )

    def _direction(self, g, state, group):
        if group["outer"] == "adamw":
            return _adam_direction(g, state, group)
        return _momentum(g, state, group["momentum"])

    @torch.no_grad()
    def step(self, closure=None, *, minibatches=None):
        if minibatches is None:
            return super().step(closure)
        if closure is not None or not minibatches:
            raise ValueError("Pass nonempty minibatches or a closure")
        layout = [(p, group) for group in self.param_groups for p in group["params"]]
        inner = tuple(_work(p).clone() for p, _ in layout)
        for gradient_fn in minibatches:
            with torch.enable_grad():
                grads = tuple(gradient_fn(tuple(w.detach().requires_grad_(True) for w in inner)))
            if len(grads) != len(inner) or any(g.shape != w.shape for g, w in zip(grads, inner)):
                raise ValueError("Expected one matching gradient per inner parameter")
            for w, g, (_, group) in zip(inner, grads, layout):
                g = _work(g)
                w.add_(g / g.norm().clamp_min(group["eps"]), alpha=-group["inner_lr"])
        for w, (p, group) in zip(inner, layout):
            state = self.state[p]
            state["step"] = state.get("step", 0) + 1
            self._step_param(p, _work(p) - w, state, group)
        return None


class Dimuon(_FrontierOptimizer):
    """LoRA reference with BF16 momentum, inverse-quarter energy and Polar Express.

    Energy estimates use the previous quantized momentum. With zero history
    the scales are one. Leading dimensions are independent expert matrices.
    """

    def __init__(
        self,
        params,
        lr=0.02,
        *,
        momentum=0.9,
        eps=1e-8,
        ns_steps=5,
        weight_decay=0.0,
        damping=1e-4,
        grad_clip_norm=None,
    ):
        if ns_steps < 1 or damping <= 0 or (grad_clip_norm is not None and grad_clip_norm <= 0):
            raise ValueError("Invalid Dimuon step count, damping or clipping threshold")
        super().__init__(
            params,
            lr,
            weight_decay,
            momentum=momentum,
            eps=eps,
            ns_steps=ns_steps,
            damping=damping,
            grad_clip_norm=grad_clip_norm,
        )

    def _begin_step(self):
        thresholds = {g["grad_clip_norm"] for g in self.param_groups}
        if len(thresholds) != 1:
            raise ValueError("Dimuon uses one global grad_clip_norm across all groups")
        limit = thresholds.pop()
        self._clip_scale = 1.0
        if limit is not None:
            total = sum(
                p.grad.detach().float().norm().item() ** 2
                for g in self.param_groups
                for p in g["params"]
                if p.grad is not None
            )
            self._clip_scale = limit / max(limit, math.sqrt(total))

    def _direction(self, g, state, group):
        g = g.float() * self._clip_scale
        previous = state.get("momentum_buffer")
        m = torch.zeros_like(g) if previous is None else previous.float()
        updated = m.lerp(g, 1 - group["momentum"])
        direction = updated
        if g.ndim >= 2:
            energy = m.square()

            def scales(values, dim):
                peak = values.amax(dim=dim, keepdim=True)
                safe_peak = torch.where(peak > 0, peak, 1.0)
                return torch.where(peak > 0, (values / safe_peak + group["damping"]).pow(-0.25), 1.0)

            row = scales(energy.sum(-1, keepdim=True), -2)
            col = scales(energy.sum(-2, keepdim=True), -1)
            direction = row * polar_express_msign(row * updated * col, steps=group["ns_steps"]) * col
            rank = min(g.shape[-2:])
            target = math.sqrt(rank) * (rank / 32) ** 0.175
            norm = direction.norm(dim=(-2, -1), keepdim=True)
            direction = direction * (target / norm.clamp_min(group["eps"]))
        state["momentum_buffer"] = updated.to(torch.bfloat16)
        return direction


class FeatureNewtonMuonCov(_FrontierOptimizer):
    """Feature-side preconditioning from observed activation Gram matrices.

    Call observe(parameter, x) with [tokens, in_features] activations before
    stepping a [out_features, in_features] linear-weight parameter.
    """

    def __init__(self, params, lr=0.02, *, momentum=0.95, beta=0.95, mode="polar", eps=1e-6, weight_decay=0.0):
        if mode not in ("newton", "polar"):
            raise ValueError("Expected newton or polar mode")
        super().__init__(params, lr, weight_decay, momentum=momentum, beta=beta, mode=mode, eps=eps)

    @torch.no_grad()
    def observe(self, parameter: Tensor, activations: Tensor) -> Tensor:
        _matrix(parameter)
        if activations.ndim < 2 or activations.shape[-1] != parameter.shape[1] or not activations.numel():
            raise ValueError("Activation features must match the parameter input features")
        group = next((g for g in self.param_groups if any(p is parameter for p in g["params"])), None)
        if group is None:
            raise ValueError("Parameter is not registered with this optimizer")
        x = activations.detach().to(_work(parameter)).flatten(0, -2)
        gram = x.mT @ x
        state = self.state[parameter]
        covariance = state.setdefault("activation_cov", torch.zeros_like(gram))
        covariance.lerp_(gram, 1 - group["beta"])
        return covariance

    def _validate_param(self, p):
        if p.ndim == 2 and "activation_cov" not in self.state.get(p, {}):
            raise RuntimeError("Call observe() with input activations before FeatureNewtonMuonCov.step()")

    def _direction(self, g, state, group):
        if g.ndim != 2:
            return _momentum(g, state, group["momentum"])
        m = _momentum(g, state, group["momentum"]).mT
        cov = state["activation_cov"]
        eps = group["eps"]
        if group["mode"] == "newton":
            return (_psd_power(cov, -1.0, eps) @ m).mT
        inverse_root = _psd_power(cov, -0.5, eps)
        return (inverse_root @ _polar(inverse_root @ m)).mT


def mclip3_svd(weight: Tensor, tau: float) -> Tensor:
    """Clamp individual singular values of a matrix."""
    _matrix(weight)
    if tau < 0 or not math.isfinite(tau):
        raise ValueError("tau must be finite and nonnegative")
    x = _work(weight)
    source = x.cpu() if x.device.type in ("mps", "xla") else x
    u, s, vh = torch.linalg.svd(source, full_matrices=False)
    return ((u * s.clamp_max(tau)) @ vh).to(weight)


@torch.no_grad()
def _krylov_ritz(weight: Tensor, steps: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _matrix(weight)
    if steps < 1:
        raise ValueError("steps must be positive")
    x = _work(weight)
    transposed = x.shape[0] < x.shape[1]
    if transposed:
        x = x.mT
    if x.device.type in ("mps", "xla"):
        x = x.cpu()
    gram = x.mT @ x
    size = gram.shape[0]
    q = torch.arange(1, size + 1, dtype=x.dtype, device=x.device)
    basis: list[Tensor] = []
    eps = torch.finfo(x.dtype).eps
    for _ in range(min(steps, size)):
        input_norm = q.norm()
        for previous in basis:
            q = q - (previous @ q) * previous
        norm = q.norm()
        if norm <= eps * input_norm:
            break
        q = q / norm
        basis.append(q)
        q = gram @ q
    q = torch.stack(basis, dim=1) if basis else torch.eye(size, device=x.device, dtype=x.dtype)[:, :1]
    q = torch.linalg.qr(q).Q
    small = q.mT @ gram @ q
    values, vectors = _eigh(small)
    ritz = values[-1].clamp_min(0.0)
    residual = gram - q @ small @ q.mT
    right = q @ vectors[:, -1]
    left = x @ right
    left = F.normalize(left, dim=0, eps=torch.finfo(x.dtype).tiny)
    if transposed:
        left, right = right, left
    return tuple(t.to(weight.device) for t in (ritz.sqrt(), (ritz + residual.norm()).sqrt(), left, right))


def krylov_spectral_bounds(weight: Tensor, steps=4) -> tuple[Tensor, Tensor]:
    """Ritz lower bound and residual-Gram Frobenius upper bound for sigma_max."""
    lower, upper, _, _ = _krylov_ritz(weight, steps)
    return lower, upper


def krylov_spectral_probe(weight: Tensor, steps=4) -> Tensor:
    """Differentiable uᵀWv with stopped gradients through the Krylov basis."""
    _, _, left, right = _krylov_ritz(weight, steps)
    return left @ _work(weight) @ right


class SpectralSwitchMuonR(_FrontierOptimizer):
    """Additive Muon followed by scaled, spectrum-preserving MuonR rotations."""

    def __init__(self, params, lr=0.02, *, switch_step=1, momentum=0.95, eps=1e-8):
        if switch_step < 1:
            raise ValueError("switch_step must be positive")
        super().__init__(params, lr, momentum=momentum, switch_step=switch_step, eps=eps)

    def _step_param(self, p, g, state, group):
        m = _momentum(g, state, group["momentum"])
        if g.ndim != 2:
            p.add_(m, alpha=-group["lr"])
            return
        if state["step"] < group["switch_step"]:
            p.add_(_polar(m), alpha=-group["lr"])
            return
        w = _work(p)
        if p.device.type in ("mps", "xla"):
            w, m = w.cpu(), m.cpu()
        left = m @ w.mT - w @ m.mT
        right = m.mT @ w - w.mT @ m
        scale = math.sqrt(min(w.shape)) / (2 * w.norm().clamp_min(group["eps"]))
        eta = -group["lr"] * scale
        p.copy_((torch.matrix_exp(eta * left) @ w @ torch.matrix_exp(eta * right).mT).to(p))


class NonEuclideanDualClipper:
    """Clip gradients using the norm dual to the chosen parameter geometry."""

    def __init__(self, max_norm: float, geometry="spectral"):
        if (
            max_norm <= 0
            or not math.isfinite(max_norm)
            or geometry not in ("spectral", "nuclear", "euclidean", "l1", "linf")
        ):
            raise ValueError("Invalid clipping norm or geometry")
        self.max_norm, self.geometry = max_norm, geometry

    def dual_norm(self, grad: Tensor) -> Tensor:
        g = _work(grad)
        if self.geometry in ("spectral", "nuclear"):
            _matrix(g)
            source = g.cpu() if g.device.type in ("mps", "xla") else g
            vals = torch.linalg.svdvals(source).to(g.device)
            return vals.sum() if self.geometry == "spectral" else vals.max()
        return g.reshape(-1).norm({"euclidean": 2, "l1": math.inf, "linf": 1}[self.geometry])

    def __call__(self, grad: Tensor) -> Tensor:
        norm = self.dual_norm(grad)
        maximum = norm.new_tensor(self.max_norm)
        return grad * (maximum / norm.maximum(maximum))


FRONTIER_OPTIMIZERS: Mapping[str, type[Optimizer]] = {
    "dion3": Dion3,
    "auon": AuON,
    "magma": Magma,
    "kl_shampoo": KLShampoo,
    "kl_soap": KLSOAP,
    "okls": OKLS,
    "independent_wd": IndependentWD,
    "amuse": AMUSE,
    "low_bit_muon_momentum": LowBitMuonMomentum,
    "muloco": MuLoCo,
    "aurora": Aurora,
    "unormuon": UNorMuon,
    "aro": ARO,
    "bam": BAM,
    "conda": Conda,
    "adamuon": AdaMuon,
    "pisa": PISA,
    "nexus_sgd": NexusSGD,
    "dimuon": Dimuon,
    "feature_newton_muon_cov": FeatureNewtonMuonCov,
    "spectral_switch_muonr": SpectralSwitchMuonR,
}


def build_frontier_optimizer(name: str, params, **kwargs) -> Optimizer:
    """Construct an opt-in optimizer by its frontier registry name."""
    key = name.lower().replace("-", "_")
    if key not in FRONTIER_OPTIMIZERS:
        raise ValueError(f"Unknown frontier optimizer: {name}")
    return FRONTIER_OPTIMIZERS[key](params, **kwargs)
