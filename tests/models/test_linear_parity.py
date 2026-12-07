"""Independent chunk/recurrent paths, boundary state, and causal convolution."""

import pytest
import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.mixers.linear import LinearAttentionMixer
from tinyarch_lab.models.mixers.modifiers import CausalShortConv1d

LINEAR_TYPES = ("retnet", "gla", "deltanet", "gdn", "kda", "gdn2", "mamba2", "ttt_linear")


def linear_config(kind, **kwargs):
    return LMConfig(mixer=kind, d_model=16, n_heads=2, n_kv_heads=2, head_dim=8, n_layers=1, d_ff=24, **kwargs)


@pytest.mark.parametrize("kind", LINEAR_TYPES)
@pytest.mark.parametrize("chunk_size", [1, 4, 16])
def test_chunkwise_recurrent_fp32_parity(kind, chunk_size):
    torch.manual_seed(21)
    mixer = LinearAttentionMixer(linear_config(kind, chunk_size=chunk_size), 0, kind)
    # Length 11 covers full chunks, a partial tail, and a sequence below C.
    x = torch.randn(2, 11, 16)
    chunk, _, cextra = mixer.forward_chunkwise(x)
    recur, _, rextra = mixer.forward_recurrent(x)
    assert (chunk - recur).abs().max().item() < 1e-4
    assert cextra["final_state"].dtype == rextra["final_state"].dtype == torch.float32
    assert (cextra["final_state"] - rextra["final_state"]).abs().max().item() < 1e-4
    # Nonzero carried state also tests state propagation across chunk boundaries.
    prepared = mixer._prepare(x)
    state = torch.randn(2, 2, 8, 8) * 0.1
    cy, cs = mixer._chunkwise(*prepared, initial_state=state)
    ry, rs = mixer._recurrent(*prepared, initial_state=state)
    assert (cy - ry).abs().max().item() < 1e-4
    assert (cs - rs).abs().max().item() < 1e-4


@pytest.mark.parametrize("chunk_size", [33, 64])
def test_kda_rejects_unsafe_chunk_size(chunk_size):
    with pytest.raises(ValueError, match="KDA chunk_size"):
        linear_config("kda", chunk_size=chunk_size).validate()


@pytest.mark.parametrize("kind", ["deltanet", "gdn", "kda"])
@pytest.mark.parametrize("beta_max", [2.0, 2.01, 3.0])
def test_beta_guard_rejects_reflection_boundary(kind, beta_max):
    with pytest.raises(ValueError, match="beta_max"):
        linear_config(kind, beta_max=beta_max).validate()


def test_safe_kda_defaults_and_boundary():
    config = linear_config("kda")
    assert config.chunk_size == 16 and config.beta_max == 1.95
    assert config.kda_log_decay_floor == -5.0
    config.with_updates(chunk_size=32).validate()


@pytest.mark.parametrize("kind", LINEAR_TYPES)
def test_shortconv_default_placement(kind):
    config = linear_config(kind)
    assert config.conv_on_k and config.conv_on_v and not config.conv_on_q
    mixer = LinearAttentionMixer(config, 0, kind)
    assert set(mixer.convs) == {"k", "v"}


def test_shortconv_is_strictly_causal_in_values_and_gradients():
    torch.manual_seed(16)
    conv = CausalShortConv1d(4, kernel_size=4)
    x = torch.randn(2, 9, 4, requires_grad=True)
    changed = x.detach().clone()
    changed[:, 5:] += 100 * torch.randn_like(changed[:, 5:])
    y = conv(x)
    torch.testing.assert_close(y[:, :5], conv(changed)[:, :5], rtol=0, atol=0)
    y[:, :5].sum().backward()
    assert torch.count_nonzero(x.grad[:, 5:]) == 0
    assert x.grad[:, :5].abs().sum() > 0


@pytest.mark.parametrize("chunk_size", [1, 4, 16])
def test_mamba3_chunkwise_recurrent_fp32_parity_and_grads(chunk_size):
    torch.manual_seed(29)
    cfg = linear_config("mamba3", chunk_size=chunk_size)
    m_chunk = LinearAttentionMixer(cfg, 0, "mamba3")
    m_recur = LinearAttentionMixer(cfg, 0, "mamba3")
    m_recur.load_state_dict(m_chunk.state_dict())

    x_c = torch.randn(2, 11, 16, requires_grad=True)
    x_r = x_c.detach().clone().requires_grad_(True)

    cy, _, cextra = m_chunk.forward_chunkwise(x_c)
    ry, _, rextra = m_recur.forward_recurrent(x_r)
    assert (cy - ry).abs().max().item() < 1e-4
    assert (cextra["final_state"] - rextra["final_state"]).abs().max().item() < 1e-4

    cy.square().mean().backward()
    ry.square().mean().backward()
    assert (x_c.grad - x_r.grad).abs().max().item() < 1e-4
    for (name, p_c), (_, p_r) in zip(m_chunk.named_parameters(), m_recur.named_parameters()):
        if p_c.grad is not None or p_r.grad is not None:
            assert p_c.grad is not None and p_r.grad is not None, name
            assert (p_c.grad - p_r.grad).abs().max().item() < 1e-4, name
