"""Tests for safetensors serialization, ModularLM.generate, lm-eval interop, and doctor --determinism."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from tinyarch_lab import (
    LMConfig,
    ModularLM,
    TinyArchEvalAdapter,
    build_model,
    check_determinism,
    get_preset,
    load_pretrained,
    save_pretrained,
    to_hf_config_dict,
)
from tinyarch_lab.checks.doctor import check_determinism as doctor_check_determinism
from tinyarch_lab.models.serialization import MANIFEST_FILENAME, SAFETENSORS_FILENAME


@dataclass
class _DummyInstance:
    args: tuple


def test_top_level_cold_import_is_torch_free() -> None:
    code = (
        "import sys, tinyarch_lab\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "for sym in ['save_pretrained', 'load_pretrained', 'TinyArchEvalAdapter', 'check_determinism', 'discover_plugins']:\n"
        "    assert sym in tinyarch_lab.__all__\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_save_and_load_pretrained_safetensors_and_tied_weights(tmp_path: Path) -> None:
    cfg = get_preset(
        "dense_gqa",
        vocab_size=64,
        seq_len=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff=64,
        tie_embeddings=True,
    )
    model = build_model(cfg).eval()
    save_dir = tmp_path / "dense_ckpt"
    out_path = model.save_pretrained(save_dir, safe_serialization=True, metadata={"note": "unit-test"})
    assert out_path == save_dir.resolve()
    assert (save_dir / SAFETENSORS_FILENAME).is_file()
    assert (save_dir / MANIFEST_FILENAME).is_file()

    reloaded = ModularLM.from_pretrained(save_dir, verify_checksum=True)
    assert reloaded.config.fingerprint == cfg.fingerprint
    assert reloaded.lm_head.weight is reloaded.token_embedding.weight

    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        assert torch.equal(model(ids)["logits"], reloaded(ids)["logits"])


def test_renamed_non_plugin_roundtrip_and_manifest_plugin_honor(tmp_path: Path) -> None:
    cfg = get_preset(
        "dense_gqa",
        name="ttt_e2e",
        vocab_size=64,
        seq_len=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff=64,
    )
    assert cfg.plugin == ""
    serialized = cfg.to_dict()
    assert serialized.get("plugin") == ""
    assert LMConfig.from_dict(serialized).plugin == ""
    assert LMConfig.from_dict({"name": "ttt_e2e"}).plugin == "ttt_e2e"

    model = build_model(cfg).eval()
    ckpt = tmp_path / "renamed_non_plugin"
    model.save_pretrained(ckpt, safe_serialization=True)
    reloaded = load_pretrained(ckpt)
    assert reloaded.config.name == "ttt_e2e"
    assert reloaded.config.plugin == ""
    assert reloaded.config.fingerprint == cfg.fingerprint

    # Legacy/stripped config.json without "plugin" still honors manifest["plugin"].
    cfg_path = ckpt / "config.json"
    stripped = json.loads(cfg_path.read_text(encoding="utf-8"))
    stripped.pop("plugin", None)
    cfg_path.write_text(json.dumps(stripped), encoding="utf-8")
    reloaded_manifest = load_pretrained(ckpt)
    assert reloaded_manifest.config.plugin == ""


def test_interop_cold_import_is_torch_free() -> None:
    code = (
        "import sys, tinyarch_lab.interop\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "for sym in ['TinyArchEvalAdapter', 'to_hf_config', 'to_hf_config_dict']:\n"
        "    assert sym in tinyarch_lab.interop.__all__\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_save_and_load_pretrained_plugin_and_torch_fallback(tmp_path: Path) -> None:
    cfg = get_preset(
        "simplehc", vocab_size=64, seq_len=16, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=8, d_ff=64
    )
    model = build_model(cfg).eval()
    st_dir = tmp_path / "plugin_st"
    save_pretrained(model, st_dir, safe_serialization=True)
    reloaded_st = load_pretrained(st_dir)
    assert reloaded_st.config.plugin == "simplehc"

    pt_dir = tmp_path / "plugin_pt"
    save_pretrained(model, pt_dir, safe_serialization=False)
    reloaded_pt = load_pretrained(pt_dir)

    ids = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        expected = model(ids)["logits"]
        assert torch.equal(expected, reloaded_st(ids)["logits"])
        assert torch.equal(expected, reloaded_pt(ids)["logits"])


def test_load_pretrained_rejects_tampering_and_path_traversal(tmp_path: Path) -> None:
    model = build_model(
        get_preset(
            "dense_gqa", vocab_size=64, seq_len=16, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=8, d_ff=64
        )
    ).eval()
    ckpt = tmp_path / "ckpt"
    model.save_pretrained(ckpt, safe_serialization=True)

    # Tamper weights after writing manifest.
    weights_path = ckpt / SAFETENSORS_FILENAME
    raw = bytearray(weights_path.read_bytes())
    raw[-1] ^= 0xFF
    weights_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ModularLM.from_pretrained(ckpt, verify_checksum=True)

    # Path traversal in weights_file rejected.
    manifest_path = ckpt / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["weights_file"] = "../escape.safetensors"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="without path separators"):
        ModularLM.from_pretrained(ckpt, verify_checksum=False)


def test_modular_lm_generate_modes_and_eos_stop() -> None:
    cfg = LMConfig(vocab_size=64, seq_len=8, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=8, d_ff=64)
    model = build_model(cfg).train()
    prompt = torch.randint(0, 64, (2, 4))

    assert model.generate(prompt, max_new_tokens=0).shape == (2, 4)
    assert model.training is True

    greedy_a = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    greedy_b = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    assert greedy_a.shape == (2, 10)  # Also exercises sliding window past seq_len=8.
    assert torch.equal(greedy_a, greedy_b)
    assert model.training is True

    sampled_a = model.generate(prompt, max_new_tokens=5, temperature=0.9, top_k=12, top_p=0.9, seed=123)
    sampled_b = model.generate(prompt, max_new_tokens=5, temperature=0.9, top_k=12, top_p=0.9, seed=123)
    assert torch.equal(sampled_a, sampled_b)

    with torch.no_grad():
        eos_tok = int(model(prompt[:1])["logits"][0, -1].argmax().item())
    eos_out = model.generate(prompt[:1], max_new_tokens=10, temperature=0.0, eos_token_id=eos_tok)
    assert eos_out.shape == (1, 5)
    assert int(eos_out[0, -1]) == eos_tok


def test_lm_eval_adapter_and_hf_config_export(tmp_path: Path) -> None:
    cfg = get_preset(
        "dense_gqa", vocab_size=259, seq_len=24, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=8, d_ff=64
    )
    hf_dict = to_hf_config_dict(cfg)
    assert hf_dict["model_type"] == "tinyarch_lab"
    assert hf_dict["tinyarch_fingerprint"] == cfg.fingerprint

    model = build_model(cfg).eval()
    ckpt = tmp_path / "eval_ckpt"
    model.save_pretrained(ckpt, safe_serialization=True)

    adapter = TinyArchEvalAdapter.create_from_arg_string(f"pretrained={ckpt},batch_size=2,max_gen_toks=8")
    assert adapter.eot_token_id == 257
    assert adapter.max_length == 24

    ll = adapter.loglikelihood([("Hello", " world"), _DummyInstance(args=("Question:", " answer"))])
    assert len(ll) == 2
    assert all(isinstance(score, float) and isinstance(is_greedy, bool) and score <= 0.0 for score, is_greedy in ll)

    rolling = adapter.loglikelihood_rolling([("Deterministic byte rolling likelihood test.",)])
    assert len(rolling) == 1 and rolling[0] <= 0.0

    gens = adapter.generate_until([("Prompt:", {"until": ["\n"], "max_gen_toks": 4, "temperature": 0.0})])
    assert len(gens) == 1 and isinstance(gens[0], str)


def test_modular_lm_generate_kv_cache_and_attention_mask() -> None:
    for preset in ("dense_gqa", "dense_mha"):
        cfg = get_preset(
            preset,
            vocab_size=64,
            seq_len=12,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=4 if preset == "dense_mha" else 2,
            head_dim=8,
            d_ff=64,
        )
        torch.manual_seed(11)
        model = build_model(cfg).eval()
        prompt = torch.randint(0, 64, (2, 5))

        cached_greedy = model.generate(prompt, max_new_tokens=9, temperature=0.0, use_cache=True)
        uncached_greedy = model.generate(prompt, max_new_tokens=9, temperature=0.0, use_cache=False)
        assert torch.equal(cached_greedy, uncached_greedy)

        cached_sample = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=8, seed=99, use_cache=True)
        uncached_sample = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=8, seed=99, use_cache=False)
        assert torch.equal(cached_sample, uncached_sample)

        # Left-padded and right-padded batch prompts match unpadded single-sequence generation.
        seq_short = torch.tensor([[1, 2, 3]], dtype=torch.long)
        seq_long = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.long)
        exp_short = model.generate(seq_short, max_new_tokens=4, temperature=0.0, use_cache=False)[:, 3:]
        exp_long = model.generate(seq_long, max_new_tokens=4, temperature=0.0, use_cache=False)[:, 5:]

        left_padded = torch.tensor([[0, 0, 1, 2, 3], [4, 5, 6, 7, 8]], dtype=torch.long)
        left_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.bool)
        for cache_flag in (True, False):
            left_out = model.generate(
                left_padded, attention_mask=left_mask, max_new_tokens=4, temperature=0.0, use_cache=cache_flag
            )
            assert torch.equal(left_out[0, 5:], exp_short[0])
            assert torch.equal(left_out[1, 5:], exp_long[0])

        right_padded = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]], dtype=torch.long)
        right_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        for cache_flag in (True, False):
            right_out = model.generate(
                right_padded, attention_mask=right_mask, max_new_tokens=4, temperature=0.0, use_cache=cache_flag
            )
            assert torch.equal(right_out[0, 5:], exp_short[0])
            assert torch.equal(right_out[1, 5:], exp_long[0])

    # Non-cacheable recurrent mixer (gdn) also respects attention_mask cleanly.
    gdn_cfg = get_preset("gdn", vocab_size=64, seq_len=12, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=8)
    gdn_model = build_model(gdn_cfg).eval()
    seq_a = torch.tensor([[2, 4, 6]], dtype=torch.long)
    exp_a = gdn_model.generate(seq_a, max_new_tokens=3, temperature=0.0)[:, 3:]
    batch_pad = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]], dtype=torch.long)
    batch_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.bool)
    out_gdn = gdn_model.generate(batch_pad, attention_mask=batch_mask, max_new_tokens=3, temperature=0.0)
    assert torch.equal(out_gdn[0, 4:], exp_a[0])


def test_lm_eval_adapter_batch_parity_rolling_args_and_hf_config(tmp_path: Path) -> None:
    cfg = get_preset(
        "dense_gqa", vocab_size=259, seq_len=16, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=8, d_ff=64
    )
    torch.manual_seed(5)
    model = build_model(cfg).eval()
    ckpt = tmp_path / "interop_ckpt"
    model.save_pretrained(ckpt, safe_serialization=True)

    adapter_b1 = TinyArchEvalAdapter.create_from_arg_string(
        f"pretrained={ckpt},dtype=float32,verify_checksum=true,batch_size=1,max_gen_toks=6,max_length=16,tokenizer_backend=byte"
    )
    adapter_b2 = TinyArchEvalAdapter.create_from_arg_string(
        f"pretrained={ckpt},dtype=float32,verify_checksum=false,batch_size=2,max_gen_toks=6,max_length=16,tokenizer_backend=byte"
    )

    ll_reqs = [("Short:", " ok"), ("A significantly longer context prefix:", " expected continuation")]
    scores_b1 = adapter_b1.loglikelihood(ll_reqs)
    scores_b2 = adapter_b2.loglikelihood(ll_reqs)
    for (s1, g1), (s2, g2) in zip(scores_b1, scores_b2):
        assert s1 == pytest.approx(s2, abs=1e-5)
        assert g1 == g2

    gen_reqs = [
        ("Hi:", {"until": ["\n"], "do_sample": False, "temperature": 0.9, "max_gen_toks": 4}),
        (
            "A much longer prompt for padding:",
            {"until": ["\n"], "do_sample": False, "temperature": 0.9, "max_gen_toks": 4},
        ),
    ]
    gen_b1 = adapter_b1.generate_until(gen_reqs)
    gen_b2 = adapter_b2.generate_until(gen_reqs)
    assert gen_b1 == gen_b2

    # Rolling window retains context across strides (changing stride/max_length uses full prefix).
    long_text = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    r1 = adapter_b1.loglikelihood_rolling([(long_text,)])[0]
    r2 = adapter_b2.loglikelihood_rolling([(long_text,)])[0]
    assert r1 == pytest.approx(r2, abs=1e-4)

    # Unknown arg_string key rejected.
    with pytest.raises(ValueError, match="Unknown arg_string keys"):
        TinyArchEvalAdapter.create_from_arg_string(f"pretrained={ckpt},bogus_flag=1")

    # Standard lm_eval additional_config keys (batch_size=None/'auto', max_batch_size) accepted safely.
    adapter_none = TinyArchEvalAdapter.create_from_arg_string(
        f"pretrained={ckpt}", additional_config={"batch_size": None, "max_batch_size": None}
    )
    assert adapter_none.batch_size == 1
    adapter_auto = TinyArchEvalAdapter.create_from_arg_string(
        f"pretrained={ckpt}", additional_config={"batch_size": "auto"}
    )
    assert adapter_auto.batch_size == 1
    adapter_capped = TinyArchEvalAdapter.create_from_arg_string(
        f"pretrained={ckpt},batch_size=8", additional_config={"max_batch_size": 4}
    )
    assert adapter_capped.batch_size == 4
    with pytest.raises(ValueError, match="Unknown additional_config keys"):
        TinyArchEvalAdapter.create_from_arg_string(f"pretrained={ckpt}", additional_config={"bogus_extra": 1})

    # Batched generate_until trims each row at its first eos_token_id BEFORE tok_decode.
    class _SpyEosTokenizer:
        vocab_size = 259
        eos_token_id = 257

        def __init__(self) -> None:
            self.decoded_calls: list[list[int]] = []

        def encode(self, text: str) -> list[int]:
            return list(text.encode("utf-8"))

        def decode(self, token_ids: list[int]) -> str:
            self.decoded_calls.append(list(token_ids))
            return "".join(
                "<eos>" if t == self.eos_token_id else chr(t) for t in token_ids if 32 <= t < 127 or t == 257
            )

    class _StubBatchGenModel(ModularLM):
        def __init__(self, stub_cfg: LMConfig) -> None:
            super().__init__(stub_cfg)

        def generate(self, input_ids: torch.Tensor, **kwargs: object) -> torch.Tensor:
            prompt_w = input_ids.shape[1]
            # Row 0 finishes early at step 1 (repeated trailing EOS=257); row 1 generates 3 chars then EOS=257.
            gen_rows = torch.tensor(
                [
                    [ord("A"), 257, 257, 257],
                    [ord("X"), ord("Y"), ord("Z"), 257],
                ],
                dtype=torch.long,
                device=input_ids.device,
            )
            assert input_ids.shape[0] == 2 and prompt_w >= 1
            return torch.cat((input_ids, gen_rows), dim=1)

    spy_tok = _SpyEosTokenizer()
    stub_adapter = TinyArchEvalAdapter(_StubBatchGenModel(cfg), tokenizer=spy_tok, batch_size=2, max_gen_toks=4)
    batch_texts = stub_adapter.generate_until([("p1", {"until": []}), ("p2", {"until": []})])
    assert batch_texts == ["A", "XYZ"]
    assert spy_tok.decoded_calls == [[ord("A")], [ord("X"), ord("Y"), ord("Z")]]

    # Out-of-range token IDs rejected in tok_encode.
    class _BadTok:
        vocab_size = 500

        def encode(self, _text: str) -> list[int]:
            return [1, 400]

        def decode(self, token_ids: list[int]) -> str:
            return str(token_ids)

    bad_adapter = TinyArchEvalAdapter(model, tokenizer=_BadTok())
    with pytest.raises(ValueError, match="outside model vocab_size"):
        bad_adapter.tok_encode("oops")

    # Optional transformers PretrainedConfig export.
    transformers = pytest.importorskip("transformers")
    hf_obj = adapter_b1.to_hf_config()
    assert isinstance(hf_obj, transformers.PretrainedConfig)
    assert hf_obj.model_type == "tinyarch_lab"


def test_lm_eval_conditional_registration_when_lm_eval_present() -> None:
    code = (
        "import sys, types\n"
        "lm_eval_mod = types.ModuleType('lm_eval')\n"
        "api_mod = types.ModuleType('lm_eval.api')\n"
        "model_mod = types.ModuleType('lm_eval.api.model')\n"
        "reg_mod = types.ModuleType('lm_eval.api.registry')\n"
        "class FakeLM:\n"
        "    def __init__(self):\n"
        "        self._inited = True\n"
        "registered = {}\n"
        "def register_model(name):\n"
        "    def deco(cls):\n"
        "        registered[name] = cls\n"
        "        return cls\n"
        "    return deco\n"
        "model_mod.LM = FakeLM\n"
        "reg_mod.register_model = register_model\n"
        "sys.modules['lm_eval'] = lm_eval_mod\n"
        "sys.modules['lm_eval.api'] = api_mod\n"
        "sys.modules['lm_eval.api.model'] = model_mod\n"
        "sys.modules['lm_eval.api.registry'] = reg_mod\n"
        "from tinyarch_lab.interop.lm_eval_adapter import TinyArchEvalAdapter\n"
        "assert issubclass(TinyArchEvalAdapter, FakeLM)\n"
        "assert registered.get('tinyarch_lab') is TinyArchEvalAdapter\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_doctor_determinism_api_and_cli() -> None:
    report = doctor_check_determinism(preset="dense_gqa", seed=42)
    assert report["schema"] == "tinyarch-lab-determinism-v1"
    assert report["passed"] is True
    assert report is not None and check_determinism(preset="gdn", seed=42)["passed"] is True

    proc = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", "doctor", "--determinism", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_report = json.loads(proc.stdout)
    assert cli_report["passed"] is True
    assert cli_report["roundtrip_logits_exact"] is True
    assert cli_report["generate_exact"] is True
