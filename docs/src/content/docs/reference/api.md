---
title: Python API Reference
description: AST-extracted reference for MicroLM Lab top-level Python exports, serialization, eval interop, and diagnostics.
---

This reference is generated directly from repository source ASTs by `docs/scripts/generate.py`. Cold `import microlm_lab` triggers lazy resolution without eagerly importing `torch` or `numpy`.

## Top-Level Lazy Exports (`from microlm_lab import ...`)

| Symbol | Source Module | Summary |
|---|---|---|
| `LMConfig` | `microlm_lab.models.config` | Lazy top-level export |
| `ModularLM` | `microlm_lab.models.lm` | Lazy top-level export |
| `get_preset` | `microlm_lab.models.registry` | Lazy top-level export |
| `build_model` | `microlm_lab.models.registry` | Lazy top-level export |
| `list_presets` | `microlm_lab.models.registry` | Lazy top-level export |
| `discover_plugins` | `microlm_lab.models.plugins` | Lazy top-level export |
| `build_plugin_model` | `microlm_lab.models.plugins` | Lazy top-level export |
| `validate_plugin_contract` | `microlm_lab.models.plugins` | Lazy top-level export |
| `save_pretrained` | `microlm_lab.models.serialization` | Lazy top-level export |
| `load_pretrained` | `microlm_lab.models.serialization` | Lazy top-level export |
| `MicroLMEvalAdapter` | `microlm_lab.interop` | Lazy top-level export |
| `to_hf_config_dict` | `microlm_lab.interop` | Lazy top-level export |
| `audit_model_cost` | `microlm_lab.protocol.compute` | Lazy top-level export |
| `MonitorSuite` | `microlm_lab.diagnostics.monitors` | Lazy top-level export |
| `probe_logit_lens` | `microlm_lab.diagnostics.lenses` | Lazy top-level export |
| `probe_tuned_lens` | `microlm_lab.diagnostics.lenses` | Lazy top-level export |
| `probe_coda_lens` | `microlm_lab.diagnostics.lenses` | Lazy top-level export |
| `probe_jacobian_lens` | `microlm_lab.diagnostics.lenses` | Lazy top-level export |
| `diagnose_config` | `microlm_lab.checks.doctor` | Lazy top-level export |
| `check_determinism` | `microlm_lab.checks.doctor` | Lazy top-level export |

## Model Configuration, Serialization & Generation

| Symbol | Signature | Module | Summary |
|---|---|---|---|
| `LMConfig` | `class LMConfig` | `microlm_lab/models/config.py` | Composable configuration covering Axis 1–5 model structure & execution. |
| `LMConfig.to_dict` | `LMConfig.to_dict() -> dict[str, Any]` | `microlm_lab/models/config.py` | Serialize this configuration to a JSON-compatible dictionary. |
| `LMConfig.from_dict` | `LMConfig.from_dict(data: Mapping[str, Any]) -> LMConfig` | `microlm_lab/models/config.py` | Reconstruct an `LMConfig` (or `PluginConfig`) from a mapping. |
| `LMConfig.with_updates` | `LMConfig.with_updates(**kwargs: Any) -> LMConfig` | `microlm_lab/models/config.py` | Return a copy of this frozen configuration with updated fields. |
| `LMConfig.validate` | `LMConfig.validate() -> None` | `microlm_lab/models/config.py` | Validate configuration invariants and raise `ValueError` on invalid settings. |
| `get_preset` | `def get_preset(name: str, /, **overrides: Any) -> LMConfig` | `microlm_lab/models/registry.py` | Return a frozen configuration with validated caller overrides. |
| `build_model` | `def build_model(config_or_name: LMConfig \| str, **overrides: Any) -> ModularLM` | `microlm_lab/models/registry.py` | Construct a model from either a registered name or an explicit config. |
| `list_presets` | `def list_presets(family: str \| None = None) -> list[str]` | `microlm_lab/models/registry.py` | List preset names in stable alphabetical order, optionally by family. |
| `ModularLM` | `class ModularLM` | `microlm_lab/models/lm.py` | Composable causal language model combining attention, FFN, residual, loop, and memory axes. |
| `ModularLM.save_pretrained` | `ModularLM.save_pretrained(save_directory: str \| os.PathLike[str], *, safe_serialization: bool = True, metadata: Mapping[str, Any] \| None = None) -> Path` | `microlm_lab/models/lm.py` | Save model config, weights, and SHA-256 manifest atomically. |
| `ModularLM.from_pretrained` | `ModularLM.from_pretrained(pretrained_dir: str \| os.PathLike[str], *, device: str \| torch.device = 'cpu', dtype: torch.dtype \| None = None, verify_checksum: bool = True, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None) -> ModularLM` | `microlm_lab/models/lm.py` | Load a checksum-verified `ModularLM` saved by `save_pretrained`. |
| `ModularLM.generate` | `ModularLM.generate(input_ids: Tensor, *, attention_mask: Tensor \| None = None, max_new_tokens: int = 32, temperature: float = 1.0, top_k: int \| None = None, top_p: float \| None = None, eos_token_id: int \| None = None, seed: int \| None = None, use_cache: bool = True) -> Tensor` | `microlm_lab/models/lm.py` | Autoregressively decode continuation tokens from `input_ids`. |
| `ModularLM.parameter_groups_by_role` | `ModularLM.parameter_groups_by_role() -> dict[str, list[nn.Parameter]]` | `microlm_lab/models/lm.py` | Partition all model parameters into optimizer role buckets. |
| `ModularLM.count_params` | `ModularLM.count_params() -> dict[str, int]` | `microlm_lab/models/lm.py` | Count stored, per-token active, and untied active-depth equivalents. |
| `save_pretrained` | `def save_pretrained(model: ModularLM, save_directory: str \| os.PathLike[str], *, safe_serialization: bool = True, metadata: Mapping[str, Any] \| None = None) -> Path` | `microlm_lab/models/serialization.py` | Save a ModularLM config, weights, and SHA-256 manifest atomically. |
| `load_pretrained` | `def load_pretrained(pretrained_dir: str \| os.PathLike[str], *, device: str \| torch.device = 'cpu', dtype: torch.dtype \| None = None, verify_checksum: bool = True, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None) -> ModularLM` | `microlm_lab/models/serialization.py` | Load a ModularLM checkpoint saved by `save_pretrained`. |

## Method Plugins & Ecosystem Interoperability

| Symbol | Signature | Module | Summary |
|---|---|---|---|
| `PluginConfig` | `class PluginConfig` | `microlm_lab/models/plugins.py` | Retain non-core options in the config fingerprint, never in global state. |
| `discover_plugins` | `def discover_plugins(extra_paths: str \| os.PathLike[str] \| Iterable[str \| os.PathLike[str]] \| None = None, *, include_entry_points: bool = True) -> dict[str, dict[str, Any]]` | `microlm_lab/models/plugins.py` | Read declarations without importing packages; reject ambiguous names. |
| `discover_plugin_errors` | `def discover_plugin_errors() -> list[dict[str, str]]` | `microlm_lab/models/plugins.py` | Return discovery errors recorded for unresolved `microlm_lab.methods` entry points. |
| `load_plugin` | `def load_plugin(name: str, *, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None) -> SimpleNamespace` | `microlm_lab/models/plugins.py` | Import and cache hooks from one explicitly selected plugin. |
| `apply_plugin` | `def apply_plugin(model_or_config: LMConfig \| ModularLM, name: str, /, *, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None, **options: Any) -> LMConfig \| ModularLM` | `microlm_lab/models/plugins.py` | Configure an LMConfig, or install hooks on a structurally compatible model. |
| `build_plugin_model` | `def build_plugin_model(name: str, /, config: LMConfig \| None = None, *, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None, **overrides: Any) -> ModularLM` | `microlm_lab/models/plugins.py` | Build a method without requiring registration in shared core files. |
| `validate_plugin_contract` | `def validate_plugin_contract(name: str, *, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None) -> dict` | `microlm_lab/models/plugins.py` | Exercise shell shape, optimizer partition, fake backward and causal prefixes. |
| `MicroLMEvalAdapter` | `class MicroLMEvalAdapter` | `microlm_lab/interop/lm_eval_adapter.py` | Zero-hard-dependency EleutherAI `lm-evaluation-harness` compatible wrapper. |
| `MicroLMEvalAdapter.from_pretrained` | `MicroLMEvalAdapter.from_pretrained(pretrained_dir: str \| os.PathLike[str], *, tokenizer: TokenizerLike \| str \| os.PathLike[str] \| None = None, tokenizer_backend: str \| None = None, device: str \| torch.device = 'cpu', dtype: torch.dtype \| None = None, verify_checksum: bool = True, batch_size: int = 1, max_gen_toks: int = 64, max_length: int \| None = None, rolling_stride: int \| None = None) -> MicroLMEvalAdapter` | `microlm_lab/interop/lm_eval_adapter.py` | Load a `save_pretrained` checkpoint and wrap it in `MicroLMEvalAdapter`. |
| `MicroLMEvalAdapter.create_from_arg_string` | `MicroLMEvalAdapter.create_from_arg_string(arg_string: str, additional_config: dict[str, Any] \| None = None) -> MicroLMEvalAdapter` | `microlm_lab/interop/lm_eval_adapter.py` | Construct an adapter from an `lm_eval`-style `key=value,...` argument string. |
| `MicroLMEvalAdapter.loglikelihood` | `MicroLMEvalAdapter.loglikelihood(requests: Iterable[Any]) -> list[tuple[float, bool]]` | `microlm_lab/interop/lm_eval_adapter.py` | Score conditional `(context, continuation)` log-likelihoods and exact greedy match. |
| `MicroLMEvalAdapter.loglikelihood_rolling` | `MicroLMEvalAdapter.loglikelihood_rolling(requests: Iterable[Any]) -> list[float]` | `microlm_lab/interop/lm_eval_adapter.py` | Score full-text log-likelihood using sliding context windows preserving up to `max_length` tokens. |
| `MicroLMEvalAdapter.generate_until` | `MicroLMEvalAdapter.generate_until(requests: Iterable[Any]) -> list[str]` | `microlm_lab/interop/lm_eval_adapter.py` | Generate continuations up to stop strings using batched execution when kwargs match. |
| `MicroLMEvalAdapter.to_hf_config` | `MicroLMEvalAdapter.to_hf_config() -> Any` | `microlm_lab/interop/lm_eval_adapter.py` | Export the wrapped model's configuration as a `transformers.PretrainedConfig`. |
| `to_hf_config` | `def to_hf_config(config: LMConfig) -> Any` | `microlm_lab/interop/lm_eval_adapter.py` | Export an `LMConfig` as a `transformers.PretrainedConfig` when `transformers` is installed. |
| `to_hf_config_dict` | `def to_hf_config_dict(config: LMConfig) -> dict[str, Any]` | `microlm_lab/interop/lm_eval_adapter.py` | Export an `LMConfig` into a HuggingFace-style config dictionary. |

## Compute Protocol, Diagnostics & Determinism Checks

| Symbol | Signature | Module | Summary |
|---|---|---|---|
| `audit_model_cost` | `def audit_model_cost(config: LMConfig, seq_len: int \| None = None, batch_size: int = 1, optimizer_step_tokens: int \| None = None) -> dict[str, Any]` | `microlm_lab/protocol/compute.py` | Return an isolated graph proof, amortizing updates after trace caching. |
| `calibrate_to_anchor` | `def calibrate_to_anchor(config: LMConfig, anchor_flops_per_token: float, tolerance: float = 0.01, step: int \| None = None, min_mult: float \| None = None, max_mult: float \| None = None, optimizer_step_tokens: int \| None = None, optimizer: str = 'muon_hybrid', cost_mode: Literal['executed', 'algorithmic'] = 'executed') -> tuple[LMConfig, dict[str, Any]]` | `microlm_lab/protocol/calibrate.py` | Calibrate only FFN/MoE width so FLOPs/token match the anchor within tolerance. |
| `admit_config` | `def admit_config(config: LMConfig, anchor_flops_per_token: float, protocol: Protocol, optimizer_step_tokens: int \| None = None) -> dict[str, Any]` | `microlm_lab/protocol/calibrate.py` | Check whether `config` satisfies `protocol` constraints and anchor FLOPs tolerance. |
| `calibrate_triple_aligned` | `def calibrate_triple_aligned(config: LMConfig, anchor_audit: dict[str, Any], tolerance: float = 0.02, optimizer_step_tokens: int \| None = None, *, step: int \| None = None, min_mult: float \| None = None, max_mult: float \| None = None, optimizer: str = 'muon_hybrid', cost_mode: Literal['executed', 'algorithmic'] = 'executed') -> tuple[LMConfig, dict[str, Any]]` | `microlm_lab/protocol/calibrate.py` | Calibrate compute to anchor and report SMELT triple-alignment gaps (FLOPs, Params, Cache). |
| `MonitorSuite` | `class MonitorSuite` | `microlm_lab/diagnostics/monitors/suite.py` | Context manager attaching one or more specialist read-only monitors to a model. |
| `probe_logit_lens` | `def probe_logit_lens(model: nn.Module, input_ids: Tensor, *, top_k: int = 5, targets: Tensor \| None = None) -> dict[str, Any]` | `microlm_lab/diagnostics/lenses.py` | Run direct unembedding LogitLens across every executed block slot. |
| `fit_tuned_lens` | `def fit_tuned_lens(model: nn.Module, input_batches: Iterable[Tensor \| dict[str, Any]], *, steps: int = 40, lr: float = 0.01, weight_decay: float = 0.0001, rank: int \| None = None) -> tuple[TunedLens, dict[str, Any]]` | `microlm_lab/diagnostics/lenses.py` | Freeze model weights and fit per-slot TunedLens translators by minimizing KL(p_final \|\| p_layer). |
| `probe_tuned_lens` | `def probe_tuned_lens(model: nn.Module, tuned_lens: TunedLens, input_ids: Tensor, *, top_k: int = 5, targets: Tensor \| None = None) -> dict[str, Any]` | `microlm_lab/diagnostics/lenses.py` | Probe every executed slot using fitted TunedLens translators. |
| `probe_coda_lens` | `def probe_coda_lens(model: nn.Module, input_ids: Tensor, *, top_k: int = 5, targets: Tensor \| None = None, return_pass_logits: bool = False) -> dict[str, Any]` | `microlm_lab/diagnostics/lenses.py` | Evaluate Coda early-exit readouts across every core loop pass. |
| `probe_jacobian_lens` | `def probe_jacobian_lens(model: nn.Module, input_ids: Tensor, *, position: int = -1, top_k: int = 5, target_token_ids: Iterable[int] \| None = None, verify_finite_diff: bool = False, eps: float = 0.0001) -> dict[str, Any]` | `microlm_lab/diagnostics/lenses.py` | Compute real-model JLens exact VJP sensitivities and directional pushes per execution slot. |
| `diagnose_config` | `def diagnose_config(config: LMConfig) -> list[dict[str, Any]]` | `microlm_lab/checks/doctor.py` | Inspect an LMConfig for known silent traps and ordering/stability hazards. |
| `check_determinism` | `def check_determinism(preset: str = 'dense_gqa', *, seed: int = 2026, seq_len: int = 16, require_safetensors: bool = False) -> dict[str, Any]` | `microlm_lab/checks/doctor.py` | Verify seeded forward/backward determinism and checkpoint round-trip parity. |
| `check_determinism_suite` | `def check_determinism_suite(presets: Sequence[str] = DEFAULT_DETERMINISM_SUITE, *, seed: int = 2026, seq_len: int = 16, require_safetensors: bool = False) -> dict[str, Any]` | `microlm_lab/checks/doctor.py` | Verify determinism across representative dense, linear, MoE, and looped presets. |
| `run_doctor` | `def run_doctor(*, preset: str \| None = None, config_path: Path \| None = None, check_all: bool = False, root: Path \| None = None, include_external_plugins: bool = False) -> dict[str, Any]` | `microlm_lab/checks/doctor.py` | Run environment checks, config trap linting, and public-hygiene verification. |
| `check_public_repo` | `def check_public_repo(root: str \| os.PathLike[str] = '.') -> dict[str, Any]` | `microlm_lab/checks/public.py` | Check tracked and nonignored project text, or all project text without Git. |
