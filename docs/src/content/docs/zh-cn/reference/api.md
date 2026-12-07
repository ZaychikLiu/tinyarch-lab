---
title: Python API 参考手册
description: 从 TinyArch Lab 源码 AST 自动提取的顶层公共 API、模型序列化、评估适配器与审计诊断接口索引。
---

本页面由 `docs/scripts/generate.py` 直接解析仓库源码 AST 自动生成（零 `torch` 运行时依赖）。冷导入 `import tinyarch_lab` 保持零 `torch` / `numpy` 开销。

## 顶层延迟导出 (`from tinyarch_lab import ...`)

| 符号 | 源模块 | 说明 |
|---|---|---|
| `LMConfig` | `tinyarch_lab.models.config` | 延迟导出公共入口 |
| `ModularLM` | `tinyarch_lab.models.lm` | 延迟导出公共入口 |
| `get_preset` | `tinyarch_lab.models.registry` | 延迟导出公共入口 |
| `build_model` | `tinyarch_lab.models.registry` | 延迟导出公共入口 |
| `list_presets` | `tinyarch_lab.models.registry` | 延迟导出公共入口 |
| `discover_plugins` | `tinyarch_lab.models.plugins` | 延迟导出公共入口 |
| `build_plugin_model` | `tinyarch_lab.models.plugins` | 延迟导出公共入口 |
| `validate_plugin_contract` | `tinyarch_lab.models.plugins` | 延迟导出公共入口 |
| `save_pretrained` | `tinyarch_lab.models.serialization` | 延迟导出公共入口 |
| `load_pretrained` | `tinyarch_lab.models.serialization` | 延迟导出公共入口 |
| `TinyArchEvalAdapter` | `tinyarch_lab.interop` | 延迟导出公共入口 |
| `to_hf_config_dict` | `tinyarch_lab.interop` | 延迟导出公共入口 |
| `audit_model_cost` | `tinyarch_lab.protocol.compute` | 延迟导出公共入口 |
| `MonitorSuite` | `tinyarch_lab.diagnostics.monitors` | 延迟导出公共入口 |
| `probe_logit_lens` | `tinyarch_lab.diagnostics.lenses` | 延迟导出公共入口 |
| `probe_tuned_lens` | `tinyarch_lab.diagnostics.lenses` | 延迟导出公共入口 |
| `probe_coda_lens` | `tinyarch_lab.diagnostics.lenses` | 延迟导出公共入口 |
| `probe_jacobian_lens` | `tinyarch_lab.diagnostics.lenses` | 延迟导出公共入口 |
| `diagnose_config` | `tinyarch_lab.checks.doctor` | 延迟导出公共入口 |
| `check_determinism` | `tinyarch_lab.checks.doctor` | 延迟导出公共入口 |

## 模型配置、安全序列化与自回归生成

| 符号 | 签名 | 源文件 | 说明 |
|---|---|---|---|
| `LMConfig` | `class LMConfig` | `tinyarch_lab/models/config.py` | 覆盖第 1–5 轴模型结构与执行约束的可组合配置。 |
| `LMConfig.to_dict` | `LMConfig.to_dict() -> dict[str, Any]` | `tinyarch_lab/models/config.py` | 将当前配置序列化为兼容 JSON 的字典。 |
| `LMConfig.from_dict` | `LMConfig.from_dict(data: Mapping[str, Any]) -> LMConfig` | `tinyarch_lab/models/config.py` | 从映射字典重建 `LMConfig`（或 `PluginConfig`）实例。 |
| `LMConfig.with_updates` | `LMConfig.with_updates(**kwargs: Any) -> LMConfig` | `tinyarch_lab/models/config.py` | 返回更新指定字段后的冻结配置副本。 |
| `LMConfig.validate` | `LMConfig.validate() -> None` | `tinyarch_lab/models/config.py` | 校验配置不变量，若设置非法则抛出 `ValueError`。 |
| `get_preset` | `def get_preset(name: str, /, **overrides: Any) -> LMConfig` | `tinyarch_lab/models/registry.py` | 返回经合法性校验与覆盖合并的冻结配置。 |
| `build_model` | `def build_model(config_or_name: LMConfig \| str, **overrides: Any) -> ModularLM` | `tinyarch_lab/models/registry.py` | 根据已注册预设名或显式配置对象构建模型。 |
| `list_presets` | `def list_presets(family: str \| None = None) -> list[str]` | `tinyarch_lab/models/registry.py` | 按稳定字母顺序返回预设名称列表（可按家族筛选）。 |
| `ModularLM` | `class ModularLM` | `tinyarch_lab/models/lm.py` | 组合注意力、前馈、残差、循环与记忆轴的可组合因果语言模型。 |
| `ModularLM.save_pretrained` | `ModularLM.save_pretrained(save_directory: str \| os.PathLike[str], *, safe_serialization: bool = True, metadata: Mapping[str, Any] \| None = None) -> Path` | `tinyarch_lab/models/lm.py` | 原子写入模型配置、权重文件与 SHA-256 校验清单。 |
| `ModularLM.from_pretrained` | `ModularLM.from_pretrained(pretrained_dir: str \| os.PathLike[str], *, device: str \| torch.device = 'cpu', dtype: torch.dtype \| None = None, verify_checksum: bool = True, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None) -> ModularLM` | `tinyarch_lab/models/lm.py` | 加载由 `save_pretrained` 保存并经校验和验证的 `ModularLM`。 |
| `ModularLM.generate` | `ModularLM.generate(input_ids: Tensor, *, attention_mask: Tensor \| None = None, max_new_tokens: int = 32, temperature: float = 1.0, top_k: int \| None = None, top_p: float \| None = None, eos_token_id: int \| None = None, seed: int \| None = None, use_cache: bool = True) -> Tensor` | `tinyarch_lab/models/lm.py` | 基于 `input_ids` 自回归解码续写 Token 序列。 |
| `ModularLM.parameter_groups_by_role` | `ModularLM.parameter_groups_by_role() -> dict[str, list[nn.Parameter]]` | `tinyarch_lab/models/lm.py` | 将全部模型参数按优化器角色桶进行划分。 |
| `ModularLM.count_params` | `ModularLM.count_params() -> dict[str, int]` | `tinyarch_lab/models/lm.py` | 统计存储参数量、单 Token 激活参数量及等效展开深度参数量。 |
| `save_pretrained` | `def save_pretrained(model: ModularLM, save_directory: str \| os.PathLike[str], *, safe_serialization: bool = True, metadata: Mapping[str, Any] \| None = None) -> Path` | `tinyarch_lab/models/serialization.py` | 原子写入 ModularLM 配置、权重与 SHA-256 校验清单。 |
| `load_pretrained` | `def load_pretrained(pretrained_dir: str \| os.PathLike[str], *, device: str \| torch.device = 'cpu', dtype: torch.dtype \| None = None, verify_checksum: bool = True, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None) -> ModularLM` | `tinyarch_lab/models/serialization.py` | 加载由 `save_pretrained` 保存的 ModularLM 检查点。 |

## 方法插件发现与生态互操作

| 符号 | 签名 | 源文件 | 说明 |
|---|---|---|---|
| `PluginConfig` | `class PluginConfig` | `tinyarch_lab/models/plugins.py` | 将非核心插件选项保留在配置指纹中，而非全局状态。 |
| `discover_plugins` | `def discover_plugins(extra_paths: str \| os.PathLike[str] \| Iterable[str \| os.PathLike[str]] \| None = None, *, include_entry_points: bool = True) -> dict[str, dict[str, Any]]` | `tinyarch_lab/models/plugins.py` | 在不导入插件包的情况下读取声明并拒绝重名冲突。 |
| `discover_plugin_errors` | `def discover_plugin_errors() -> list[dict[str, str]]` | `tinyarch_lab/models/plugins.py` | 返回因未解析 `tinyarch_lab.methods` 入口点而记录的插件发现错误。 |
| `load_plugin` | `def load_plugin(name: str, *, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None) -> SimpleNamespace` | `tinyarch_lab/models/plugins.py` | 按显式选择的插件名导入并缓存其扩展钩子。 |
| `apply_plugin` | `def apply_plugin(model_or_config: LMConfig \| ModularLM, name: str, /, *, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None, **options: Any) -> LMConfig \| ModularLM` | `tinyarch_lab/models/plugins.py` | 为 LMConfig 写入插件配置，或向结构兼容模型挂载钩子。 |
| `build_plugin_model` | `def build_plugin_model(name: str, /, config: LMConfig \| None = None, *, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None, **overrides: Any) -> ModularLM` | `tinyarch_lab/models/plugins.py` | 无需修改共享核心注册表即可构建插件方法模型。 |
| `validate_plugin_contract` | `def validate_plugin_contract(name: str, *, extra_paths: Sequence[str \| Path] \| str \| os.PathLike[str] \| None = None) -> dict` | `tinyarch_lab/models/plugins.py` | 全面校验外壳形状、优化器分组、伪反向与因果前缀不变性。 |
| `TinyArchEvalAdapter` | `class TinyArchEvalAdapter` | `tinyarch_lab/interop/lm_eval_adapter.py` | 零硬依赖的 EleutherAI `lm-evaluation-harness` 兼容评测适配器。 |
| `TinyArchEvalAdapter.from_pretrained` | `TinyArchEvalAdapter.from_pretrained(pretrained_dir: str \| os.PathLike[str], *, tokenizer: TokenizerLike \| str \| os.PathLike[str] \| None = None, tokenizer_backend: str \| None = None, device: str \| torch.device = 'cpu', dtype: torch.dtype \| None = None, verify_checksum: bool = True, batch_size: int = 1, max_gen_toks: int = 64, max_length: int \| None = None, rolling_stride: int \| None = None) -> TinyArchEvalAdapter` | `tinyarch_lab/interop/lm_eval_adapter.py` | 加载由 `save_pretrained` 保存的检查点并封装为 `TinyArchEvalAdapter`。 |
| `TinyArchEvalAdapter.create_from_arg_string` | `TinyArchEvalAdapter.create_from_arg_string(arg_string: str, additional_config: dict[str, Any] \| None = None) -> TinyArchEvalAdapter` | `tinyarch_lab/interop/lm_eval_adapter.py` | 从 `lm_eval` 风格的 `key=value,...` 参数字符串构造评测适配器。 |
| `TinyArchEvalAdapter.loglikelihood` | `TinyArchEvalAdapter.loglikelihood(requests: Iterable[Any]) -> list[tuple[float, bool]]` | `tinyarch_lab/interop/lm_eval_adapter.py` | 计算条件 `(context, continuation)` 对数似然得分与精确贪心匹配。 |
| `TinyArchEvalAdapter.loglikelihood_rolling` | `TinyArchEvalAdapter.loglikelihood_rolling(requests: Iterable[Any]) -> list[float]` | `tinyarch_lab/interop/lm_eval_adapter.py` | 使用最多保留 `max_length` 上下文 Token 的滑动窗口计算全文对数似然。 |
| `TinyArchEvalAdapter.generate_until` | `TinyArchEvalAdapter.generate_until(requests: Iterable[Any]) -> list[str]` | `tinyarch_lab/interop/lm_eval_adapter.py` | 在生成参数一致时批量执行直至命中止符的文本续写生成。 |
| `TinyArchEvalAdapter.to_hf_config` | `TinyArchEvalAdapter.to_hf_config() -> Any` | `tinyarch_lab/interop/lm_eval_adapter.py` | 将所封装模型的配置导出为 `transformers.PretrainedConfig`。 |
| `to_hf_config` | `def to_hf_config(config: LMConfig) -> Any` | `tinyarch_lab/interop/lm_eval_adapter.py` | 在已安装 `transformers` 时将 `LMConfig` 导出为 `transformers.PretrainedConfig`。 |
| `to_hf_config_dict` | `def to_hf_config_dict(config: LMConfig) -> dict[str, Any]` | `tinyarch_lab/interop/lm_eval_adapter.py` | 将 `LMConfig` 导出为 HuggingFace 风格的配置字典。 |

## 算力协议、机理诊断与确定性校验

| 符号 | 签名 | 源文件 | 说明 |
|---|---|---|---|
| `audit_model_cost` | `def audit_model_cost(config: LMConfig, seq_len: int \| None = None, batch_size: int = 1, optimizer_step_tokens: int \| None = None) -> dict[str, Any]` | `tinyarch_lab/protocol/compute.py` | 返回隔离的 FakeTensor 计算图成本证明（含缓存摊销）。 |
| `calibrate_to_anchor` | `def calibrate_to_anchor(config: LMConfig, anchor_flops_per_token: float, tolerance: float = 0.01, step: int \| None = None, min_mult: float \| None = None, max_mult: float \| None = None, optimizer_step_tokens: int \| None = None, optimizer: str = 'muon_hybrid', cost_mode: Literal['executed', 'algorithmic'] = 'executed') -> tuple[LMConfig, dict[str, Any]]` | `tinyarch_lab/protocol/calibrate.py` | 仅校准 FFN/MoE 宽度，使单 Token FLOPs 在容差内对齐锚点。 |
| `admit_config` | `def admit_config(config: LMConfig, anchor_flops_per_token: float, protocol: Protocol, optimizer_step_tokens: int \| None = None) -> dict[str, Any]` | `tinyarch_lab/protocol/calibrate.py` | 检查 `config` 是否满足 `protocol` 约束及锚点算力容差。 |
| `calibrate_triple_aligned` | `def calibrate_triple_aligned(config: LMConfig, anchor_audit: dict[str, Any], tolerance: float = 0.02, optimizer_step_tokens: int \| None = None, *, step: int \| None = None, min_mult: float \| None = None, max_mult: float \| None = None, optimizer: str = 'muon_hybrid', cost_mode: Literal['executed', 'algorithmic'] = 'executed') -> tuple[LMConfig, dict[str, Any]]` | `tinyarch_lab/protocol/calibrate.py` | 将算力校准至锚点并报告 SMELT 三重对齐差距（算力、参数、缓存）。 |
| `MonitorSuite` | `class MonitorSuite` | `tinyarch_lab/diagnostics/monitors/suite.py` | 向模型挂载一个或多个只读专家监控探针的上下文管理器。 |
| `probe_logit_lens` | `def probe_logit_lens(model: nn.Module, input_ids: Tensor, *, top_k: int = 5, targets: Tensor \| None = None) -> dict[str, Any]` | `tinyarch_lab/diagnostics/lenses.py` | 在每个实际执行的模块槽位上运行直接反嵌入 LogitLens。 |
| `fit_tuned_lens` | `def fit_tuned_lens(model: nn.Module, input_batches: Iterable[Tensor \| dict[str, Any]], *, steps: int = 40, lr: float = 0.01, weight_decay: float = 0.0001, rank: int \| None = None) -> tuple[TunedLens, dict[str, Any]]` | `tinyarch_lab/diagnostics/lenses.py` | 冻结模型权重并通过最小化 KL(p_final \|\| p_layer) 拟合逐槽位 TunedLens 映射器。 |
| `probe_tuned_lens` | `def probe_tuned_lens(model: nn.Module, tuned_lens: TunedLens, input_ids: Tensor, *, top_k: int = 5, targets: Tensor \| None = None) -> dict[str, Any]` | `tinyarch_lab/diagnostics/lenses.py` | 使用已拟合的 TunedLens 映射器探测每个执行槽位。 |
| `probe_coda_lens` | `def probe_coda_lens(model: nn.Module, input_ids: Tensor, *, top_k: int = 5, targets: Tensor \| None = None, return_pass_logits: bool = False) -> dict[str, Any]` | `tinyarch_lab/diagnostics/lenses.py` | 在每个核心循环轮次上评估 Coda 提前退出读出头。 |
| `probe_jacobian_lens` | `def probe_jacobian_lens(model: nn.Module, input_ids: Tensor, *, position: int = -1, top_k: int = 5, target_token_ids: Iterable[int] \| None = None, verify_finite_diff: bool = False, eps: float = 0.0001) -> dict[str, Any]` | `tinyarch_lab/diagnostics/lenses.py` | 计算真实模型每个执行槽位的 JLens 精确 VJP 敏感度与方向推动量。 |
| `diagnose_config` | `def diagnose_config(config: LMConfig) -> list[dict[str, Any]]` | `tinyarch_lab/checks/doctor.py` | 检查 LMConfig 中已知的静默配置陷阱与数值稳定性隐患。 |
| `check_determinism` | `def check_determinism(preset: str = 'dense_gqa', *, seed: int = 2026, seq_len: int = 16, require_safetensors: bool = False) -> dict[str, Any]` | `tinyarch_lab/checks/doctor.py` | 校验固定随机种子的前向/反向确定性及检查点往返一致性。 |
| `check_determinism_suite` | `def check_determinism_suite(presets: Sequence[str] = DEFAULT_DETERMINISM_SUITE, *, seed: int = 2026, seq_len: int = 16, require_safetensors: bool = False) -> dict[str, Any]` | `tinyarch_lab/checks/doctor.py` | 在代表性稠密、线性、MoE 与循环预设上验证可复现确定性。 |
| `run_doctor` | `def run_doctor(*, preset: str \| None = None, config_path: Path \| None = None, check_all: bool = False, root: Path \| None = None, include_external_plugins: bool = False) -> dict[str, Any]` | `tinyarch_lab/checks/doctor.py` | 运行环境检查、配置陷阱扫描与公开仓库合规性核验。 |
| `check_public_repo` | `def check_public_repo(root: str \| os.PathLike[str] = '.') -> dict[str, Any]` | `tinyarch_lab/checks/public.py` | 检查受追踪与未忽略的项目文本（或无 Git 时的全部项目文本）以防隐私泄露。 |
