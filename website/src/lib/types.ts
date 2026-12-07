export type Lang = 'en' | 'zh';
export type Theme = 'light' | 'dark';
export type WorkspaceId = 'benchmarks' | 'ablations' | 'scaling' | 'architectures';
export type TabId =
  | WorkspaceId
  | 'results'
  | 'leaderboard'
  | 'arena'
  | 'atlas';

export type TrackId =
  | 'all'
  | 'dense'
  | 'moe_240_tpp'
  | 'hybrid'
  | 'looped'
  | 'sparse'
  | 'residual';

export type EvalMode = 'unweighted_bpb_probe' | 'oracle' | 'loss_only';

export type Mds6AxisKey =
  | 'recall_needle'
  | 'state_tracking'
  | 'copy_induction'
  | 'long_context_slope'
  | 'tokenizer_audit_bpb'
  | 'spike_forensics';

export interface DeltaCi {
  ci_low?: number;
  ci_high?: number;
  std_error?: number;
  low?: number;
  high?: number;
  [k: string]: unknown;
}

export interface PairedBootstrap {
  mean_a?: number;
  mean_b?: number;
  mean_diff?: number;
  ci_low?: number;
  ci_high?: number;
  alpha?: number;
  std_error?: number;
  p_value?: number;
  significant?: boolean;
  num_samples?: number;
  num_clusters?: number;
  n_resamples?: number;
  seed?: number;
  [k: string]: unknown;
}

export type ClusterCellStatus = 'open' | 'claimed' | 'completed';

export interface FairnessLedger {
  schema?: string;
  admitted: boolean;
  protocol_valid?: boolean;
  vs_anchor?: 'anchor' | 'superior' | 'equivalent' | 'inferior' | 'unpaired' | string;
  is_anchor?: boolean;
  badge: string;
  eval_mode?: EvalMode | string;
  triple_aligned?: boolean;
  rel_flops_err?: number | null;
  cumulative_flops_err?: number | null;
  rel_tokens_err?: number | null;
  rel_params_err?: number | null;
  health_passed?: boolean;
  max_grad_norm?: number | null;
  statistically_significant?: boolean;
  above_noise_floor?: boolean;
  hpo_budget_matched?: boolean;
  disqualification_reasons?: string[];
  verdict_reasons?: string[];
  delta_ci_95?: DeltaCi | null;
  paired_bootstrap?: PairedBootstrap | null;
  details?: Record<string, unknown>;
}

export interface Mds6AxisResult {
  score: number;
  raw?: Record<string, unknown>;
  random_chance_floor?: number;
  above_noise_floor?: boolean;
  noise_floor_stats?: Record<string, unknown>;
  paired_stats?: {
    mean_diff?: number;
    ci_low?: number;
    ci_high?: number;
    significant?: boolean;
    [k: string]: unknown;
  };
}

export interface Mds6Diagnostics {
  schema?: string;
  seed?: number;
  vocab_size?: number;
  seq_len?: number;
  axes?: Partial<Record<Mds6AxisKey, Mds6AxisResult>>;
  axis_scores?: Partial<Record<Mds6AxisKey, number>>;
  composite_score?: number;
  axes_above_noise_floor?: string[];
  all_finite?: boolean;
  elapsed_ms?: number;
  recall_needle?: number;
  state_tracking?: number;
  copy_induction?: number;
  long_context_slope?: number;
  tokenizer_audit_bpb?: number;
  spike_forensics?: number;
}

export interface CiBounds {
  low?: number;
  high?: number;
  ci_low?: number;
  ci_high?: number;
}

export type Ci95Value =
  | [number, number]
  | CiBounds
  | Record<string, [number, number] | CiBounds>;

export interface NoiseFloorInfo {
  floor?: number;
  noise_floor?: number;
  delta_noise_band?: number;
  z_score?: number;
  above_noise_floor?: boolean;
  clears_noise_floor?: boolean;
  [k: string]: unknown;
}

export interface LearningPoint {
  step: number;
  train_loss: number;
  val_loss: number;
  val_bpb: number;
  mqar_acc: number;
  induction_acc: number;
}

export interface HealthSnapshot {
  step?: number;
  grad_norm: number | null;
  lm_head_grad_norm: number | null;
  update_to_weight_rms: number | null;
  max_attn_logit: number | null;
  attn_entropy: number | null;
  hidden_rms_max: number | null;
  absmax_to_rms: number | null;
  moe_max_vio: number | null;
  moe_load_cv: number | null;
  moe_dead_frac: number | null;
  moe_tie_ratio: number | null;
  effective_rank: number | null;
  nll_p99: number | null;
  alerts: string[];
  missing_metrics?: string[];
}

export interface CalibrationInfo {
  matched: boolean;
  rel_error: number;
  adjusted_field?: string;
  calibrated_width?: number;
  evaluations?: number;
}

export const LM_LOSS_MODES = ['cross_entropy', 'spherical', 'renyi', 'tsallis_fy', 'brier'] as const;

export const STABLE_GDN2_MODES = ['symmetric', 'd_clamp', 'j_proj', 'ellipsoid'] as const;

export const MTP_MODES = ['parallel_linear', 'sequential_block', 'top_soft'] as const;

export interface ConfigSummary {
  softcap_mode?: 'tanh' | 'isru';
  lm_loss_mode?: (typeof LM_LOSS_MODES)[number];
  stable_gdn2_mode?: (typeof STABLE_GDN2_MODES)[number];
  value_embed_pattern?: 'all' | 'ends';
  moe_expert_ffn?: 'swiglu' | 'relu2' | 'conv_swiglu' | 'situ_glu';
  layer_mixers?: string[];
  hybrid_global_mixer?: string;
  hybrid_global_pe?: string;
  lm_loss_alpha?: number;
  situ_beta1?: number;
  situ_beta2?: number;
  logit_softcap?: number;
  rope_base?: number;
  hybrid_global_every?: number;
  vocab_size?: number;
  seq_len?: number;
  gsa_num_slots?: number;
  kv_lora_rank?: number;
  q_lora_rank?: number;
  rope_head_dim?: number;
  moe_num_shared?: number;
  window_size?: number;
  engram_table_size?: number;
  engram_dim?: number;
  engram_ngram?: number;
  dsa_indexer_dim?: number;
  key_offset?: boolean;
  paired_heads?: boolean;
  moe_bottleneck_norm?: boolean;
  moe_renorm?: boolean;
  qk_norm?: boolean;
  v_norm?: boolean;
  use_value_embed?: boolean;
  use_smear?: boolean;
  use_backout?: boolean;
  tie_embeddings?: boolean;
  attnres_separate_sublayers?: boolean;
  kv_share_mode?: 'none' | 'cla' | 'ced';
  kv_share_tail_layers?: number;
  kv_equal_global_only?: boolean;
  talking_heads?: boolean;
  bitnet_ternary?: boolean;
  gka_ridge_ratio?: number;
  gka_cheb_iters?: number;
  twilight_top_p?: number;
  powlu_degree?: number;
  attn_temp_mode?: 'none' | 'irope' | 'ssmax' | 'yarn_mscale';
  attn_temp_scale?: number;
  attn_temp_floor?: number;
  hybrid_global_rope_base?: number;
  attn_logit_softcap?: number | null;
  use_layer_scalar?: boolean;
  lm_z_loss_coef?: number;
  mtp_mode?: (typeof MTP_MODES)[number];
  precond_squash_x?: number;
  kv_equal?: boolean;
  swiglu_clamp?: number;
  use_mtp_heads?: number | boolean;
  use_pko?: boolean;
  pko_long_layer_mod?: number;
  qk_norm_param_free?: boolean;
  q_scale?: number;
  use_short_conv?: boolean;
  conv_kernel_size?: number;
  conv_on_q?: boolean;
  conv_on_k?: boolean;
  conv_on_v?: boolean;
  replay_ssm?: boolean;
  conv_on_attn_kv?: boolean;
  conv_on_attn_out?: boolean;
  conv_on_mlp_out?: boolean;
  use_ngram_memory?: boolean;
  ngram_orders?: number[];
  ngram_rows?: number;
  ngram_dim?: number;
  ngram_heads?: number;
  ngram_inject?: 'embed' | 'source' | 'none';
  ngram_sign?: boolean;
  ngram_gain?: number;
  attnres_depth_heads?: number;
  attnres_granularity?: 'sublayer' | 'layer';
  attn_head_gate_zero_init?: boolean;
  canon_abcd?: boolean;
  canon_write?: boolean;
  canon_embed?: boolean;
  canon_readout?: boolean;
  canon_ve?: boolean;
  hydra_causal_capacity_moe?: boolean;
  gated_norm_rank?: number;
  swa_scale_to_seq?: boolean;
  sparsity_ratio?: number | null;
  window_pattern?: string;
  d_model: number;
  n_layers: number;
  n_heads: number;
  n_kv_heads: number;
  head_dim: number;
  d_ff: number;
  mixer: string;
  pe: string;
  residual: string;
  norm: string;
  ffn: string;
  loop_mode: string;
  loop_repeats?: number;
  loop_share_global_kv?: boolean;
  memory_aug: string;
  moe_num_experts: number;
  moe_top_k: number;
  moe_expert_dim?: number;
  moe_dense_prefix_layers?: number;
  moe_latent_dim?: number;
  moe_loop_router_mode?: string;
  moe_balance?: string;
  chunk_size: number;
  beta_max: number;
  learnable_sink: boolean;
  output_gate: string;
  use_xsa: boolean;
  loom_drop_qkv_proj?: boolean;
}

export interface ParityCheckSummary {
  passed?: boolean;
  skipped?: boolean;
  reason?: string;
  finite?: boolean;
  nontrivial?: boolean;
  max_abs_diff?: number;
  max_rel_diff?: number;
  mae?: number;
  cosine_sim?: number;
  top20_kl?: number;
  top1_flip_rate?: number;
  relative_final_state_drift?: number;
  state_drift_available?: boolean;
  batch_size?: number;
  note?: string;
}

export interface TripleAlignmentSummary {
  flops_rel_err?: number;
  active_param_ratio?: number;
  cache_bytes_ratio?: number;
  triple_aligned?: boolean;
  [k: string]: unknown;
}

export interface CoreTaskScore {
  raw_acc: number;
  centered_score: number;
  metric?: string;
  examples?: number;
}

export interface IsoFlopRow {
  preset: string;
  title?: string;
  family?: string;
  track?: string;
  config_fingerprint: string;
  protocol_fingerprint?: string;
  config_summary?: Partial<ConfigSummary>;
  optimizer: string;
  steps: number;
  batch_size: number;
  seed: number;
  seeds?: number[];
  seed_std?: number | Record<string, number>;
  val_loss: number;
  val_bpb: number;
  mqar_acc: number;
  induction_acc: number;
  copy_induction?: number | { score?: number; exact_acc?: number; overall_acc?: number; [k: string]: unknown };
  state_tracking?: number | { score?: number; overall_acc?: number; accuracy?: number; [k: string]: unknown };
  state_track_acc?: number;
  flops_per_token: number;
  actual_flops_per_token: number;
  rel_flops_err: number;
  cumulative_flops_err: number;
  admitted: boolean;
  eval_mode?: EvalMode | string;
  above_noise_floor?: boolean;
  noise_floor?: number | NoiseFloorInfo;
  ci_95?: Ci95Value;
  ci_low?: number;
  ci_high?: number;
  delta_ci_95?: DeltaCi | null;
  paired_bootstrap?: PairedBootstrap | null;
  actual_step_opt_overhead_pct?: number;
  optimizer_step_flops_overhead_pct?: number;
  fairness?: FairnessLedger | null;
  mds6?: Mds6Diagnostics | null;
  params_total: number;
  params_active: number;
  params_effective: number;
  params_dense_equiv?: number;
  effective_depth?: number;
  algorithmic_flops_per_token?: number;
  executed_reference_flops_per_token?: number;
  cost_basis?: string;
  comparison_basis?: string;
  loop_repeats?: number;
  loop_share_global_kv?: boolean;
  moe_expert_dim?: number;
  moe_latent_dim?: number;
  moe_loop_router_mode?: string;
  moe_balance?: string;
  fixed_state_bytes: number;
  kv_or_state_bytes_per_token: number;
  tokens_per_sec: number;
  training_seconds: number;
  tokens_seen: number;
  throughput_scope?: string;
  parity_preflight?: ParityCheckSummary | null;
  learning_curve: LearningPoint[];
  health: HealthSnapshot;
  calibration?: CalibrationInfo | null;
  triple_alignment?: TripleAlignmentSummary | null;
  core_tasks?: Record<string, CoreTaskScore>;
}

export interface OptimizerRow {
  optimizer: string;
  config_fingerprint?: string;
  val_loss: number;
  val_bpb: number;
  delta_val_bpb?: number;
  mqar_acc: number;
  induction_acc: number;
  tokens_per_sec: number;
  max_attn_logit?: number;
  update_to_weight_rms: number;
  effective_rank: number;
  admitted?: boolean;
  optimizer_step_flops_overhead_pct?: number;
  actual_step_opt_overhead_pct?: number;
  ci_95?: Ci95Value;
  ci_low?: number;
  ci_high?: number;
  delta_ci_95?: DeltaCi | null;
  paired_bootstrap?: PairedBootstrap | null;
  fairness?: FairnessLedger | null;
  throughput_scope?: string;
  learning_curve: LearningPoint[];
  health?: HealthSnapshot;
}

export interface ParityRow {
  preset: string;
  config_fingerprint: string;
  chunk_vs_recurrent: ParityCheckSummary;
  batch_invariance: ParityCheckSummary;
  precision: Record<string, Record<string, number>>;
}

export interface ScalingRung {
  width: number;
  N: number;
  D: number;
  loss: number;
  val_bpb: number;
  mqar_acc: number;
  induction_acc: number;
  flops_per_token: number;
  admitted: boolean;
  params_total: number;
  params_active: number;
  kv_or_state_bytes_per_token: number;
  tokens_per_sec: number;
  learning_curve?: LearningPoint[];
}

export interface ScalingModel {
  preset: string;
  rungs: ScalingRung[];
  fit: {
    E: number;
    A: number;
    B: number;
    alpha: number;
    beta: number;
    r2: number;
    mape: number;
    rank?: number;
    warnings?: string[];
    law?: string;
    passed?: boolean;
  };
}

export interface MuPWidthRow {
  width: number;
  config_fingerprint?: string;
  act_rms: number;
  delta_h_rms: number;
  logit_rms: number;
  final_loss: number;
  parity_preflight?: ParityCheckSummary | null;
}

export interface MuPSlope {
  metric?: string;
  slope?: number;
  target?: number;
  passed?: boolean;
  [k: string]: unknown;
}

export interface MuPData {
  preset: string;
  steps: number;
  base_width: number;
  tier?: string;
  parameterizations: {
    SP: { widths: Array<number | MuPWidthRow>; slopes: Record<string, unknown> | MuPSlope[] };
    muP: { widths: Array<number | MuPWidthRow>; slopes: Record<string, unknown> | MuPSlope[] };
  };
  comparison?: Record<string, unknown>;
  measurement?: string;
  scope?: string;
}

export interface RooflineRow {
  hw_id: string;
  arch: string;
  precision: string;
  prefill_ai: number;
  prefill_tflops: number;
  ttft_ms: number;
  prefill_bottleneck: string;
  decode_ai: number;
  decode_tflops: number;
  tpot_ms: number;
  tps_per_user: number;
  agg_tps: number;
  decode_bottleneck: string;
  gqa_group_ratio: number;
  gqa_tensor_core_eligible: boolean;
  fits_in_hbm: boolean;
  warnings: string[];
}

export interface PrefillCrossoverRow {
  seq_len: number;
  full_ttft_ms: number;
  linear_ttft_ms: number;
  full_tpot_ms: number;
  linear_tpot_ms: number;
  prefill_speedup: number;
  decode_speedup: number;
  linear_prefill_faster: boolean;
  calibration?: string;
}

export interface SpecDecodeRow {
  alpha: number;
  gamma: number;
  batch_size: number;
  is_moe: boolean;
  tau: number;
  expected_tokens: number;
  acceptance_rate: number;
  expert_union_inflation: number;
  relative_step_cost: number;
  speedup: number;
}

export interface PdTurnRow {
  turn: number;
  context_tokens: number;
  prefill_tokens: number;
  kv_transfer_bytes: number;
  kv_transfer_ms: number;
  prefill_ms: number;
  decode_tpot_ms: number;
  dcp_tpot_ms: number;
  colocated_chunked_prefill_ms: number;
  pd_disaggregation_ms: number;
  dcp_ms: number;
}

export interface PdDisaggRow {
  input_len: number;
  prefix_hit_rate: number;
  turns: PdTurnRow[];
  io_ratio: number;
  total_kv_transfer_bytes: number;
  total_kv_transfer_gb: number;
  total_kv_transfer_ms: number;
  best_latency_strategy: string;
  assumptions: string[] | string;
  strategies: Record<string, Record<string, number>>;
}

export interface ParallelismPlan {
  name: string;
  inputs: {
    params_total_b: number;
    params_active_b: number;
    n_layers: number;
    d_model: number;
    seq_len: number;
    n_gpus: number;
    tp: number;
    pp: number;
    ep: number;
    cp: number;
  };
  weights_gb: number;
  grads_gb: number;
  optim_gb: number;
  activations_gb: number;
  fsdp_transient_gb: number;
  total_gb: number;
  fits_in_hbm: boolean;
  tp_sp_comm_ms: number;
  pp_bubble_frac: number;
  ep_alltoall_ms: number;
  cp_comm_ms: number;
  fsdp_comm_ms: number;
  mfu: number;
  step_time_ms: number;
  dp: number;
  microbatches: number;
  warnings: string[];
}

export interface KvWallPoint {
  seq_len: number;
  kv_gb: number;
  state_gb: number;
  total_gb: number;
  max_concurrency?: number;
}

export interface KvWallBlock {
  seq_lens: number[];
  curves: Record<string, Array<number | KvWallPoint>>;
  crossovers: Record<string, { equal_seq_len?: number; first_smaller_seq_len?: number } | unknown>;
  hw_id: string;
  model_scale: string;
  model_weight_gb: number;
  weights_fit: boolean;
  assumptions: string;
}

export interface KernelCapabilities {
  schema?: string;
  torch?: boolean;
  cuda?: boolean;
  mps?: boolean;
  flash_attn?: boolean;
  linear_triton?: boolean;
  torch_xla?: boolean;
  jax?: boolean;
  linear_triton_mixers?: number;
  sparse_flex_mixers?: number;
  [k: string]: unknown;
}

export interface T1BridgeManifest {
  schema: 'tinyarch-lab-t1-bridge-v1';
  tier: 'T1-Bridge';
  protocol: string;
  status: ClusterCellStatus;
  evaluation: string[];
  cells: Array<{
    id: string;
    family: string;
    preset: string;
    scale_label: string;
    tokens: number;
    status: ClusterCellStatus;
    val_loss: number | null;
    val_bpb: number | null;
    core_score: number | null;
  }>;
}

export interface T2WeightsCell {
  id: string;
  preset?: string;
  status: ClusterCellStatus;
  core_score?: number | null;
  val_bpb?: number | null;
  hf_weights?: string | null;
}

export interface T2WeightsManifest {
  schema?: string;
  tier?: string;
  protocol?: string;
  tokens?: number;
  status?: string;
  dataset?: { name?: string; revision?: string; [k: string]: unknown };
  evaluation?: string;
  weights_registry?: { status?: string; entries?: unknown[]; [k: string]: unknown };
  cells?: T2WeightsCell[];
}

export interface MultimodalDemo {
  schema?: string;
  tier?: string;
  status: string;
  preset: string;
  pe?: string;
  vision_tokens: number;
  text_tokens: number;
  loss: number;
  grads_finite: boolean;
  note: string;
}

export interface SystemsData {
  hardware?: Array<Record<string, unknown>>;
  kernel_capabilities?: KernelCapabilities;
  kv_wall: KvWallBlock;
  kv_wall_7b_h100?: KvWallBlock;
  prefill_crossover: Record<string, PrefillCrossoverRow[]>;
  roofline: RooflineRow[];
  pd_disaggregation: PdDisaggRow[];
  speculative_decoding: SpecDecodeRow[];
  parallelism: ParallelismPlan[];
  scope?: string;
}

export interface AblationArm {
  arm: string;
  track?: string;
  factor_settings: Record<string, unknown>;
  val_bpb: number;
  val_loss: number;
  mqar_acc: number;
  induction_acc: number;
  copy_induction?: number | { score?: number; exact_acc?: number; overall_acc?: number; [k: string]: unknown };
  state_track_acc?: number;
  state_tracking?: number | { score?: number; overall_acc?: number; accuracy?: number; [k: string]: unknown };
  delta_val_bpb: number;
  delta_mqar_acc: number;
  flops_per_token: number;
  params_total: number;
  params_active: number;
  params_effective?: number;
  fixed_state_bytes: number;
  kv_or_state_bytes_per_token: number;
  admitted: boolean;
  comparison_status: string;
  eval_mode?: EvalMode | string;
  above_noise_floor?: boolean;
  noise_floor?: number | NoiseFloorInfo;
  ci_95?: Ci95Value;
  ci_low?: number;
  ci_high?: number;
  delta_ci_95?: DeltaCi | null;
  paired_bootstrap?: PairedBootstrap | null;
  extrap_val_bpb?: number;
  optimizer_step_flops_overhead_pct?: number;
  actual_step_opt_overhead_pct?: number;
  tuned_lr?: number;
  tuned_wd?: number;
  horizon_rule?: string;
  lr_schedule_requested?: string;
  seed_std?: number | Record<string, number>;
  fairness?: FairnessLedger | null;
  mds6?: Mds6Diagnostics | null;
  calibration?: CalibrationInfo | null;
  triple_alignment?: TripleAlignmentSummary | null;
  core_tasks?: Record<string, CoreTaskScore>;
}

export interface AblationSuite {
  comparison_basis?: string;
  suite: string;
  title: string;
  axis: string;
  description: string;
  zh_description?: string;
  anchor_arm: string;
  source_provenance: string;
  eval_mode?: EvalMode | string;
  noise_floor?: number | NoiseFloorInfo;
  results: AblationArm[];
  single_factor_contrasts?: Array<Record<string, unknown>> | Record<string, unknown>;
  preflight_tolerance?: number;
  cumulative_tolerance?: number;
}

export interface ConjectureLab {
  id: string;
  title: string;
  zh_title?: string;
  category: string;
  source_provenance: string;
  hypothesis: string;
  controls: string;
  caveat: string;
  metrics: Record<string, unknown>;
  verdict: string;
  elapsed_seconds?: number;
}

export interface DlmCurveSeries {
  train_loss?: number[];
  val_loss?: number[];
  val_bpb?: number[];
  [k: string]: number[] | undefined;
}

export interface VerticalTracks {
  dlm_multiepoch: {
    epochs: number;
    steps_per_epoch: number;
    curves: Record<string, DlmCurveSeries> | Array<Record<string, number>>;
    interpretation: string;
  };
  rlvr_compare: Array<{
    algorithm: string;
    task: string;
    group_size: number;
    use_tis: boolean;
    mismatch_noise: number;
    note: string;
    final_metrics: Record<string, number>;
  }>;
  gym_demo: {
    status: string;
    smoke_passed: boolean;
    check_status: string;
    evidence_verified: boolean;
    note: string;
    budget_before: Record<string, unknown>;
    budget_after: Record<string, unknown>;
  };
  multimodal_demo?: MultimodalDemo;
  kernel_capabilities?: KernelCapabilities;
}

export interface FixedTppScaleRung {
  label: string;
  active_params: number;
  depth: number;
  width: number;
  n_heads: number;
}

export interface FixedTppTrack {
  tpp_active: number;
  protocol: string;
  lr_schedule: string;
  horizon_rule: string;
}

export interface FixedTppCell {
  id: string;
  track: string;
  protocol: string;
  tpp_active: number;
  scale_label: string;
  active_params_target: number;
  tokens: number;
  depth: number;
  width: number;
  n_heads: number;
  head_dim: number;
  aspect_ratio: number;
  seq_len: number;
  family: string;
  preset: string;
  optimizer: string;
  lr_schedule: string;
  horizon_rule: string;
  status: ClusterCellStatus;
  val_loss: number | null;
  core_score: number | null;
}

export interface FixedTppLadderManifest {
  schema: string;
  status: string;
  aspect_ratio: number;
  head_dim: number;
  horizon_rule: string;
  note?: string;
  scale_rungs: FixedTppScaleRung[];
  tracks: Record<string, FixedTppTrack>;
  families: string[];
  cells: FixedTppCell[];
}

export interface UniversalScheduleFit {
  synthetic_reference?: boolean;
  schedule: string;
  fit_scales_params?: number[];
  held_out_params?: number;
  L_star?: number;
  alpha?: number;
  beta?: number;
  T_offset?: number;
  L_offset?: number;
  collapse_r2: number;
  collapse_rmse: number;
  fit_r2?: number;
  fit_rmse?: number;
  grid_x?: number[];
  mean_phi?: number[];
  normalized_curves?: number[][];
  early_stop_prefix_frac?: number;
  early_stop_terminal_loss?: number | null;
  predicted_terminal_loss?: number | null;
  early_stop_20pct?: {
    prefix_fraction?: number;
    true_terminal_loss?: number;
    predicted_terminal_loss?: number;
    anchored_terminal_loss?: number;
    terminal_rel_error?: number;
    unanchored_rel_error?: number;
    anomaly_detected?: boolean;
  };
  parametric_phi?: {
    A: number;
    Q: number;
    R: number;
    S0: number;
    rmse?: number;
    r2?: number;
    fitted_phi?: number[];
  } | null;
  scale_regime_guard?: {
    min_params_threshold?: number;
    min_tpp_threshold?: number;
    observed_min_params?: number | null;
    observed_min_tpp?: number | null;
    schedule?: string;
    extrapolation_valid: boolean;
    warnings: string[];
  };
  scale_trajectories?: Array<{
    params: number;
    compute: number;
    steps: number[];
    losses: number[];
  }>;
  held_out_trajectory?: {
    params: number;
    compute: number;
    steps: number[];
    losses: number[];
  };
}

export interface UniversalScalingReference {
  schema?: string;
  tier?: string;
  synthetic_reference?: boolean;
  t0_micro_extrapolation_prohibited?: boolean;
  note?: string;
  default_schedule?: string;
  schedules?: Record<string, UniversalScheduleFit>;
  fit?: UniversalScheduleFit;
  horizon_scaling_rules?: Record<string, Record<string, unknown>>;
  horizon_examples?: Record<string, Record<string, unknown>>;
}

export interface BenchmarkData {
  schema?: string;
  fast?: boolean;
  protocol?: Record<string, unknown>;
  protocol_fingerprint?: string;
  protocol_scope?: string;
  hardware?: Array<Record<string, unknown>>;
  hardware_count?: number;
  t2_50b?: T2WeightsManifest;
  fixed_tpp_ladder?: FixedTppLadderManifest;
  universal_scaling_reference?: UniversalScalingReference;
  kernel_capabilities?: KernelCapabilities;
  axes?: Record<string, unknown>;
  tiers?: Record<string, unknown> | Array<Record<string, unknown>>;
  isoflop: {
    tier?: string;
    tier_label?: string;
    anchor?: string;
    anchor_flops_per_token?: number;
    batch_size?: number;
    dataset?: Record<string, unknown>;
    preflight_tolerance?: number;
    cumulative_tolerance?: number;
    cost_scope?: string;
    eval_mode?: EvalMode | string;
    noise_floor?: number | NoiseFloorInfo;
    results: IsoFlopRow[];
    baseline?: string;
    scope?: string;
  };
  optimizers: {
    results: OptimizerRow[];
  };
  parity: {
    precision?: Record<string, unknown>;
    precision_scope?: string;
    results: ParityRow[];
  };
  scaling: {
    tier?: string;
    seed?: number;
    results: ScalingModel[];
    scope?: string;
    budget_scope?: string;
  };
  mup: MuPData;
  systems: SystemsData;
  ablations: {
    suite_count?: number;
    suites: Record<string, AblationSuite> | AblationSuite[];
  };
  conjectures: {
    schema: string;
    lab_count: number;
    labs: Record<string, ConjectureLab> | ConjectureLab[];
  };
  vertical_tracks: VerticalTracks;
}

export interface PresetRecord {
  public_url?: string | null;
  tier?: string;
  fidelity_tier?: string;
  track?: string;
  name: string;
  family: string;
  title: string;
  tagline: string;
  domain_code: string;
  arxiv_id: string;
  key_mechanism: string;
  design_caveat: string;
  config_fingerprint: string;
  config_summary: ConfigSummary;
  cost_audit: {
    params_total: number;
    params_active: number;
    flops_per_token: number;
    kv_or_state_bytes_per_token: number;
    fixed_state_bytes: number;
    unknown_ops: Record<string, unknown>;
  };
  cost_audit_complete: boolean;
}

export interface PluginRecord {
  name: string;
  family?: string;
  title?: string;
  description?: string;
  options?: Record<string, unknown>;
  layer_multiple?: number;
  config_fields?: Record<string, string>;
  [k: string]: unknown;
}

export interface DomainInfo {
  id: string;
  name: string;
  zh_name: string;
  focus: string;
  zh_focus: string;
  preset_count: number;
}

export interface DesignMilestone {
  id: string;
  stage: number;
  tag: string;
  title: string;
  zh_title: string;
  rule: string;
  zh_rule: string;
}

export interface EngineeringRule {
  rank: number;
  domain: string;
  chapter: string;
  pitfall: string;
  rule: string;
  zh_domain?: string;
  zh_pitfall?: string;
  zh_rule?: string;
}

export interface ResearchAtlas {
  schema: string;
  preset_count: number;
  presets: PresetRecord[];
  plugins: Record<string, PluginRecord> | PluginRecord[];
  plugin_count: number;
  landscape: {
    title: string;
    preset_count: number;
    plugin_count: number;
    mixer_count: number;
    optimizer_count: number;
    ablation_suite_count: number;
    conjecture_lab_count: number;
    rule_count: number;
    domain_count: number;
    hardware_count?: number;
    axes?: Record<string, unknown>;
    tiers?: Record<string, unknown> | Array<Record<string, unknown>>;
    domains: DomainInfo[];
  };
  hardware?: Array<Record<string, unknown>>;
  hardware_count?: number;
  t2_50b?: T2WeightsManifest;
  kernel_capabilities?: KernelCapabilities;
  axes?: Record<string, unknown>;
  optimizers?: Array<string | Record<string, unknown>>;
  tiers?: Record<string, unknown> | Array<Record<string, unknown>>;
  design_timeline: DesignMilestone[];
  engineering_rules: EngineeringRule[];
}

export interface T3BudgetSpec {
  effective_tflops_per_gpu: number;
  gpu_hours: number;
  eight_gpu_days: number;
}

export interface T3Cell {
  arch_binding?: { preset?: string };
  id: string;
  family: string;
  depth: number;
  depth_label: string;
  width: number;
  head_dim: number;
  seq_len: number;
  training_flops: number;
  status: ClusterCellStatus;
  val_loss?: number | null;
  core_score?: number | null;
  val_bpb?: number | null;
  planned_budgets: Record<string, Record<'lower' | 'central' | 'higher', T3BudgetSpec>>;
}

export interface T3ScalingManifest {
  schema: string;
  tier: string;
  training_flops: number;
  protocol: string;
  protocol_fingerprint: string;
  record_fingerprint?: string;
  seq_len: number;
  head_dim: number;
  budget_scope: string;
  throughput_assumptions: Record<string, Record<'lower' | 'central' | 'higher', T3BudgetSpec>>;
  cells: T3Cell[];
}

export interface ArenaCard {
  schema: string;
  id: string;
  title: string;
  tier: string;
  status: string;
  verification: string;
  methodId: string;
  runIds: string[];
  modelHash: string;
  protocolHash: string;
  record_fingerprint?: string;
  humanInvolvement: 'L0' | 'L1' | 'L2' | 'L3' | string;
  humanInvolvementLevels: Record<string, string>;
  researchers: Array<string | { name: string; role?: string }>;
  llms: Array<string | { name: string; version?: string; role?: string }>;
  frameworks: string[];
  candidatesTrained: number;
  formalAttempts: number;
  gpuHours: number | null;
  cpuHours: number | null;
  selectionSignal: string;
  internetUsed: boolean;
  noveltySummary: string;
  designCaveat: string;
  artifacts: Record<string, string | null>;
  verificationMetrics: {
    flops_per_token: number;
    params_total: number;
    dev_bpb: number | null;
  };
}

export interface ArenaTrajectoryRound {
  round: number;
  job_id: string;
  preset: string;
  profile: string;
  status: string;
  hypothesis: string | null;
  parent_job_id: string | null;
  target_step: number;
  completed_step: number;
  charged_flops: number;
  cumulative_flops: number;
  config_fingerprint: string | null;
  dev_bpb: number | null;
  val_loss: number | null;
  tok_per_sec?: number | null;
  step_time_sec?: number | null;
  achieved_mfu?: number | null;
  kept_best: boolean;
  evidence_sha256: string | null;
}

export interface ArenaTrajectory {
  schema: string;
  id: string;
  title: string;
  profile: string;
  backend: string;
  tier: string;
  hardware: string;
  dataset: string;
  protocol_fingerprint: string;
  human_involvement: string;
  llms: string[];
  frameworks: string[];
  winner_job_id: string;
  winner_preset: string;
  winner_dev_bpb: number;
  total_jobs: number;
  completed_jobs: number;
  total_search_flops: number;
  noise_floor?: Record<string, unknown> | null;
  rounds: ArenaTrajectoryRound[];
  record_fingerprint?: string;
}

export interface ObservatoryMeta {
  version: string;
  preset_count: number;
  optimizer_count: number;
  ablation_suite_count: number;
  conjecture_lab_count: number;
  family_count: number;
  rule_count: number;
}

export interface CoreResults {
  schema?: string;
  meta: ObservatoryMeta;
  config_defaults?: Record<string, unknown>;
  isoflop: BenchmarkData['isoflop'];
  optimizers: BenchmarkData['optimizers'];
  parity: BenchmarkData['parity'];
}

export interface AblationsPayload {
  schema?: string;
  meta: ObservatoryMeta;
  ablations: BenchmarkData['ablations'];
}

export interface LabsTracksPayload {
  schema?: string;
  meta: ObservatoryMeta;
  conjectures: BenchmarkData['conjectures'];
  vertical_tracks: BenchmarkData['vertical_tracks'];
}

export interface ScalingSystemsPayload {
  schema?: string;
  meta: ObservatoryMeta;
  scaling: BenchmarkData['scaling'];
  mup: BenchmarkData['mup'];
  systems: BenchmarkData['systems'];
  universal_scaling_reference?: UniversalScalingReference;
}

export interface LabSummary {
  id: string;
  title: string;
  zh_title?: string;
  category: string;
  verdict: string;
}

export interface SearchIndex {
  schema?: string;
  meta: ObservatoryMeta;
  presets: Array<{ name: string; title: string; family: string; track: string }>;
  suites: Array<{ suite: string; title: string; axis: string; anchor_arm: string }>;
  labs: LabSummary[];
  rules: Array<{ rank?: number; domain: string; zh_domain: string; rule: string }>;
  optimizers: string[];
}
