import type { ConfigSummary, PresetRecord } from './types';
export type ComposerConfig = Partial<ConfigSummary> & { seq_len: number; loop_repeats: number };
export const CONFIG_MODE_DEFAULTS = {
  softcap_mode: 'tanh', lm_loss_mode: 'cross_entropy', lm_loss_alpha: 1.5,
  stable_gdn2_mode: 'symmetric', key_offset: false, paired_heads: false,
  value_embed_pattern: 'all', situ_beta1: 4, situ_beta2: 25,
  moe_bottleneck_norm: false, moe_renorm: true, logit_softcap: 0,
  use_value_embed: false, use_smear: false, use_backout: false,
  kv_share_mode: 'none', kv_share_tail_layers: 0, kv_equal_global_only: false,
  talking_heads: false, bitnet_ternary: false, powlu_degree: 3,
  attn_temp_mode: 'none', attn_temp_scale: 0.1, attn_temp_floor: 8192,
  hybrid_global_rope_base: 0, use_layer_scalar: false, lm_z_loss_coef: 0,
  mtp_mode: 'parallel_linear',
} as const;

/** Keep mode-dependent controls valid when changing a composer axis. */
export function normalizeComposerConfig(cfg: ComposerConfig): ComposerConfig {
  const next = { ...CONFIG_MODE_DEFAULTS, ...cfg };
  if (next.lm_loss_mode === 'renyi' && !(next.lm_loss_alpha > 0 && next.lm_loss_alpha < 1)) next.lm_loss_alpha = 0.5;
  if (next.lm_loss_mode === 'spherical' && !(next.lm_loss_alpha > 1 && Number.isFinite(next.lm_loss_alpha))) next.lm_loss_alpha = 1.5;
  if (next.lm_loss_mode === 'tsallis_fy' && !(next.lm_loss_alpha > 1 && next.lm_loss_alpha <= 2)) next.lm_loss_alpha = 1.5;
  if (next.lm_loss_mode === 'cross_entropy') next.lm_loss_alpha = 1.5;
  if (next.mixer !== 'stable_gdn2') next.stable_gdn2_mode = 'symmetric';
  if ((next.n_heads ?? 4) % 2) next.paired_heads = false;
  if ((next.n_layers ?? 4) < 2) next.kv_share_mode = 'none';
  if (!next.use_value_embed) next.value_embed_pattern = 'all';
  if (next.ffn !== 'latent_moe') next.moe_bottleneck_norm = false;
  if (next.ffn !== 'latent_moe' && next.ffn !== 'moe') next.moe_renorm = true;
  if (!(next.situ_beta1 > 0 && Number.isFinite(next.situ_beta1))) next.situ_beta1 = 4;
  if (!(next.situ_beta2 > 0 && Number.isFinite(next.situ_beta2))) next.situ_beta2 = 25;
  if (!(next.powlu_degree >= 2 && Number.isFinite(next.powlu_degree))) next.powlu_degree = 3;
  next.powlu_degree = Math.max(2, Math.floor(next.powlu_degree));
  if (!(next.attn_temp_scale >= 0 && Number.isFinite(next.attn_temp_scale))) next.attn_temp_scale = 0.1;
  if (!(next.attn_temp_floor > 0 && Number.isFinite(next.attn_temp_floor))) next.attn_temp_floor = 8192;
  if (!(next.lm_z_loss_coef >= 0 && Number.isFinite(next.lm_z_loss_coef))) next.lm_z_loss_coef = 0;
  return next;
}

/** Rebuild from defaults, never merge with the previously selected architecture. */
export function createPresetConfig(preset: PresetRecord, defaults: ComposerConfig): ComposerConfig {
  const cs = preset.config_summary;
  // Canonical exports carry the sequence length and repeat count from LMConfig.
  if (cs.seq_len !== undefined && cs.loop_repeats !== undefined) {
    return { ...cs, seq_len: cs.seq_len, loop_repeats: cs.loop_repeats };
  }
  const mixer = ['hybrid_kda_mla', 'hybrid_kda_mla_3_1', 'loop_hybrid_kda_mla_moe'].includes(preset.name)
    ? 'hybrid_kda_mla' : ['hybrid_3_1', 'hybrid_gdn_full_3_1'].includes(preset.name) ? 'hybrid_3_1' : cs.mixer;
  const repeats = typeof cs.loop_repeats === 'number' && cs.loop_repeats > 0 ? cs.loop_repeats
    : preset.name === 'loop_urm' || preset.name === 'loop_urm_moe' ? 4 : 2;
  return normalizeComposerConfig({ ...defaults, ...CONFIG_MODE_DEFAULTS, ...cs, mixer, loop_repeats: repeats,
    loop_share_global_kv: Boolean(cs.loop_share_global_kv),
    moe_loop_router_mode: cs.moe_loop_router_mode ?? 'shared' });
}

export function serializeComposerConfig(cfg: ComposerConfig): string {
  if (cfg.mixer === 'hybrid_3_1' || cfg.mixer === 'hybrid_kda_mla') {
    const usesMla = cfg.mixer === 'hybrid_kda_mla';
    return JSON.stringify({ ...cfg, mixer: usesMla ? 'kda' : 'gdn',
      hybrid_global_every: 4, hybrid_global_mixer: usesMla ? 'mla' : 'gqa' }, null, 2);
  }
  return JSON.stringify(cfg, null, 2);
}

// Canonical optimizer identifiers; selection is exploratory, not a benchmark result.
export const COMPOSER_OPTIMIZERS = [
  'adamw', 'muon_hybrid', 'normuon_hybrid', 'anvil_hybrid', 'streaming_muon',
  'cautious_adamw', 'hyperball_hybrid', 'soap_hybrid', 'dion_hybrid', 'mars_hybrid',
  'sso_hybrid', 'galore_hybrid', 'lion', 'schedule_free', 'contra_soft_muon',
  'transport_muon', 'muonr_hybrid', 'polar_adamw', 'scion_hybrid', 'echelon_hybrid',
  'adam_atan2', 'muon_clip', 'cautious_muon', 'ademamix',
  'psgd_kron', 'shampoo_hybrid', 'polar_express_hybrid', 'newton_muon', 'muonh', 'pion',
  'muonc', 'muonc_hybrid', 'stiefel_muon', 'muont', 'adamt', 'muon_soda', 'kl_psgd',
  'feature_newton_muon', 'conic_lifting', 'spectral_sphere_muon', 'row_spectral_muon',
] as const;
