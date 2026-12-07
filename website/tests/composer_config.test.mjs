import assert from 'node:assert/strict';
import test from 'node:test';
import { createPresetConfig } from '../src/lib/composerConfig.ts';
const defaults = { seq_len: 2048, loop_repeats: 2, mixer: 'gqa', ffn: 'swiglu', memory_aug: 'none', moe_balance: 'aux_loss' };
test('external and select loads share deterministic hybrid/URM normalization', () => {
  const hybrid = createPresetConfig({ name: 'hybrid_kda_mla', config_summary: { mixer: 'gqa', loop_repeats: 3, loop_share_global_kv: true } }, defaults);
  assert.equal(hybrid.mixer, 'hybrid_kda_mla');
  const urm = createPresetConfig({ name: 'loop_urm', config_summary: { mixer: 'gqa', ffn: 'conv_swiglu', loop_mode: 'fixed_recursive' } }, defaults);
  assert.equal(urm.loop_repeats, 4);
  assert.equal(urm.loop_share_global_kv, false);
  assert.equal(urm.moe_loop_router_mode, 'shared');
  assert.equal(urm.memory_aug, 'none');
});
test('loading a sparse config resets optional fields instead of leaking old preset state', () => {
  const previous = createPresetConfig({ name: 'custom', config_summary: { mixer: 'gqa', memory_aug: 'pkm', moe_balance: 'relu_routing', moe_loop_router_mode: 'per_step', loop_share_global_kv: true } }, defaults);
  const next = createPresetConfig({ name: 'dense', config_summary: { mixer: 'mha' } }, defaults);
  assert.equal(previous.memory_aug, 'pkm');
  assert.equal(next.memory_aug, 'none');
  assert.equal(next.moe_balance, 'aux_loss');
  assert.equal(next.loop_share_global_kv, false);
  assert.equal(next.moe_loop_router_mode, 'shared');
});

test('new hybrid names preserve the explicit mixer instead of guessing a topology', () => {
  assert.equal(createPresetConfig({ name: 'future_hybrid', config_summary: { mixer: 'hymba' } }, defaults).mixer, 'hymba');
});

test('new mode defaults reset and explicit preset modes survive loading', async () => {
  const { normalizeComposerConfig, COMPOSER_OPTIMIZERS } = await import('../src/lib/composerConfig.ts');
  assert.equal(COMPOSER_OPTIMIZERS.length, 41);
  assert.equal(new Set(COMPOSER_OPTIMIZERS).size, 41);
  assert.ok(COMPOSER_OPTIMIZERS.includes('pion'));
  assert.ok(COMPOSER_OPTIMIZERS.includes('muonh'));
  assert.ok(COMPOSER_OPTIMIZERS.includes('anvil_hybrid'));
  assert.ok(COMPOSER_OPTIMIZERS.includes('streaming_muon'));
  for (const opt of ['psgd_kron', 'shampoo_hybrid', 'polar_express_hybrid', 'newton_muon']) {
    assert.ok(COMPOSER_OPTIMIZERS.includes(opt), `missing ${opt}`);
  }
  const cfg = createPresetConfig({ name: 'custom', config_summary: {
    mixer: 'stable_gdn2', stable_gdn2_mode: 'j_proj', ffn: 'situ_glu',
    pe: 'half_truncated_rope', residual: 'mudd', paired_heads: true, n_heads: 4,
    softcap_mode: 'isru', logit_softcap: 15, lm_loss_mode: 'tsallis_fy', lm_loss_alpha: 1.7,
    use_value_embed: true, value_embed_pattern: 'ends',
    kv_share_mode: 'cla', talking_heads: true, bitnet_ternary: true,
    attn_temp_mode: 'irope', mtp_mode: 'sequential_block',
  } }, defaults);
  assert.equal(cfg.stable_gdn2_mode, 'j_proj');
  assert.equal(cfg.pe, 'half_truncated_rope');
  assert.equal(cfg.ffn, 'situ_glu');
  assert.equal(cfg.residual, 'mudd');
  assert.equal(cfg.softcap_mode, 'isru');
  assert.equal(cfg.lm_loss_alpha, 1.7);
  assert.equal(cfg.value_embed_pattern, 'ends');
  assert.equal(cfg.kv_share_mode, 'cla');
  assert.equal(cfg.talking_heads, true);
  assert.equal(cfg.bitnet_ternary, true);
  assert.equal(cfg.attn_temp_mode, 'irope');
  assert.equal(cfg.mtp_mode, 'sequential_block');
  const clean = createPresetConfig({ name: 'dense', config_summary: { mixer: 'gqa' } }, defaults);
  assert.equal(clean.softcap_mode, 'tanh');
  assert.equal(clean.key_offset, false);
  assert.equal(clean.paired_heads, false);
  assert.equal(clean.moe_renorm, true);
  assert.equal(clean.value_embed_pattern, 'all');
  assert.equal(clean.kv_share_mode, 'none');
  assert.equal(clean.talking_heads, false);
  assert.equal(clean.bitnet_ternary, false);
  assert.equal(clean.attn_temp_mode, 'none');
  const edited = normalizeComposerConfig({ ...cfg, mixer: 'gqa', n_heads: 3, n_layers: 1, lm_loss_mode: 'renyi', use_value_embed: false, powlu_degree: 1 });
  assert.equal(edited.stable_gdn2_mode, 'symmetric');
  assert.equal(edited.paired_heads, false);
  assert.equal(edited.kv_share_mode, 'none');
  assert.equal(edited.powlu_degree, 3);
  assert.equal(edited.lm_loss_alpha, 0.5);
  assert.equal(edited.value_embed_pattern, 'all');
  assert.equal(normalizeComposerConfig({ ...cfg, lm_loss_alpha: 3 }).lm_loss_alpha, 1.5);
});

test('K3 preserves actual hybrid scheduling and latent expert controls', () => {
  const cfg = createPresetConfig({ name: 'k3', config_summary: {
    mixer: 'kda', hybrid_global_every: 4, hybrid_global_mixer: 'mla',
    hybrid_global_pe: 'nope', ffn: 'latent_moe', moe_expert_ffn: 'situ_glu',
    moe_bottleneck_norm: true, moe_renorm: false,
  } }, defaults);
  assert.equal(cfg.mixer, 'kda');
  assert.equal(cfg.hybrid_global_every, 4);
  assert.equal(cfg.moe_expert_ffn, 'situ_glu');
  assert.equal(cfg.moe_bottleneck_norm, true);
  assert.equal(cfg.moe_renorm, false);
});
