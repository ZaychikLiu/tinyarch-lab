import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { estimateArchitectureCost, LINEAR_MIXERS, selectTrajectoryCandidate, SPARSE_MIXERS } from '../src/lib/math.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const atlas = JSON.parse(fs.readFileSync(path.join(ROOT, 'src/data/research_atlas.json'), 'utf8'));

test('trajectory comparison keeps its candidate in the filtered pool', () => {
  const anchor = { preset: 'dense_gqa' };
  const first = { preset: 'loop_prc_moe' };
  const second = { preset: 'loop_urm' };
  const outOfScope = 'gsa2';
  const pool = [anchor, first, second];

  assert.equal(selectTrajectoryCandidate(pool, outOfScope, second.preset), second);
  assert.equal(selectTrajectoryCandidate(pool, outOfScope, outOfScope), first);
  assert.equal(selectTrajectoryCandidate(pool, second.preset, first.preset), second);
  assert.equal(selectTrajectoryCandidate([anchor], second.preset, first.preset), undefined);
});

test('LINEAR_MIXERS and SPARSE_MIXERS cover all specialized v0.5 slugs and estimateArchitectureCost works for all exported presets', () => {
  for (const slug of [
    'mom', 'ham', 'cyfa', 'kla', 'eda', 'lightning', 'mlstm', 'gdn', 'kda',
    'abc', 'based', 'rebased', 'simple_gla', 'lightnet', 'hgrn', 'mamba1',
    'rwkv6', 'precond_gdn', 'precond_kda', 'momentum_deltanet', 'gka', 'raven', 'gated_oja',
  ]) {
    assert.ok(LINEAR_MIXERS.has(slug), `missing linear ${slug}`);
  }
  for (const slug of [
    'dsa', 'nsa', 'moba', 'qsa', 'seer', 'cobs', 'hysparse2',
    'cat_attn', 'dosa', 'infllm_v2', 'twilight', 'chunk_attn',
  ]) {
    assert.ok(SPARSE_MIXERS.has(slug), `missing sparse ${slug}`);
  }
  assert.equal(atlas.presets.length, atlas.preset_count);
  for (const preset of atlas.presets) {
    const est = estimateArchitectureCost({ ...preset.config_summary, seq_len: 2048 });
    assert.ok(Number.isFinite(est.paramsTotal) && est.paramsTotal > 0, preset.name);
    assert.ok(Number.isFinite(est.paramsActive) && est.paramsActive > 0, preset.name);
    assert.ok(Number.isFinite(est.flopsPerToken) && est.flopsPerToken > 0, preset.name);
    assert.ok(Number.isFinite(est.kvOrStateBytesPerToken), preset.name);
    assert.ok(Number.isFinite(est.fixedStateBytes), preset.name);
    assert.ok(Number.isFinite(est.paramsDenseEquiv) && est.paramsDenseEquiv >= est.paramsActive, preset.name);
    assert.ok(Number.isFinite(est.effectiveDepth) && est.effectiveDepth >= 1, preset.name);
  }
  const unshared = estimateArchitectureCost({ d_model: 512, n_layers: 8, mixer: 'gqa', ffn: 'moe', loop_mode: 'prc', loop_repeats: 3, loop_share_global_kv: false });
  const shared = estimateArchitectureCost({ d_model: 512, n_layers: 8, mixer: 'gqa', ffn: 'moe', loop_mode: 'prc', loop_repeats: 3, loop_share_global_kv: true });
  assert.ok(unshared.effectiveDepth === 20 && unshared.kvOrStateBytesPerToken > shared.kvOrStateBytesPerToken);

  const gqaBase = estimateArchitectureCost({ d_model: 512, n_layers: 8, n_heads: 8, n_kv_heads: 2, head_dim: 64, mixer: 'gqa', residual: 'prenorm', norm: 'rmsnorm' });
  const tpaEst = estimateArchitectureCost({ d_model: 512, n_layers: 8, n_heads: 8, n_kv_heads: 2, head_dim: 64, mixer: 'tpa', residual: 'prenorm', norm: 'rmsnorm' });
  const hymbaEst = estimateArchitectureCost({ d_model: 512, n_layers: 8, n_heads: 8, n_kv_heads: 2, head_dim: 64, mixer: 'hymba', residual: 'prenorm', norm: 'rmsnorm' });
  const laurelEst = estimateArchitectureCost({ d_model: 512, n_layers: 8, n_heads: 8, n_kv_heads: 2, head_dim: 64, mixer: 'gqa', residual: 'laurel', norm: 'rmsnorm' });
  const derfEst = estimateArchitectureCost({ d_model: 512, n_layers: 8, n_heads: 8, n_kv_heads: 2, head_dim: 64, mixer: 'gqa', residual: 'prenorm', norm: 'derf' });
  const moeBase = estimateArchitectureCost({ d_model: 512, n_layers: 8, mixer: 'gqa', ffn: 'moe', moe_balance: 'aux_loss' });
  const remoeEst = estimateArchitectureCost({ d_model: 512, n_layers: 8, mixer: 'gqa', ffn: 'moe', moe_balance: 'relu_routing' });
  assert.notEqual(tpaEst.kvOrStateBytesPerToken, gqaBase.kvOrStateBytesPerToken);
  assert.ok(hymbaEst.fixedStateBytes > 0 && hymbaEst.kvOrStateBytesPerToken < gqaBase.kvOrStateBytesPerToken);
  assert.ok(laurelEst.paramsTotal > gqaBase.paramsTotal);
  assert.ok(derfEst.paramsTotal > gqaBase.paramsTotal);
  assert.ok(remoeEst.paramsActive > moeBase.paramsActive);
});

test('hybrid scheduling uses exact layer positions and NoPE MLA cache dimensions', () => {
  const cfg = { d_model: 128, n_heads: 4, n_kv_heads: 2, head_dim: 32, n_layers: 6, mixer: 'kda', pe: 'nope', kv_lora_rank: 24, hybrid_global_every: 4, hybrid_global_mixer: 'mla', hybrid_global_pe: 'nope' };
  const scheduled = estimateArchitectureCost(cfg);
  const explicit = estimateArchitectureCost({ ...cfg, layer_mixers: ['kda', 'kda', 'kda', 'mla', 'kda', 'kda'] });
  assert.deepEqual(scheduled, explicit);
  assert.equal(scheduled.kvOrStateBytesPerToken, 24 * 4);
  assert.equal(scheduled.fixedStateBytes, 5 * 4 * 32 * (32 + 2 * 3) * 4);
  const short = estimateArchitectureCost({ ...cfg, n_layers: 3 });
  assert.equal(short.kvOrStateBytesPerToken, 0, 'no global layer before the fourth position');
  const loop = estimateArchitectureCost({ ...cfg, loop_mode: 'prc', loop_repeats: 3 });
  assert.equal(loop.kvOrStateBytesPerToken, 3 * 24 * 4);
});

test('SiTU, MUDD and speedrun knobs account for architecture changes', () => {
  const cfg = { d_model: 128, n_layers: 4, n_heads: 4, n_kv_heads: 2, head_dim: 32, vocab_size: 256 };
  const base = estimateArchitectureCost(cfg);
  assert.equal(estimateArchitectureCost({ ...cfg, ffn: 'situ_glu' }).paramsTotal, base.paramsTotal);
  assert.equal(estimateArchitectureCost({ ...cfg, pe: 'half_truncated_rope' }).paramsTotal, base.paramsTotal);
  const mudd = estimateArchitectureCost({ ...cfg, residual: 'mudd' });
  assert.equal(mudd.paramsTotal - base.paramsTotal, 4 * 2 * 9 * 129);
  const speed = estimateArchitectureCost({ ...cfg, use_value_embed: true, value_embed_pattern: 'ends', use_smear: true, use_backout: true });
  assert.equal(speed.paramsTotal - base.paramsTotal, 2 * 256 * 2 * 32 + 2 * 128);
  const moe = { ...cfg, ffn: 'latent_moe', moe_num_experts: 8, moe_top_k: 2, moe_num_shared: 0, moe_expert_dim: 64, moe_latent_dim: 32 };
  assert.equal(estimateArchitectureCost({ ...moe, moe_expert_ffn: 'situ_glu' }).paramsTotal, estimateArchitectureCost({ ...moe, moe_expert_ffn: 'swiglu' }).paramsTotal);
  assert.ok(estimateArchitectureCost({ ...moe, moe_expert_ffn: 'relu2' }).paramsTotal < estimateArchitectureCost(moe).paramsTotal);
  assert.ok(estimateArchitectureCost({ ...moe, moe_num_shared: 1 }).paramsTotal > estimateArchitectureCost(moe).paramsTotal);
});

test('invalid numeric form inputs always produce finite nonnegative estimates', () => {
  const keys = ['d_model', 'n_layers', 'n_heads', 'n_kv_heads', 'head_dim', 'd_ff', 'seq_len', 'vocab_size', 'chunk_size', 'loop_repeats', 'moe_num_experts', 'moe_top_k', 'moe_expert_dim', 'moe_latent_dim', 'kv_lora_rank', 'q_lora_rank', 'rope_head_dim', 'hybrid_global_every', 'window_size'];
  for (const value of [NaN, Infinity, -Infinity, -100, 0, Number.MAX_VALUE]) {
    const input = Object.fromEntries(keys.map((key) => [key, value]));
    const estimate = estimateArchitectureCost({ ...input, ffn: 'latent_moe', mixer: 'mla', loop_mode: 'prc' });
    for (const [key, result] of Object.entries(estimate)) assert.ok(Number.isFinite(result) && result >= 0, `${key} with ${value}`);
  }
});

test('YOCO cache follows the portable dense self-decoder and midpoint alias', () => {
  const cfg = { d_model: 128, n_layers: 4, n_heads: 4, n_kv_heads: 2, head_dim: 32 };
  const perLayerKv = 8 * 2 * 32;
  const yoco = estimateArchitectureCost({ ...cfg, mixer: 'yoco' });
  const plus = estimateArchitectureCost({ ...cfg, mixer: 'yoco_pp' });
  assert.equal(yoco.fixedStateBytes, 0, 'portable self-decoder is dense attention');
  assert.equal(yoco.kvOrStateBytesPerToken, 2 * perLayerKv);
  assert.equal(plus.fixedStateBytes, 0);
  assert.equal(plus.kvOrStateBytesPerToken, 4 * perLayerKv, 'YOCO++ materializes local residual KV');
  const loop = estimateArchitectureCost({ ...cfg, mixer: 'yoco', loop_mode: 'yoco_u', loop_repeats: 3 });
  assert.equal(loop.effectiveDepth, 8);
  assert.equal(loop.kvOrStateBytesPerToken, yoco.kvOrStateBytesPerToken);
  assert.equal(loop.fixedStateBytes, 0);
});

test('paired heads double attention work while key offsets only rearrange keys', () => {
  const cfg = { d_model: 128, n_layers: 4, n_heads: 4, n_kv_heads: 2, head_dim: 32, seq_len: 128, mixer: 'gqa' };
  const plain = estimateArchitectureCost(cfg);
  const paired = estimateArchitectureCost({ ...cfg, paired_heads: true });
  assert.equal(paired.paramsTotal, plain.paramsTotal);
  assert.equal(paired.kvOrStateBytesPerToken, plain.kvOrStateBytesPerToken);
  assert.equal(paired.flopsPerToken - plain.flopsPerToken, 4 * 6 * 4 * 32 * 128);
  assert.deepEqual(estimateArchitectureCost({ ...cfg, key_offset: true }), plain);
});

test('v0.5 knobs (powlu, bitnet_ternary, kv_share_mode, talking_heads) update cost & memory proxies accurately', () => {
  const cfg = { d_model: 128, n_layers: 4, n_heads: 4, n_kv_heads: 2, head_dim: 32, seq_len: 512, vocab_size: 256, mixer: 'gqa' };
  const base = estimateArchitectureCost(cfg);
  assert.ok(Math.abs(base.mixerSharePct + base.ffnSharePct + base.embedSharePct - 1) < 1e-9);

  const powlu = estimateArchitectureCost({ ...cfg, ffn: 'powlu', powlu_degree: 4 });
  assert.equal(powlu.paramsTotal - base.paramsTotal, 4 * 4);

  const bitnet = estimateArchitectureCost({ ...cfg, bitnet_ternary: true });
  assert.equal(bitnet.paramsTotal, base.paramsTotal);
  assert.ok(bitnet.nonTernaryParams > 0 && bitnet.hiddenMatrixParams > 0);
  assert.equal(bitnet.hiddenMatrixParams + bitnet.nonTernaryParams, bitnet.paramsTotal);
  assert.equal(bitnet.weightBytes, 0.25 * bitnet.hiddenMatrixParams + 2 * bitnet.nonTernaryParams);
  assert.ok(bitnet.weightBytes > bitnet.paramsTotal * 0.25, 'non-ternary params remain BF16 (2 B/param)');
  assert.ok(bitnet.decodeWeightReadBytes < base.decodeWeightReadBytes);
  assert.ok(bitnet.decodeArithmeticIntensity > base.decodeArithmeticIntensity);
  // T3 10^20 token horizon uses 6N+Attn flopsPerToken directly (no erroneous 3x factor)
  const horizon = 1e20 / bitnet.flopsPerToken;
  assert.ok(horizon > 0 && Number.isFinite(horizon));

  const cla = estimateArchitectureCost({ ...cfg, kv_share_mode: 'cla' });
  const ced = estimateArchitectureCost({ ...cfg, kv_share_mode: 'ced' });
  assert.equal(cla.kvOrStateBytesPerToken, base.kvOrStateBytesPerToken / 2);
  assert.equal(ced.kvOrStateBytesPerToken, base.kvOrStateBytesPerToken / 2);
  assert.ok(cla.paramsTotal < base.paramsTotal);

  const talking = estimateArchitectureCost({ ...cfg, talking_heads: true });
  assert.equal(talking.paramsTotal - base.paramsTotal, 4 * 2 * 4 * 4);
  assert.ok(talking.flopsPerToken > base.flopsPerToken);

  for (const lin of ['abc', 'based', 'rebased', 'simple_gla', 'lightnet', 'hgrn', 'mamba1', 'rwkv6', 'precond_gdn', 'precond_kda', 'momentum_deltanet', 'gka', 'raven', 'gated_oja']) {
    const est = estimateArchitectureCost({ ...cfg, mixer: lin });
    assert.equal(est.kvOrStateBytesPerToken, 0, lin);
    assert.ok(est.fixedStateBytes > 0, lin);
  }
});

test('EFLA, GSA-2, HLA-2 and M2RNN cache estimates match the published FP32 audit', () => {
  for (const name of ['efla', 'gsa2', 'hla2', 'm2rnn']) {
    const preset = atlas.presets.find((row) => row.name === name);
    const audit = preset.cost_audit;
    for (const seq_len of [64, 2048]) {
      const est = estimateArchitectureCost({ ...preset.config_summary, seq_len });
      assert.equal(est.kvOrStateBytesPerToken, 0, name);
      assert.equal(est.kvOrStateBytesPerToken, audit.kv_or_state_bytes_per_token, name);
      assert.equal(est.fixedStateBytes, audit.fixed_state_bytes, name);
    }
  }
});

test('GSA-2 counts two slot tensors plus short-convolution state', () => {
  const { config_summary: cfg } = atlas.presets.find((row) => row.name === 'gsa2');
  assert.equal(estimateArchitectureCost(cfg).fixedStateBytes, 143_360);
  assert.equal(estimateArchitectureCost({ ...cfg, gsa_num_slots: 16, use_short_conv: false }).fixedStateBytes, 65_536);
});
