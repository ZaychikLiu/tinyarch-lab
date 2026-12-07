import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { build } from 'vite';
import { spawnSync } from 'node:child_process';
import { createPresetConfig, serializeComposerConfig } from '../src/lib/composerConfig.ts';
import {
  ConfigSummarySchema,
  PresetRecordSchema,
  isVerifiedArxivId,
  parseAblationsPayload,
  parseArenaCards,
  parseArenaTrajectories,
  parseBenchmarkData,
  parseCoreResults,
  parseFixedTppLadder,
  parseLabsTracksPayload,
  parseResearchAtlas,
  parseScalingSystemsPayload,
  parseSearchIndex,
  parseT1Bridge,
  parseT2Scaling,
  parseT3LoopedR4Moe,
  parseT3Scaling,
  parseUniversalScalingReference,
} from '../src/lib/schemas.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const readJson = (rel) => JSON.parse(fs.readFileSync(path.join(ROOT, 'src/data', rel), 'utf8'));

test('copy config JSON preserves the canonical LMConfig for atlas presets', () => {
  const expected = {
    loomformer: { loom_drop_qkv_proj: true },
    t3_looped_r4_moe: { moe_dense_prefix_layers: 1, loop_repeats: 4 },
    loop_hybrid_kda_mla_moe: { layer_mixers: ['gqa', 'kda', 'mla', 'gqa'], loop_share_global_kv: true },
  };
  const { presets } = parseResearchAtlas(readJson('research_atlas.json'));
  for (const [name, fields] of Object.entries(expected)) {
    const preset = presets.find((record) => record.name === name);
    const config = createPresetConfig(preset, { seq_len: 2048, loop_repeats: 2 });
    const copied = JSON.parse(serializeComposerConfig(config));
    assert.deepEqual(copied, preset.config_summary, name);
    for (const [field, value] of Object.entries(fields)) {
      assert.deepEqual(copied[field], value, `${name}.${field}`);
    }
  }
});

test('benchmark_data, research_atlas, t3_scaling, and arena_cards satisfy strict Zod contracts', () => {
  const benchmark = parseBenchmarkData(readJson('benchmark_data.json'));
  const atlas = parseResearchAtlas(readJson('research_atlas.json'));
  const t3 = parseT3Scaling(readJson('t3_scaling.json'));
  const arena = parseArenaCards(readJson('arena_cards.json'));
  const trajectories = parseArenaTrajectories(readJson('arena_trajectories.json'));
  assert.ok(trajectories.length >= 1);
  assert.ok(trajectories.every((tr) => tr.rounds.length >= 1 && Number.isFinite(tr.winner_dev_bpb)));

  assert.equal(benchmark.isoflop.tier, 'T0-v2');
  assert.ok(benchmark.isoflop.results.length > 0);
  assert.ok(benchmark.isoflop.results.every((r) => (r.fairness?.protocol_valid ?? r.admitted) === true));
  const nonAnchorRows = benchmark.isoflop.results.filter((r) => !r.fairness?.is_anchor && r.preset !== 'dense_gqa');
  assert.ok(nonAnchorRows.length > 0);
  assert.ok(nonAnchorRows.every((r) => r.fairness?.details?.statistics?.fwer_num_tests === 109));

  assert.equal(atlas.preset_count, atlas.presets.length);
  assert.ok(atlas.presets.length > 0);
  assert.equal(atlas.plugin_count, Object.keys(atlas.plugins).length);
  assert.equal(atlas.plugin_count, 47);
  assert.equal(Object.keys(atlas.plugins).length, 47);
  assert.ok(atlas.landscape.optimizer_count >= benchmark.optimizers.results.length);
  assert.equal(benchmark.conjectures.lab_count, Object.keys(benchmark.conjectures.labs).length);
  assert.equal(atlas.landscape.rule_count, atlas.engineering_rules.length);
  assert.equal(Object.keys(benchmark.ablations.suites).length, atlas.landscape.ablation_suite_count);
  assert.equal(benchmark.vertical_tracks.gym_demo.smoke_passed, true);

  assert.equal(t3.tier, 'T3');
  assert.equal(t3.cells.length, 16);
  assert.ok(t3.cells.every((c) => ['open', 'claimed', 'completed'].includes(c.status)));
  assert.ok(t3.cells.every((c) => c.status === 'open'));
  assert.ok(
    t3.cells
      .filter((c) => c.status === 'open')
      .every((c) => (c.val_loss ?? null) === null && (c.core_score ?? null) === null && (c.val_bpb ?? null) === null),
  );

  const t2 = parseT2Scaling(readJson('t2_50b.json'));
  assert.equal(t2.tier, 'T2');
  assert.ok(t2.cells.length > 0);
  assert.ok(t2.cells.every((c) => ['open', 'claimed', 'completed'].includes(c.status)));
  assert.ok(t2.cells.every((c) => c.status === 'open'));
  assert.ok(
    t2.cells
      .filter((c) => c.status === 'open')
      .every((c) => (c.val_bpb ?? null) === null && (c.core_score ?? null) === null),
  );

  assert.ok(arena.length >= 2);
});

test('exported observatory data passes the shared public hygiene policy', () => {
  const result = spawnSync('python3', ['-c',
    'import json, runpy, sys; report = runpy.run_path("tinyarch_lab/checks/public.py")["check_public_repo"](); print(json.dumps(report)); sys.exit(not report["passed"])',
  ], {
    cwd: path.resolve(ROOT, '..'), encoding: 'utf8',
    env: { ...process.env, OMP_NUM_THREADS: '1' },
  });
  assert.equal(result.status, 0, result.stdout + result.stderr);
});

test('optional catalog and telemetry fields preserve compatibility without fixed counts', () => {
  const raw = readJson('benchmark_data.json');
  const old = structuredClone(raw);
  delete old.systems.hardware;
  delete old.parity.precision;
  delete old.ablations.suite_count;
  assert.equal(parseBenchmarkData(old).isoflop.results.length, raw.isoflop.results.length);
  raw.systems.hardware = [{ id: 'test_device', memory_gb: 80, hbm_bw_tb_s: 3, bf16_tflops: 900 }];
  raw.parity.precision = { custom_regime: { max_abs_diff: 0.001 } };
  raw.ablations.suite_count = Object.keys(raw.ablations.suites).length;
  const parsed = parseBenchmarkData(raw);
  assert.equal(parsed.systems.hardware[0].id, 'test_device');
  assert.deepEqual(parsed.parity.precision, raw.parity.precision);
  assert.equal(parsed.ablations.suite_count, raw.ablations.suite_count);
});

test('nested measured fields reject non-finite values', () => {
  const raw = readJson('benchmark_data.json');
  raw.systems.roofline[0].prefill_ai = Infinity;
  assert.throws(() => parseBenchmarkData(raw));
});


test('catalog matches v0.5/v0.6/v0.7 exported architectures, optimizers, and labs', () => {
  const atlas = parseResearchAtlas(readJson('research_atlas.json'));
  const benchmark = parseBenchmarkData(readJson('benchmark_data.json'));
  const isV08Export = atlas.landscape.optimizer_count >= 41;
  const isV07Export = atlas.landscape.optimizer_count >= 30;
  const isV06Export = atlas.preset_count >= 258;
  assert.ok(
    atlas.preset_count === 244 || atlas.preset_count === 258 || atlas.preset_count === 298,
    `unexpected preset_count ${atlas.preset_count}`,
  );
  assert.equal(atlas.landscape.optimizer_count, isV08Export ? 41 : isV07Export ? 30 : isV06Export ? 29 : 28);
  assert.equal(atlas.landscape.conjecture_lab_count, benchmark.conjectures.lab_count);
  assert.ok(benchmark.conjectures.lab_count >= (isV07Export ? 45 : 42));
  for (const name of ['k3', 'nanogpt_speedrun', 'situ_glu_gqa', 'mudd_gqa', 'half_trunc_rope_gqa', 'isru_softcap_gqa', 'tsallis_fy_gqa', 'paired_head_gqa', 'stable_gdn2_dclamp', 'stable_gdn2_jproj', 'moe_no_renorm']) {
    const preset = atlas.presets.find((p) => p.name === name);
    assert.ok(preset, name);
    assert.equal(preset.cost_audit_complete, true, name);
    assert.ok(preset.cost_audit.params_total > 0, name);
  }
});

test('new config fields and optional v0.5 payloads are validated rather than silently passed through', () => {
  const schema = ConfigSummarySchema.partial();
  assert.equal(
    schema.parse({
      softcap_mode: 'isru',
      lm_loss_mode: 'tsallis_fy',
      lm_loss_alpha: 1.5,
      stable_gdn2_mode: 'j_proj',
      value_embed_pattern: 'ends',
      moe_expert_ffn: 'situ_glu',
      kv_share_mode: 'cla',
      kv_share_tail_layers: 2,
      kv_equal_global_only: true,
      talking_heads: true,
      bitnet_ternary: true,
      gka_ridge_ratio: 0.02,
      gka_cheb_iters: 8,
      twilight_top_p: 0.9,
      powlu_degree: 3,
      attn_temp_mode: 'irope',
      attn_temp_scale: 0.1,
      attn_temp_floor: 8192,
      hybrid_global_rope_base: 100000,
      attn_logit_softcap: null,
      use_layer_scalar: true,
      lm_z_loss_coef: 1e-4,
      mtp_mode: 'sequential_block',
    }).kv_share_mode,
    'cla',
  );
  assert.equal(schema.safeParse({ lm_loss_mode: 'brier', stable_gdn2_mode: 'ellipsoid', mtp_mode: 'top_soft' }).success, true);
  for (const bad of [
    { softcap_mode: 'unknown' },
    { lm_loss_mode: 'unknown' },
    { stable_gdn2_mode: 'unknown' },
    { value_embed_pattern: 'unknown' },
    { kv_share_mode: 'unknown' },
    { attn_temp_mode: 'unknown' },
    { mtp_mode: 'unknown' },
    { talking_heads: 'yes' },
    { bitnet_ternary: 1 },
    { paired_heads: 'true' },
    { moe_renorm: 0 },
    { lm_loss_alpha: Infinity },
    { situ_beta1: NaN },
    { gka_ridge_ratio: Infinity },
    { lm_z_loss_coef: NaN },
  ]) {
    assert.equal(schema.safeParse(bad).success, false);
  }

  const raw = readJson('benchmark_data.json');
  raw.t2_50b = { schema: 'tinyarch-lab-t2-50b-v1', tier: 'T2', status: 'open', cells: [{ id: 'dense_gqa', status: 'open', core_score: null }] };
  raw.kernel_capabilities = { schema: 'tinyarch-lab-kernel-capabilities-v1', torch: true, cuda: false };
  raw.vertical_tracks.kernel_capabilities = { schema: 'tinyarch-lab-kernel-capabilities-v1', torch: true, cuda: false, linear_triton: false };
  raw.vertical_tracks.multimodal_demo = {
    schema: 'tinyarch-lab-multimodal-demo-v1',
    tier: 'T0',
    status: 'scaffold_verified',
    preset: 'dense_gqa',
    vision_tokens: 4,
    text_tokens: 8,
    loss: 5.5,
    grads_finite: true,
    note: 'smoke check',
  };
  raw.isoflop.results[0] = {
    ...raw.isoflop.results[0],
    track: 'moe_240_tpp',
    eval_mode: 'unweighted_bpb_probe',
    above_noise_floor: true,
    noise_floor: 0.004,
    seed_std: { val_bpb: 0.0021, mqar_acc: 0.015 },
    ci_95: { val_bpb: [2.41, 2.42] },
    copy_induction: 0.62,
    state_tracking: 0.58,
    fairness: {
      schema: 'tinyarch-lab-fairness-ledger-v1',
      admitted: true,
      badge: 'ADMITTED',
      eval_mode: 'unweighted_bpb_probe',
      triple_aligned: true,
      health_passed: true,
      statistically_significant: true,
      above_noise_floor: true,
      hpo_budget_matched: true,
      rel_flops_err: 0.004,
      cumulative_flops_err: 0.008,
      disqualification_reasons: [],
    },
    mds6: {
      schema: 'tinyarch-lab-diag-v1',
      composite_score: 0.72,
      all_finite: true,
      axes_above_noise_floor: ['recall_needle', 'state_tracking', 'copy_induction', 'long_context_slope'],
      axis_scores: {
        recall_needle: 0.81,
        state_tracking: 0.64,
        copy_induction: 0.75,
        long_context_slope: 0.70,
        tokenizer_audit_bpb: 0.66,
        spike_forensics: 0.76,
      },
    },
  };
  const parsed = parseBenchmarkData(raw);
  assert.equal(parsed.t2_50b.status, 'open');
  assert.equal(parsed.kernel_capabilities.torch, true);
  assert.equal(parsed.vertical_tracks.kernel_capabilities.linear_triton, false);
  assert.equal(parsed.vertical_tracks.multimodal_demo.grads_finite, true);
  assert.equal(parsed.isoflop.results[0].fairness?.badge, 'ADMITTED');
  assert.equal(parsed.isoflop.results[0].mds6?.composite_score, 0.72);

  const badT0v2 = structuredClone(raw);
  badT0v2.isoflop.results[0].mds6 = { composite_score: NaN };
  assert.throws(() => parseBenchmarkData(badT0v2));
});

test('v0.7 fixed_tpp_ladder and universal_scaling_reference schemas enforce open status and finite values', () => {
  const rawLadder = readJson('fixed_tpp_ladder.json');
  const ladder = parseFixedTppLadder(rawLadder);
  assert.equal(ladder.schema, 'tinyarch-lab-fixed-tpp-ladder-v1');
  assert.equal(ladder.status, 'open');
  assert.equal(ladder.cells.length, 80);
  assert.ok(ladder.cells.every((c) => ['open', 'claimed', 'completed'].includes(c.status)));
  assert.ok(
    ladder.cells.every(
      (c) => c.status === 'open' && c.val_loss === null && c.core_score === null,
    ),
  );

  const completedLadder = structuredClone(rawLadder);
  completedLadder.cells[0].status = 'completed';
  completedLadder.cells[0].val_loss = 2.15;
  completedLadder.cells[0].core_score = 0.42;
  assert.equal(parseFixedTppLadder(completedLadder).cells[0].status, 'completed');

  const openWithScore = structuredClone(rawLadder);
  openWithScore.cells[0].status = 'open';
  openWithScore.cells[0].val_loss = 2.15;
  assert.throws(() => parseFixedTppLadder(openWithScore));

  const badStatus = structuredClone(rawLadder);
  badStatus.cells[0].status = 'fabricated';
  assert.throws(() => parseFixedTppLadder(badStatus));

  const rawT3 = readJson('t3_scaling.json');
  const completedT3 = structuredClone(rawT3);
  completedT3.cells[0].status = 'completed';
  completedT3.cells[0].val_loss = 2.05;
  assert.equal(parseT3Scaling(completedT3).cells[0].status, 'completed');

  const badT3Status = structuredClone(rawT3);
  badT3Status.cells[0].status = 'fabricated';
  assert.throws(() => parseT3Scaling(badT3Status));

  const badT3OpenScore = structuredClone(rawT3);
  badT3OpenScore.cells[0].val_loss = 2.0;
  assert.throws(() => parseT3Scaling(badT3OpenScore));

  const rawT2 = readJson('t2_50b.json');
  const completedT2 = structuredClone(rawT2);
  completedT2.cells[0].status = 'completed';
  completedT2.cells[0].val_bpb = 1.85;
  completedT2.cells[0].core_score = 0.51;
  assert.equal(parseT2Scaling(completedT2).cells[0].status, 'completed');

  const badT2Status = structuredClone(rawT2);
  badT2Status.cells[0].status = 'fabricated';
  assert.throws(() => parseT2Scaling(badT2Status));

  const badT2OpenScore = structuredClone(rawT2);
  badT2OpenScore.cells[0].core_score = 0.5;
  assert.throws(() => parseT2Scaling(badT2OpenScore));

  const atlas = readJson('research_atlas.json');
  const samplePreset = structuredClone(atlas.presets[0]);
  assert.equal(PresetRecordSchema.safeParse({ ...samplePreset, public_url: 'https://arxiv.org/abs/2305.13245', fidelity_tier: 'T0-v2' }).success, true);
  assert.equal(PresetRecordSchema.safeParse({ ...samplePreset, public_url: 'http://example.com' }).success, false);
  assert.equal(PresetRecordSchema.safeParse({ ...samplePreset, public_url: 'javascript:alert(1)' }).success, false);
  assert.equal(PresetRecordSchema.safeParse({ ...samplePreset, arxiv_id: 'not-an-arxiv-id' }).success, false);
  assert.equal(isVerifiedArxivId('2305.13245'), true);
  assert.equal(isVerifiedArxivId('2305.13245v2'), true);
  assert.equal(isVerifiedArxivId(''), false);

  const badMetric = structuredClone(rawLadder);
  badMetric.cells[0].val_loss = Infinity;
  assert.throws(() => parseFixedTppLadder(badMetric));

  const rawUniversal = {
    schema: 'tinyarch-lab-universal-scaling-reference-v1',
    synthetic_reference: true,
    t0_micro_extrapolation_prohibited: true,
    schedules: {
      cosine: {
        synthetic_reference: true,
        schedule: 'cosine',
        L_star: 1.7596,
        alpha: 15.4643,
        beta: 0.08117,
        T_offset: 30.672,
        L_offset: 1.7598,
        collapse_r2: 0.999982,
        collapse_rmse: 0.001538,
        parametric_phi: { A: 1.0, Q: 0.5, R: 0.2, S0: 0.05, fitted_phi: [2.345, 1.2137, 1.0] },
        early_stop_20pct: { prefix_fraction: 0.2, true_terminal_loss: 2.16, predicted_terminal_loss: 2.1605, anchored_terminal_loss: 2.1578, anomaly_detected: false },
        scale_regime_guard: { extrapolation_valid: true, warnings: [] },
      },
      constant_contrast: {
        synthetic_reference: true,
        schedule: 'constant',
        collapse_r2: 0.999983,
        collapse_rmse: 0.001714,
        scale_regime_guard: { extrapolation_valid: false, warnings: ['Constant LR lacks decay phase'] },
      },
    },
    horizon_scaling_rules: {
      sqrt_t: { lr: 5e-4, weight_decay: 0.05, cumulative_decay_exposure_ratio: 1.0 },
    },
  };
  const parsedUniversal = parseUniversalScalingReference(rawUniversal);
  assert.equal(parsedUniversal.schedules?.cosine.collapse_r2, 0.999982);
  assert.equal(parsedUniversal.schedules?.constant_contrast.scale_regime_guard?.extrapolation_valid, false);

  const badUniversal = structuredClone(rawUniversal);
  badUniversal.schedules.cosine.T_offset = NaN;
  assert.throws(() => parseUniversalScalingReference(badUniversal));

  const rawBench = readJson('benchmark_data.json');
  rawBench.fixed_tpp_ladder = rawLadder;
  rawBench.universal_scaling_reference = rawUniversal;
  const parsedBench = parseBenchmarkData(rawBench);
  assert.equal(parsedBench.fixed_tpp_ladder?.cells.length, 80);
  assert.equal(parsedBench.universal_scaling_reference?.schedules?.cosine.schedule, 'cosine');
});

test('frontend 41 optimizer choices and exported catalog agree with backend registrations', async () => {
  const { COMPOSER_OPTIMIZERS } = await import('../src/lib/composerConfig.ts');
  assert.equal(COMPOSER_OPTIMIZERS.length, 41);
  const result = spawnSync('python3', ['-B', '-c', `
import ast, json, runpy
from tinyarch_lab.models.registry import PRESETS

def assignment(filename, name):
    tree = ast.parse(open(filename).read())
    return next(node.value for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets))
optimizers = list(runpy.run_path('tinyarch_lab/optim/registry.py')['CORE_OPTIMIZERS'])
presets = ast.literal_eval(assignment('tinyarch_lab/experiments/runner.py', 'DEFAULT_PRESETS'))
labs = assignment('tinyarch_lab/experiments/conjectures.py', '_SPECS')
parity = next(n for n in ast.parse(open('tinyarch_lab/experiments/runner.py').read()).body if isinstance(n, ast.FunctionDef) and n.name == 'run_parity_matrix')
print(json.dumps({'parity_presets': ast.literal_eval(parity.args.defaults[0]), 'optimizers': optimizers, 'default_presets': presets, 'labs': [ast.literal_eval(row.elts[0]) for row in labs.elts], 'presets': list(PRESETS)}))
`], { cwd: path.resolve(ROOT, '..'), encoding: 'utf8', env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } });
  assert.equal(result.status, 0, result.stderr);
  const backend = JSON.parse(result.stdout);
  assert.deepEqual([...COMPOSER_OPTIMIZERS], backend.optimizers);
  const atlas = parseResearchAtlas(readJson('research_atlas.json'));
  const core = parseCoreResults(readJson('core_results.json'));
  const idx = parseSearchIndex(readJson('search_index.json'));
  assert.deepEqual(atlas.presets.map((p) => p.name).sort(), [...backend.presets].sort());
  assert.deepEqual(idx.presets.map((p) => p.name).sort(), [...backend.presets].sort());
  assert.deepEqual(core.isoflop.results.map((p) => p.preset).sort(), backend.default_presets.sort());
  assert.deepEqual(core.optimizers.results.map((p) => p.optimizer).sort(), [...backend.optimizers].sort());
  assert.deepEqual(idx.optimizers.toSorted(), [...backend.optimizers].sort());
  assert.deepEqual(core.parity.results.map((p) => p.preset).sort(), backend.parity_presets.sort());
  assert.deepEqual(idx.labs.map((lab) => lab.id).sort(), backend.labs.sort());
});

test('production build emits all required runtime JSON assets under data/', async () => {
  const bundle = await build({ root: ROOT, build: { write: false }, logLevel: 'error' });
  const files = new Set(bundle.output.map((entry) => entry.fileName));
  for (const name of [
    'core_results', 'ablations_data', 'labs_tracks_data', 'scaling_systems_data',
    'search_index', 'research_atlas', 'arena_cards', 'arena_trajectories', 'fixed_tpp_ladder',
    't1_bridge', 't2_50b', 't3_scaling', 't3_looped_r4_moe',
  ]) {
    assert.ok(files.has(`data/${name}.json`), `missing runtime asset data/${name}.json`);
  }
});

test('t3_looped_r4_moe manifest exposes 7 open T3 r=4 cells', () => {
  const raw = readJson('t3_looped_r4_moe.json');
  const manifest = parseT3LoopedR4Moe(raw);
  assert.equal(manifest.cells.length, 7);
  assert.equal(new Set(manifest.cells.map((c) => c.id)).size, 7);
  assert.ok(manifest.cells.every((c) => c.status === 'open'));
  raw.cells[0].val_bpb = 1.9;
  assert.throws(() => parseT3LoopedR4Moe(raw));
});

test('T1-Bridge manifest exposes 24 open real-corpus cells', () => {
  const raw = readJson('t1_bridge.json');
  const manifest = parseT1Bridge(raw);
  assert.equal(manifest.cells.length, 24);
  assert.equal(new Set(manifest.cells.map((c) => c.id)).size, 24);
  assert.ok(manifest.cells.every((c) => c.status === 'open'));
  raw.cells[0].val_loss = 1.4;
  assert.throws(() => parseT1Bridge(raw));
});

test('split static JSON payloads satisfy strict Zod contracts', () => {
  const core = parseCoreResults(readJson('core_results.json'));
  const abl = parseAblationsPayload(readJson('ablations_data.json'));
  const labs = parseLabsTracksPayload(readJson('labs_tracks_data.json'));
  const scalingSys = parseScalingSystemsPayload(readJson('scaling_systems_data.json'));
  const idx = parseSearchIndex(readJson('search_index.json'));
  assert.ok(core.isoflop.results.length > 0);
  assert.ok(Object.keys(abl.ablations.suites).length >= 20);
  assert.equal(labs.conjectures.lab_count, 45);
  assert.ok(scalingSys.scaling.results.length > 0);
  assert.ok(idx.presets.length >= 258);
});
