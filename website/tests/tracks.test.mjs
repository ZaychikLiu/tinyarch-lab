import assert from 'node:assert/strict';
import test from 'node:test';
import {
  extractCi95,
  extractMds6Scores,
  extractNoiseFloor,
  extractProbeScore,
  extractSeedStd,
  fairnessBadgeRank,
  hydrateConfigSummary,
  inferRunFamily,
  isMoeRun,
  matchesTrack,
  resolveEvalMode,
  resolveFairnessDisplay,
  TRACK_ORDER,
} from '../src/lib/tracks.ts';

test('TRACK_ORDER exposes 7 observatory track filters and filters Dense vs MoE/Hybrid/Looped/Sparse/Residual cleanly', () => {
  assert.deepEqual([...TRACK_ORDER], [
    'all',
    'dense',
    'moe_240_tpp',
    'hybrid',
    'looped',
    'sparse',
    'residual',
  ]);

  const denseRow = {
    preset: 'dense_gqa',
    config_summary: { mixer: 'gqa', ffn: 'swiglu', residual: 'prenorm', loop_mode: 'none', memory_aug: 'none' },
  };
  const moeRow = {
    preset: 't3_moe_relu2',
    config_summary: { mixer: 'gqa', ffn: 'moe', residual: 'prenorm', loop_mode: 'none', moe_num_experts: 8 },
  };
  const loopedRow = {
    preset: 'loop_prc_gqa',
    config_summary: { mixer: 'gqa', ffn: 'swiglu', loop_mode: 'prc', loop_repeats: 3 },
  };
  const hybridRow = {
    preset: 'k3',
    config_summary: { mixer: 'kda', ffn: 'latent_moe', hybrid_global_every: 4, hybrid_global_mixer: 'mla' },
  };
  const sparseRow = {
    preset: 'dsa_gqa',
    config_summary: { mixer: 'dsa', ffn: 'swiglu' },
  };
  const residualRow = {
    preset: 'mhc_gqa',
    config_summary: { mixer: 'gqa', ffn: 'swiglu', residual: 'mhc' },
  };

  assert.equal(isMoeRun(denseRow), false);
  assert.equal(isMoeRun(moeRow), true);
  assert.equal(isMoeRun(hybridRow), true);
  assert.equal(matchesTrack(denseRow, 'dense'), true);
  assert.equal(matchesTrack(denseRow, 'moe_240_tpp'), false);
  assert.equal(matchesTrack(moeRow, 'moe_240_tpp'), true);
  assert.equal(matchesTrack(moeRow, 'dense'), false);
  assert.equal(matchesTrack(loopedRow, 'looped'), true);
  assert.equal(matchesTrack(hybridRow, 'hybrid'), true);
  assert.equal(matchesTrack(sparseRow, 'sparse'), true);
  assert.equal(matchesTrack(residualRow, 'residual'), true);

  assert.equal(inferRunFamily(denseRow), 'baseline');
  assert.equal(inferRunFamily(hybridRow), 'hybrid');
  assert.equal(inferRunFamily(loopedRow), 'looped');
  assert.equal(inferRunFamily(sparseRow), 'sparse');
  assert.equal(inferRunFamily(residualRow), 'residual');

  const explicitOverride = { preset: 'custom_moe', track: 'moe_240_tpp', config_summary: { mixer: 'gqa', ffn: 'swiglu' } };
  assert.equal(matchesTrack(explicitOverride, 'moe_240_tpp'), true);
  assert.equal(matchesTrack(explicitOverride, 'dense'), false);
});

test('T0-v2 FairnessLedger, MDS-6, CI95, noise_floor, seed_std, and probe extractors work cleanly', () => {
  const admitted = resolveFairnessDisplay(
    {
      admitted: true,
      rel_flops_err: 0.002,
      cumulative_flops_err: 0.004,
      fairness: {
        schema: 'tinyarch-lab-fairness-ledger-v1',
        admitted: true,
        badge: 'ADMITTED',
        eval_mode: 'unweighted_bpb_probe',
        above_noise_floor: true,
        disqualification_reasons: [],
      },
    },
    'en',
  );
  assert.equal(admitted.status, 'admitted');
  assert.equal(admitted.label, 'Fair Admitted');

  const disqualified = resolveFairnessDisplay(
    {
      admitted: false,
      rel_flops_err: 0.03,
      cumulative_flops_err: 0.04,
      fairness: {
        schema: 'tinyarch-lab-fairness-ledger-v1',
        admitted: false,
        badge: 'DISQUALIFIED',
        eval_mode: 'loss_only',
        disqualification_reasons: ['eval_mode_loss_only_circular_risk'],
      },
    },
    'zh',
  );
  assert.equal(disqualified.status, 'disqualified');
  assert.match(disqualified.tooltip, /loss_only/);

  const fallbackProvisional = resolveFairnessDisplay(
    { admitted: true, rel_flops_err: 0.002, cumulative_flops_err: 0.004 },
    'en',
  );
  assert.equal(fallbackProvisional.status, 'provisional');

  assert.deepEqual(extractCi95({ ci_95: { delta_val_bpb: [-0.012, -0.002] } }, 'delta_val_bpb'), { low: -0.012, high: -0.002 });
  assert.deepEqual(extractCi95({ ci_low: 0.001, ci_high: -0.005 }), { low: -0.005, high: 0.001 });
  assert.equal(extractNoiseFloor({ above_noise_floor: true, noise_floor: 0.004 }).above, true);
  assert.equal(extractSeedStd({ seed_std: { val_bpb: 0.0025, mqar_acc: 0.01 } }, 'val_bpb'), 0.0025);
  assert.equal(extractProbeScore({ exact_acc: 0.64 }, 0.5), 0.64);
  assert.equal(resolveEvalMode({ eval_mode: 'oracle' }), 'oracle');
  const mds = extractMds6Scores({
    composite_score: 0.72,
    axes_above_noise_floor: ['recall_needle', 'copy_induction'],
    axis_scores: { recall_needle: 0.85, copy_induction: 0.79 },
  });
  assert.equal(mds?.composite, 0.72);
  assert.equal(mds?.aboveCount, 2);

  // Protocol separated protocol_valid vs vs_anchor, delta_noise_band, and sparse config hydration
  const anchorDisp = resolveFairnessDisplay(
    {
      admitted: true,
      fairness: {
        admitted: true,
        protocol_valid: true,
        vs_anchor: 'anchor',
        is_anchor: true,
        badge: 'ANCHOR',
        disqualification_reasons: [],
      },
    },
    'en',
  );
  assert.equal(anchorDisp.isAnchor, true);
  assert.equal(anchorDisp.vsAnchor, 'anchor');
  assert.equal(anchorDisp.vsAnchorLabel, 'ANCHOR');

  const inferiorDisp = resolveFairnessDisplay(
    {
      admitted: false,
      fairness: {
        admitted: false,
        protocol_valid: true,
        vs_anchor: 'inferior',
        is_anchor: false,
        badge: 'INFERIOR',
        disqualification_reasons: ['statistically_inferior_to_anchor'],
      },
    },
    'zh',
  );
  assert.equal(inferiorDisp.protocolValid, true);
  assert.equal(inferiorDisp.vsAnchor, 'inferior');
  assert.equal(inferiorDisp.vsAnchorLabel, '弱于锚点');

  assert.equal(extractNoiseFloor({ noise_floor: { delta_noise_band: 0.012 } }).deltaBand, 0.012);
  const hydrated = hydrateConfigSummary({ mixer: 'kda' }, { mixer: 'gqa', pe: 'rope', d_model: 32 });
  assert.equal(hydrated.mixer, 'kda');
  assert.equal(hydrated.pe, 'rope');
});

test('tracks bug fixes: isMoeRun precedence, extractCi95 delta isolation, WITHIN_NOISE vs INFERIOR ordering, and MDS-6 axis allowlist', () => {
  const singleExpertAlgo = {
    preset: 'dense_algo',
    cost_basis: 'algorithmic_top_k',
    config_summary: { mixer: 'gqa', ffn: 'swiglu', moe_num_experts: 1 },
  };
  assert.equal(isMoeRun(singleExpertAlgo), false);
  const expertDimAlgo = {
    preset: 'moe_algo',
    cost_basis: 'algorithmic_top_k',
    moe_expert_dim: 64,
    config_summary: { mixer: 'gqa', ffn: 'swiglu' },
  };
  assert.equal(isMoeRun(expertDimAlgo), true);

  // delta_val_bpb must NEVER fall back to absolute ci_low / ci_high or ci_95.val_bpb
  assert.equal(
    extractCi95({ ci_low: 2.24, ci_high: 2.31, ci_95: { val_bpb: [2.24, 2.31] } }, 'delta_val_bpb'),
    null,
  );
  assert.deepEqual(
    extractCi95({ ci_low: 2.24, ci_high: 2.31, delta_ci_95: { ci_low: -0.05, ci_high: 0.02 } }, 'delta_val_bpb'),
    { low: -0.05, high: 0.02 },
  );
  assert.deepEqual(
    extractCi95({ ci_low: 2.24, ci_high: 2.31, paired_bootstrap: { ci_low: -0.04, ci_high: -0.01 } }, 'delta_val_bpb'),
    { low: -0.04, high: -0.01 },
  );
  assert.deepEqual(
    extractCi95({ ci_low: 2.24, ci_high: 2.31 }, 'val_bpb'),
    { low: 2.24, high: 2.31 },
  );

  // WITHIN_NOISE must rank above INFERIOR
  assert.ok(fairnessBadgeRank('ANCHOR') < fairnessBadgeRank('ADMITTED'));
  assert.ok(fairnessBadgeRank('ADMITTED') < fairnessBadgeRank('WITHIN_NOISE'));
  assert.ok(fairnessBadgeRank('WITHIN_NOISE') < fairnessBadgeRank('INFERIOR'));
  assert.ok(fairnessBadgeRank('INFERIOR') < fairnessBadgeRank('DISQUALIFIED'));

  const withinNoise = resolveFairnessDisplay(
    {
      admitted: false,
      fairness: { admitted: false, protocol_valid: true, vs_anchor: 'equivalent', badge: 'WITHIN_NOISE' },
    },
    'en',
  );
  const inferior = resolveFairnessDisplay(
    {
      admitted: false,
      fairness: { admitted: false, protocol_valid: true, vs_anchor: 'inferior', badge: 'INFERIOR' },
    },
    'en',
  );
  const ord = { admitted: 0, provisional: 1, disqualified: 2 };
  assert.ok(ord[withinNoise.status] < ord[inferior.status]);
  assert.equal(inferior.protocolValid, true);

  // MDS-6 axes_above_noise_floor allowlist prevents 1000 / 6 spoofing
  const spoofed = extractMds6Scores({
    composite_score: 0.5,
    axes_above_noise_floor: [
      'recall_needle',
      'recall_needle',
      ...Array.from({ length: 1000 }, (_, i) => `fake_${i}`),
    ],
    axis_scores: { recall_needle: 0.5 },
  });
  assert.equal(spoofed?.aboveCount, 1);
  assert.deepEqual(spoofed?.aboveList, ['recall_needle']);
});

test('anchor identity never overrides a FairnessLedger rejection', () => {
  const anchor = { is_anchor: true, vs_anchor: 'anchor', badge: 'ANCHOR', admitted: true, protocol_valid: true };
  for (const [rowAdmitted, overrides] of [
    [false, {}],
    [true, { admitted: false }],
    [true, { protocol_valid: false }],
    [true, { badge: 'DISQUALIFIED' }],
    [true, { badge: 'CIRCULAR_RISK' }],
  ]) {
    const result = resolveFairnessDisplay({ admitted: rowAdmitted, fairness: { ...anchor, ...overrides } }, 'en');
    assert.equal(result.isAnchor, true);
    assert.equal(result.protocolValid, !overrides.badge && overrides.protocol_valid !== false);
    assert.equal(result.status, 'disqualified');
    assert.equal(result.tone, 'bad');
    assert.equal(result.label, 'Disqualified');
    assert.equal(result.vsAnchorTone, 'bad');
    assert.equal(result.vsAnchorLabel, 'Disqualified');
  }
});

test('single-seed IsoFLOP fallback applies the 1% preflight and 2% cumulative limits independently', () => {
  const row = { admitted: true, rel_flops_err: 0.01, cumulative_flops_err: 0.02 };
  assert.equal(resolveFairnessDisplay(row, 'en').status, 'provisional');
  for (const sign of [-1, 1]) {
    const preflight = resolveFairnessDisplay({ ...row, rel_flops_err: sign * 0.01001 }, 'en');
    assert.equal(preflight.status, 'disqualified');
    assert.deepEqual(preflight.reasons, ['rel_flops_err_exceeded']);
    const cumulative = resolveFairnessDisplay({ ...row, cumulative_flops_err: sign * 0.02001 }, 'en');
    assert.equal(cumulative.status, 'disqualified');
    assert.deepEqual(cumulative.reasons, ['cumulative_flops_err_exceeded']);
  }
});
