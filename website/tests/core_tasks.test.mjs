import assert from 'node:assert/strict';
import test from 'node:test';
import * as coreTasks from '../src/lib/coreTasks.ts';
const {
  CORE_22_CATALOG,
  centerCoreScore,
  isMds6Payload,
  parseCoreEvalPayload,
  parseMds6Payload,
} = coreTasks;

test('CORE_22_CATALOG defines 22 unique tasks across all 4 categories', () => {
  assert.equal(CORE_22_CATALOG.length, 22);
  const ids = new Set(CORE_22_CATALOG.map((t) => t.id));
  assert.equal(ids.size, 22);
  const cats = new Set(CORE_22_CATALOG.map((t) => t.category));
  assert.deepEqual([...cats].sort(), ['commonsense', 'knowledge', 'language', 'symbolic']);
});

test('centerCoreScore normalizes raw accuracy relative to random baseline', () => {
  assert.equal(centerCoreScore(0.5, 0.5), 0);
  assert.equal(centerCoreScore(1.0, 0.25), 1);
  assert.ok(Math.abs(centerCoreScore(0.75, 0.5) - 0.5) < 1e-9);
  assert.throws(() => centerCoreScore(0.5, 1.0));
});

test('parseCoreEvalPayload handles valid and invalid payloads cleanly', () => {
  const parsed = parseCoreEvalPayload({
    preset: 'kda',
    source: 'jsonl',
    tasks: {
      piqa: { raw_acc: 0.7, centered_score: 0.4 },
      gsm8k: { raw_acc: 0.3, centered_score: 0.3 },
    },
  });
  assert.equal(parsed.preset, 'kda');
  assert.equal(parsed.isSyntheticSmoke, false);
  assert.equal(Object.keys(parsed.tasks).length, 2);

  const smokeParsed = parseCoreEvalPayload({
    preset: 'dense_gqa',
    smoke: true,
    tasks: { piqa: { raw_acc: 0.5, centered_score: 0.0, source: 'synthetic_smoke' } },
  });
  assert.equal(smokeParsed.isSyntheticSmoke, true);

  assert.throws(() => parseCoreEvalPayload({ tasks: {} }));
});

test('synthetic smoke generator stays removed from coreTasks exports', () => {
  assert.equal('buildSyntheticSmokeSample' in coreTasks, false);
});

test('isMds6Payload and parseMds6Payload validate tinyarch-lab-diag-v1 diagnostic JSON', () => {
  const payload = {
    schema: 'tinyarch-lab-diag-v1',
    preset: 'kda',
    composite_score: 0.71,
    all_finite: true,
    axes_above_noise_floor: ['recall_needle', 'copy_induction', 'spike_forensics'],
    axes: {
      recall_needle: { score: 0.82, above_noise_floor: true, random_chance_floor: 0.25 },
      state_tracking: { score: 0.55, above_noise_floor: false },
      copy_induction: { score: 0.88, above_noise_floor: true },
      long_context_slope: { score: 0.65 },
      tokenizer_audit_bpb: { score: 0.60 },
      spike_forensics: { score: 0.76, above_noise_floor: true },
    },
  };
  assert.equal(isMds6Payload(payload), true);
  assert.equal(isMds6Payload({ tasks: { piqa: { raw_acc: 0.5, centered_score: 0 } } }), false);
  const report = parseMds6Payload(payload);
  assert.equal(report.preset, 'kda');
  assert.equal(report.compositeScore, 0.71);
  assert.equal(report.axesAboveNoiseFloor.length, 3);
  assert.equal(report.axes.recall_needle.randomChanceFloor, 0.25);
  assert.throws(() => parseMds6Payload({ schema: 'tinyarch-lab-diag-v1', axes: { recall_needle: { score: 0.5 } } }));
});

test('coreTasks guards against Number(null)===0, out-of-range raw_acc, and DoS/spoofing payloads', () => {
  // null metrics must NOT coerce to 0
  assert.throws(() =>
    parseCoreEvalPayload({
      tasks: { piqa: { raw_acc: null } },
    }),
  );
  const cleanCore = parseCoreEvalPayload({
    preset: 'p'.repeat(300),
    core_score: null,
    tasks: {
      piqa: { raw_acc: 0.75, centered_score: null, examples: null },
      winogrande: { raw_acc: 1.5, centered_score: 2.0 }, // out of [0, 1] -> skipped
      boolq: { raw_acc: -0.1, centered_score: -1.0 }, // out of [0, 1] -> skipped
    },
  });
  assert.equal(cleanCore.preset.length, 128);
  assert.equal(Object.keys(cleanCore.tasks).length, 1);
  assert.ok(Math.abs(cleanCore.tasks.piqa.centered_score - 0.5) < 1e-9);
  assert.equal(cleanCore.tasks.piqa.examples, undefined);
  assert.ok(Math.abs(cleanCore.coreIndex - 0.5) < 1e-9);

  // Oversized string > 1 MiB and > 128 object keys rejected
  assert.throws(() => parseCoreEvalPayload({ preset: 'a'.repeat(1_048_600), tasks: { piqa: { raw_acc: 0.5 } } }));
  const tooManyTasks = {};
  for (let i = 0; i < 129; i += 1) tooManyTasks[`k_${i}`] = { raw_acc: 0.5 };
  assert.throws(() => parseCoreEvalPayload({ tasks: tooManyTasks }));
  assert.throws(() => parseMds6Payload({ schema: 'tinyarch-lab-diag-v1', extra: tooManyTasks }));

  // MDS-6 spoofing & raw blob stripping & label truncation
  const mds = parseMds6Payload({
    schema: 'tinyarch-lab-diag-v1-' + 'x'.repeat(200),
    preset: 'm'.repeat(250),
    composite_score: 0.7,
    axes_above_noise_floor: [
      'recall_needle',
      'recall_needle',
      ...Array.from({ length: 1000 }, (_, i) => `spoof_${i}`),
    ],
    unvalidated_blob: { huge: 'secret' },
    axes: {
      recall_needle: { score: 0.8, raw: { bulk: [1, 2, 3] } },
      state_tracking: { score: 0.6 },
      copy_induction: { score: 0.7 },
      long_context_slope: { score: 0.65 },
      tokenizer_audit_bpb: { score: 0.75 },
      spike_forensics: { score: 0.7 },
    },
  });
  assert.equal(mds.schema.length, 128);
  assert.equal(mds.preset.length, 128);
  assert.deepEqual(mds.axesAboveNoiseFloor, ['recall_needle']);
  assert.deepEqual(mds.axes.recall_needle.raw, {});
  assert.equal('unvalidated_blob' in mds.rawPayload, false);
});
