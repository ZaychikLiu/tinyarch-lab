import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { deltaVsBaselineAtStep, metricValueAtStep, rankWithTies } from '../src/lib/math.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const benchmark = JSON.parse(fs.readFileSync(path.join(ROOT, 'src/data/benchmark_data.json'), 'utf8'));

test('rankWithTies assigns competition ranks (1, 1, 3) on equal scores', () => {
  const synth = [
    { preset: 'a', val_bpb: 2.0, mqar_acc: 0.5, induction_acc: 0.5, learning_curve: [] },
    { preset: 'b', val_bpb: 2.0, mqar_acc: 0.5, induction_acc: 0.5, learning_curve: [] },
    { preset: 'c', val_bpb: 2.2, mqar_acc: 0.25, induction_acc: 0.25, learning_curve: [] },
  ];
  const byBpb = rankWithTies(synth, 'val_bpb');
  assert.deepEqual(byBpb.map((r) => [r.run.preset, r.rank]), [['a', 1], ['b', 1], ['c', 3]]);

  const byMqar = rankWithTies(synth, 'mqar_acc');
  assert.deepEqual(byMqar.map((r) => [r.run.preset, r.rank]), [['a', 1], ['b', 1], ['c', 3]]);
});

test('step-level metric & deltaVsBaselineAtStep remain finite across all checkpoint steps', () => {
  const runs = benchmark.isoflop.results;
  const base = runs.find((r) => r.preset === 'dense_gqa');
  assert.ok(base);
  for (const pt of base.learning_curve) {
    for (const run of runs) {
      const val = metricValueAtStep(run, 'val_bpb', pt.step);
      const delta = deltaVsBaselineAtStep(run, base, 'val_bpb', pt.step);
      assert.ok(Number.isFinite(val));
      assert.ok(Number.isFinite(delta));
    }
  }
});
