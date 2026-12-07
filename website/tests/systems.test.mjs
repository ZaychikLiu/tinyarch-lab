import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { HARDWARE, hardwareProfiles } from '../src/lib/roofline.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const benchmark = JSON.parse(fs.readFileSync(path.join(ROOT, 'src/data/benchmark_data.json'), 'utf8'));

test('Roofline unlocks 16 hardware targets and KV Wall exposes architecture curves', () => {
  const gpus = new Set(benchmark.systems.roofline.map((r) => r.hw_id));
  assert.ok(gpus.size > 0);
  assert.equal(HARDWARE.length, 16);
  const merged = hardwareProfiles(benchmark.systems.hardware ?? []);
  assert.ok(merged.length >= 16);
  if (benchmark.systems.hardware) assert.ok(benchmark.systems.hardware.length >= gpus.size);
  const kvCurves = Object.keys(benchmark.systems.kv_wall.curves);
  assert.ok(kvCurves.length > 0);
  assert.ok(benchmark.systems.kv_wall_7b_h100);
  assert.ok(benchmark.systems.speculative_decoding.length > 0);
});
