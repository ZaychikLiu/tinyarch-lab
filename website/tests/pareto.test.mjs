import test from 'node:test';
import assert from 'node:assert/strict';
import { paretoFrontier } from '../src/lib/pareto.ts';
test('frontier minimizes x and maximizes y with strict dominance', () => {
  const rows = [[1,1], [2,2], [3,1], [2,2], [NaN,9], [1,0]];
  assert.deepEqual(paretoFrontier(rows,r=>r[0],r=>r[1]), [[1,1],[2,2],[2,2]]);
});
test('empty frontier is valid', () => assert.deepEqual(paretoFrontier([],r=>r.x,r=>r.y), []));
