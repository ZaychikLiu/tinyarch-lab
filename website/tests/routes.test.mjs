import test from 'node:test';
import assert from 'node:assert/strict';
import {
  parseHash,
  routeHash,
  compareNames,
  docsUrl,
  fuzzyMatch,
  notifyHashListeners,
  subscribeHashListeners,
  updateHashParams,
} from '../src/lib/routes.ts';

test('canonical workspaces and legacy 6 hashes preserve deep links cleanly', () => {
  for (const [tab, key, value] of [
    ['atlas', 'preset', 'a b'],
    ['ablations', 'lab', 'lab_1'],
    ['ablations', 'suite', 's1'],
    ['results', 'compare', 'a,b'],
    ['benchmarks', 'sub', 'leaderboard'],
    ['architectures', 'sub', 'composer'],
  ]) {
    const parsed = parseHash(routeHash(tab, { [key]: value }));
    assert.equal(parsed.tab, tab);
    assert.equal(parsed.params.get(key), value);
  }

  assert.equal(parseHash('#results').workspace, 'benchmarks');
  assert.equal(parseHash('#results').subView, 'results');
  assert.equal(parseHash('#leaderboard').workspace, 'benchmarks');
  assert.equal(parseHash('#leaderboard').subView, 'leaderboard');
  assert.equal(parseHash('#ablations').workspace, 'ablations');
  assert.equal(parseHash('#scaling').workspace, 'scaling');
  assert.equal(parseHash('#arena').workspace, 'architectures');
  assert.equal(parseHash('#arena').subView, 'arena');
  assert.equal(parseHash('#atlas').workspace, 'architectures');
  assert.equal(parseHash('#atlas').subView, 'atlas');
  assert.equal(parseHash('#contribute').params.get('section'), 'contribute');

  assert.equal(parseHash('#missing').workspace, 'benchmarks');
  assert.equal(parseHash('').workspace, 'benchmarks');
  assert.equal(parseHash('').subView, 'leaderboard');
  assert.equal(parseHash('#benchmarks').subView, 'leaderboard');
});

test('comparison links filter unsafe tokens, deduplicate, and cap at 3', () => {
  assert.deepEqual(compareNames('a,b,a,c,d'), ['a', 'b', 'c']);
  assert.deepEqual(compareNames('dense_gqa,<script>,../etc,kda.v2,mha-1'), ['dense_gqa', 'kda.v2', 'mha-1']);
  assert.deepEqual(compareNames(`${'x'.repeat(81)},ok_preset`), ['ok_preset']);
  assert.deepEqual(compareNames(null), []);
});

test('locale documentation routes sanitize unsafe slugs and fuzzy search works', () => {
  assert.equal(docsUrl('zh', 'protocol/'), './docs/zh-cn/protocol/');
  assert.equal(docsUrl('en', 'protocol/'), './docs/protocol/');
  assert.equal(docsUrl('en', '/protocol/overview'), './docs/protocol/overview');
  assert.equal(docsUrl('zh', './docs/zh-cn/guide/'), './docs/zh-cn/guide/');
  for (const unsafe of ['../secret', 'a/../b', '//evil.com', '///evil.com', 'a//b', 'a?x=1', 'a#frag', 'a\x00b', 'javascript:alert(1)']) {
    assert.equal(docsUrl('en', unsafe), './docs/');
    assert.equal(docsUrl('zh', unsafe), './docs/zh-cn/');
  }
  assert.ok(fuzzyMatch('dga', 'dense_gqa'));
  assert.ok(!fuzzyMatch('xyz', 'dense_gqa'));
});

test('updateHashParams mutates params via replaceState/pushState and notifies listeners', () => {
  const prevWindow = globalThis.window;
  const dispatched = [];
  const historyCalls = [];
  let subscribedCalls = 0;
  const unsub = subscribeHashListeners(() => {
    subscribedCalls += 1;
  });
  try {
    globalThis.window = {
      location: { hash: '#benchmarks?compare=dense_gqa', protocol: 'https:' },
      history: {
        replaceState(_s, _t, next) {
          historyCalls.push({ kind: 'replace', next });
          globalThis.window.location.hash = next;
        },
        pushState(_s, _t, next) {
          historyCalls.push({ kind: 'push', next });
          globalThis.window.location.hash = next;
        },
      },
      dispatchEvent(evt) {
        dispatched.push(evt.type);
        return true;
      },
    };
    const next1 = updateHashParams((p) => p.set('sub', 'pareto'));
    assert.equal(next1, '#benchmarks?compare=dense_gqa&sub=pareto');
    assert.equal(historyCalls[0].kind, 'replace');
    assert.deepEqual(dispatched, ['hashchange']);
    assert.equal(subscribedCalls, 1);

    const next2 = updateHashParams((p) => p.delete('compare'), { push: true });
    assert.equal(next2, '#benchmarks?sub=pareto');
    assert.equal(historyCalls[1].kind, 'push');
    assert.deepEqual(dispatched, ['hashchange', 'hashchange']);
    assert.equal(subscribedCalls, 2);

    notifyHashListeners();
    assert.deepEqual(dispatched, ['hashchange', 'hashchange', 'hashchange']);
    assert.equal(subscribedCalls, 3);
  } finally {
    unsub();
    globalThis.window = prevWindow;
  }
});
