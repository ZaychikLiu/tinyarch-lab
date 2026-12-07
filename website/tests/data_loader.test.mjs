import assert from 'node:assert/strict';
import test from 'node:test';
import { clearDataCache, fetchDataJson } from '../src/lib/dataLoader.ts';

test('fetchDataJson evicts rawCache on parse error and supports { force: true } re-fetch', async () => {
  const prevFetch = globalThis.fetch;
  let calls = 0;
  let returnValid = false;
  clearDataCache();
  try {
    globalThis.fetch = async () => {
      calls += 1;
      const payload = returnValid ? { ok: true, count: calls } : { ok: false };
      return {
        ok: true,
        status: 200,
        async json() {
          return payload;
        },
      };
    };

    // 1. Parse failure must delete BOTH parsedCache and rawCache so retry re-fetches over HTTP
    await assert.rejects(
      fetchDataJson('test_retry.json', (raw) => {
        if (!raw || typeof raw !== 'object' || !raw.ok) throw new Error('Schema error');
        return raw;
      }),
      /Schema error/,
    );
    assert.equal(calls, 1);

    // 2. Subsequent retry genuinely re-fetches over HTTP even without force: true
    returnValid = true;
    const second = await fetchDataJson('test_retry.json', (raw) => raw);
    assert.equal(calls, 2);
    assert.equal(second.count, 2);

    // 3. Cached hit without force
    const cached = await fetchDataJson('test_retry.json', (raw) => raw);
    assert.equal(calls, 2);
    assert.equal(cached.count, 2);

    // 4. { force: true } bypasses cache and re-fetches over HTTP
    const forced = await fetchDataJson('test_retry.json', (raw) => raw, { force: true });
    assert.equal(calls, 3);
    assert.equal(forced.count, 3);
  } finally {
    clearDataCache();
    globalThis.fetch = prevFetch;
  }
});
