const rawCache = new Map<string, Promise<unknown>>();
const parsedCache = new Map<string, Promise<unknown>>();

function resolveDataUrl(filename: string): string {
  const meta = import.meta as unknown as { env?: { BASE_URL?: string } };
  const base = meta?.env?.BASE_URL ? meta.env.BASE_URL : './';
  const normalizedBase = base.endsWith('/') ? base : `${base}/`;
  return `${normalizedBase}data/${filename}`;
}

function fetchRawJson(filename: string, force = false): Promise<unknown> {
  if (force) {
    rawCache.delete(filename);
  }
  if (!rawCache.has(filename)) {
    const req = fetch(resolveDataUrl(filename), { cache: force ? 'no-store' : 'default' })
      .then((res) => {
        if (!res.ok) {
          throw new Error(`Failed to fetch ${filename} (HTTP ${res.status})`);
        }
        return res.json();
      })
      .catch((err) => {
        if (rawCache.get(filename) === req) {
          rawCache.delete(filename);
        }
        throw err;
      });
    rawCache.set(filename, req);
  }
  return rawCache.get(filename)!;
}

export function fetchDataJson<T>(
  filename: string,
  parse: (raw: unknown) => T,
  options?: { force?: boolean },
): Promise<T> {
  const force = Boolean(options?.force);
  if (force) {
    rawCache.delete(filename);
    parsedCache.delete(filename);
  }
  if (!parsedCache.has(filename)) {
    const rawPromise = fetchRawJson(filename, force);
    const req = rawPromise
      .then((raw) => parse(raw))
      .catch((err) => {
        if (rawCache.get(filename) === rawPromise) rawCache.delete(filename);
        if (parsedCache.get(filename) === req) parsedCache.delete(filename);
        throw err;
      });
    parsedCache.set(filename, req);
  }
  return parsedCache.get(filename) as Promise<T>;
}

export function prefetchDataJson(filename: string): void {
  void fetchRawJson(filename).catch(() => null);
}

export function clearDataCache(): void {
  rawCache.clear();
  parsedCache.clear();
}
