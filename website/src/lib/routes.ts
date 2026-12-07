import type { Lang, TabId, WorkspaceId } from './types';

const WORKSPACES = new Set<string>(['benchmarks', 'ablations', 'scaling', 'architectures']);
const REPO_ROOT = 'https://zaychikliu.github.io/tinyarch-lab';
const SAFE_PRESET_TOKEN_RE = /^[A-Za-z0-9_.-]{1,80}$/;
const hashListeners = new Set<() => void>();

export function subscribeHashListeners(listener: () => void): () => void {
  hashListeners.add(listener);
  return () => {
    hashListeners.delete(listener);
  };
}

export function notifyHashListeners(): void {
  if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
    const evt =
      typeof HashChangeEvent !== 'undefined'
        ? new HashChangeEvent('hashchange')
        : typeof Event !== 'undefined'
          ? new Event('hashchange')
          : ({ type: 'hashchange' } as Event);
    window.dispatchEvent(evt);
  }
  for (const listener of hashListeners) {
    listener();
  }
}

export function resolveWorkspace(tab: TabId): { workspace: WorkspaceId; defaultSub?: string } {
  switch (tab) {
    case 'benchmarks':
    case 'results':
      return { workspace: 'benchmarks', defaultSub: 'results' };
    case 'leaderboard':
      return { workspace: 'benchmarks', defaultSub: 'leaderboard' };
    case 'ablations':
      return { workspace: 'ablations' };
    case 'scaling':
      return { workspace: 'scaling' };
    case 'architectures':
    case 'atlas':
      return { workspace: 'architectures', defaultSub: 'atlas' };
    case 'arena':
      return { workspace: 'architectures', defaultSub: 'arena' };
    default:
      return { workspace: 'benchmarks', defaultSub: 'results' };
  }
}

export function parseHash(hash: string): {
  tab: TabId;
  workspace: WorkspaceId;
  subView?: string;
  params: URLSearchParams;
} {
  const clean = hash.replace(/^#/, '');
  const [rawTab, rawQuery = ''] = clean.split('?');
  const params = new URLSearchParams(rawQuery);
  const lower = (rawTab || '').toLowerCase();

  if (lower === 'composer') {
    if (!params.get('sub')) params.set('sub', 'composer');
    return { tab: 'architectures', workspace: 'architectures', subView: 'composer', params };
  }
  if (lower === 'contribute' || lower === 'rules') {
    if (!params.get('section')) params.set('section', lower);
    if (!params.get('sub')) params.set('sub', lower);
    return { tab: 'architectures', workspace: 'architectures', subView: lower, params };
  }

  if (lower === 'results' || lower === 'leaderboard' || lower === 'arena' || lower === 'atlas') {
    const resolved = resolveWorkspace(lower as TabId);
    if (!params.get('sub') && resolved.defaultSub) {
      params.set('sub', resolved.defaultSub);
    }
    return { tab: lower as TabId, workspace: resolved.workspace, subView: params.get('sub') ?? resolved.defaultSub, params };
  }

  if (WORKSPACES.has(lower)) {
    const ws = lower as WorkspaceId;
    if (ws === 'scaling' && (params.get('sub') || '').toLowerCase() === 'composer') {
      return { tab: 'architectures', workspace: 'architectures', subView: 'composer', params };
    }
    return {
      tab: ws,
      workspace: ws,
      subView: params.get('sub') ?? (ws === 'benchmarks' ? 'leaderboard' : undefined),
      params,
    };
  }

  if (params.get('sub') === 'leaderboard') {
    return { tab: 'leaderboard', workspace: 'benchmarks', subView: 'leaderboard', params };
  }
  return { tab: 'benchmarks', workspace: 'benchmarks', subView: params.get('sub') ?? 'leaderboard', params };
}

export function routeHash(tab: TabId, params?: Record<string, string | undefined>): string {
  const query = new URLSearchParams();
  for (const [k, v] of Object.entries(params ?? {})) {
    if (v) query.set(k, v);
  }
  const qs = query.toString();
  return `#${tab}${qs ? `?${qs}` : ''}`;
}

export function updateHashParams(
  mutate: (params: URLSearchParams) => void,
  options?: { push?: boolean; tab?: TabId },
): string {
  const currentHash = typeof window !== 'undefined' ? window.location.hash : '';
  const parsed = parseHash(currentHash);
  const nextParams = new URLSearchParams(parsed.params);
  mutate(nextParams);
  const merged: Record<string, string | undefined> = {};
  nextParams.forEach((value, key) => {
    if (value) merged[key] = value;
  });
  const nextHash = routeHash(options?.tab ?? parsed.tab, merged);
  if (typeof window !== 'undefined' && window.location.hash !== nextHash) {
    if (options?.push) {
      if (typeof window.history?.pushState === 'function') {
        window.history.pushState(null, '', nextHash);
      } else {
        window.location.hash = nextHash;
      }
    } else if (typeof window.history?.replaceState === 'function') {
      window.history.replaceState(null, '', nextHash);
    } else {
      window.location.hash = nextHash;
    }
    notifyHashListeners();
  }
  return nextHash;
}

export function compareNames(param: string | null): string[] {
  if (!param) return [];
  const bounded = param.slice(0, 2048);
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of bounded.split(',')) {
    const token = raw.trim();
    if (!SAFE_PRESET_TOKEN_RE.test(token) || seen.has(token)) continue;
    seen.add(token);
    out.push(token);
    if (out.length >= 3) break;
  }
  return out;
}

function sanitizeDocsSlug(slug: string): string {
  const trimmed = slug.trim();
  if (!trimmed) return '';
  if (
    /[\x00-\x1f\x7f]/.test(trimmed) ||
    trimmed.includes('..') ||
    trimmed.includes('//') ||
    trimmed.includes('?') ||
    trimmed.includes('#') ||
    trimmed.includes('\\') ||
    /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed)
  ) {
    return '';
  }
  const stripped = trimmed
    .replace(/^\.\/docs\/(?:zh-cn\/)?/, '')
    .replace(/^docs\/(?:zh-cn\/)?/, '')
    .replace(/^\/+/, '');
  if (
    !stripped ||
    /[\x00-\x1f\x7f]/.test(stripped) ||
    stripped.includes('..') ||
    stripped.includes('//') ||
    stripped.includes('?') ||
    stripped.includes('#')
  ) {
    return '';
  }
  return stripped;
}

export function docsUrl(lang: Lang, slug = ''): string {
  const normalized = sanitizeDocsSlug(slug);
  const prefix = lang === 'zh' ? './docs/zh-cn/' : './docs/';
  if (typeof window !== 'undefined' && window.location.protocol === 'file:') {
    return `${REPO_ROOT}/docs/${lang === 'zh' ? 'zh-cn/' : ''}${normalized}`;
  }
  return `${prefix}${normalized}`;
}

export function fuzzyMatch(query: string, candidate: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  const target = candidate.toLowerCase();
  if (target.includes(q)) return true;
  let qi = 0;
  for (let i = 0; i < target.length && qi < q.length; i += 1) {
    if (target[i] === q[qi]) qi += 1;
  }
  return qi === q.length;
}
