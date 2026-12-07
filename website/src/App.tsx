/// <reference types="vite/client" />
import React, { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import type {
  AblationsPayload,
  ArenaCard,
  ArenaTrajectory,
  CoreResults,
  FixedTppLadderManifest,
  IsoFlopRow,
  LabsTracksPayload,
  Lang,
  PresetRecord,
  ResearchAtlas,
  ScalingSystemsPayload,
  SearchIndex,
  T1BridgeManifest,
  T2WeightsManifest,
  T3ScalingManifest,
  Theme,
  WorkspaceId,
} from './lib/types';
import {
  parseAblationsPayload,
  parseArenaCards,
  parseArenaTrajectories,
  parseCoreResults,
  parseFixedTppLadder,
  parseLabsTracksPayload,
  parseResearchAtlas,
  parseScalingSystemsPayload,
  parseSearchIndex,
  parseT1Bridge,
  parseT2Scaling,
  parseT3Scaling,
} from './lib/schemas';
import { fetchDataJson, prefetchDataJson } from './lib/dataLoader';
import { compareNames, docsUrl, parseHash, routeHash, subscribeHashListeners, updateHashParams } from './lib/routes';
import { WORKSPACE_TABS, familyLabel, getLang, t } from './lib/i18n';
import { MAX_COMPARE, addComparePreset } from './lib/compare';
import { hydrateConfigSummary } from './lib/tracks';
import { TabList } from './components/TabList';
import { BenchmarksWorkspace } from './components/BenchmarksWorkspace';
import { CommandPalette, type PaletteHit } from './components/CommandPalette';
import { CompareTray } from './components/CompareTray';
import { ArchitectureDossier } from './components/ArchitectureDossier';
import { ProtocolModal, DisclosureModal } from './components/Modals';

const AblationsView = lazy(() => import('./components/AblationsView').then((m) => ({ default: m.AblationsView })));
const ScalingSystemsView = lazy(() => import('./components/ScalingSystemsView').then((m) => ({ default: m.ScalingSystemsView })));
const ArchitecturesWorkspace = lazy(() => import('./components/ArchitecturesWorkspace').then((m) => ({ default: m.ArchitecturesWorkspace })));
const CompareModal = lazy(() => import('./components/CompareModal').then((m) => ({ default: m.CompareModal })));

const hasT1Manifest = Object.keys(import.meta.glob('./data/t1_bridge.json')).length > 0;
const REPO_URL = 'https://github.com/ZaychikLiu/tinyarch-lab';

function subscribeHash(cb: () => void) {
  const unsubRoutes = subscribeHashListeners(cb);
  window.addEventListener('hashchange', cb);
  window.addEventListener('popstate', cb);
  return () => {
    unsubRoutes();
    window.removeEventListener('hashchange', cb);
    window.removeEventListener('popstate', cb);
  };
}

function readStorage(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Ignore storage quota or sandbox restrictions
  }
}

export const App: React.FC = () => {
  const hashStr = useSyncExternalStore(
    subscribeHash,
    () => window.location.hash,
    () => '#benchmarks',
  );
  const { workspace, subView, params } = useMemo(() => parseHash(hashStr), [hashStr]);

  const [lang, setLang] = useState<Lang>(() => getLang());
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = readStorage('tinyarch_lab_theme');
    if (saved === 'dark' || saved === 'light') return saved;
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  });

  const [activeFamily, setActiveFamily] = useState<string>(() => params.get('family') ?? 'all');
  const [coreData, setCoreData] = useState<CoreResults | null>(null);
  const [searchIndex, setSearchIndex] = useState<SearchIndex | null>(null);
  const [ablationsData, setAblationsData] = useState<AblationsPayload | null>(null);
  const [labsData, setLabsData] = useState<LabsTracksPayload | null>(null);
  const [scalingData, setScalingData] = useState<ScalingSystemsPayload | null>(null);
  const [atlasData, setAtlasData] = useState<ResearchAtlas | null>(null);
  const [t1Data, setT1Data] = useState<T1BridgeManifest | null>(null);
  const [t2Data, setT2Data] = useState<T2WeightsManifest | null>(null);
  const [t3Data, setT3Data] = useState<T3ScalingManifest | null>(null);
  const [fixedTppData, setFixedTppData] = useState<FixedTppLadderManifest | null>(null);
  const [arenaCards, setArenaCards] = useState<ArenaCard[]>([]);
  const [arenaTrajectories, setArenaTrajectories] = useState<ArenaTrajectory[]>([]);

  const [atlasLoading, setAtlasLoading] = useState(false);
  const [labsLoading, setLabsLoading] = useState(false);
  const [arenaLoading, setArenaLoading] = useState(false);
  const [bootError, setBootError] = useState<string | null>(null);
  const [loadErrors, setLoadErrors] = useState<Record<string, string | null>>({});

  const isMac = useMemo(
    () => typeof navigator !== 'undefined' && /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || ''),
    [],
  );

  const [paletteOpen, setPaletteOpen] = useState(false);
  const [protocolOpen, setProtocolOpen] = useState(false);
  const [dossierPresetName, setDossierPresetName] = useState<string | null>(() => params.get('preset'));
  const [selectedCard, setSelectedCard] = useState<ArenaCard | null>(null);
  const [composerPreset, setComposerPreset] = useState<PresetRecord | null>(null);
  const [pinned, setPinned] = useState<string[]>(() => compareNames(params.get('compare')));
  const [compareOpen, setCompareOpen] = useState(false);
  const lastSyncedCompareRef = useRef<string>(compareNames(params.get('compare')).join(','));
  const inFlightRef = useRef<Set<string>>(new Set());
  const loadedRef = useRef<Set<string>>(new Set());
  const failedRef = useRef<Set<string>>(new Set());

  // Sync theme + language attributes cleanly
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
    writeStorage('tinyarch_lab_theme', theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    document.title =
      lang === 'zh'
        ? 'TinyArch Lab · 298 架构 · 41 优化器 · 45 实验室 · 交互式实验台'
        : 'TinyArch Lab · 298 Architectures, 41 Optimizers, 45 Labs · Workbench';
    writeStorage('tinyarch_lang', lang);
    try {
      const url = new URL(window.location.href);
      if (lang === 'zh') url.searchParams.set('lang', 'zh');
      else url.searchParams.delete('lang');
      const nextUrl = `${url.pathname}${url.search}${url.hash}`;
      const curUrl = `${window.location.pathname}${window.location.search}${window.location.hash}`;
      if (curUrl !== nextUrl) {
        window.history.replaceState(null, '', nextUrl);
      }
    } catch {
      // Ignore history restrictions in sandboxed origins
    }
  }, [lang]);

  // Global search shortcuts: Cmd/Ctrl+K or '/' outside input fields
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isInput = Boolean(
        target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable),
      );
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (!isInput && e.key === '/') {
        e.preventDefault();
        setPaletteOpen(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Boot fetch ONLY lean core_results + search_index
  useEffect(() => {
    let active = true;
    Promise.all([
      fetchDataJson('core_results.json', parseCoreResults),
      fetchDataJson('search_index.json', parseSearchIndex),
    ])
      .then(([core, idx]) => {
        if (!active) return;
        setCoreData(core);
        setSearchIndex(idx);
      })
      .catch((err) => {
        if (!active) return;
        setBootError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      active = false;
    };
  }, []);

  const setErr = useCallback((key: string, err: unknown | null) => {
    const nextMsg = err === null ? null : (err instanceof Error ? err.message : String(err));
    setLoadErrors((prev) => ((prev[key] ?? null) === nextMsg ? prev : { ...prev, [key]: nextMsg }));
  }, []);

  const ensureAblations = useCallback((force = false) => {
    if (!force && (loadedRef.current.has('ablations') || inFlightRef.current.has('ablations') || failedRef.current.has('ablations'))) return;
    failedRef.current.delete('ablations');
    inFlightRef.current.add('ablations');
    setErr('ablations', null);
    fetchDataJson('ablations_data.json', parseAblationsPayload, force ? { force: true } : undefined)
      .then((res) => {
        loadedRef.current.add('ablations');
        setAblationsData(res);
      })
      .catch((err) => {
        failedRef.current.add('ablations');
        setErr('ablations', err);
      })
      .finally(() => {
        inFlightRef.current.delete('ablations');
      });
  }, [setErr]);

  const ensureScaling = useCallback((force = false) => {
    if (!force && (loadedRef.current.has('scaling') || inFlightRef.current.has('scaling') || failedRef.current.has('scaling'))) return;
    failedRef.current.delete('scaling');
    inFlightRef.current.add('scaling');
    setErr('scaling', null);
    fetchDataJson('scaling_systems_data.json', parseScalingSystemsPayload, force ? { force: true } : undefined)
      .then((res) => {
        loadedRef.current.add('scaling');
        setScalingData(res);
      })
      .catch((err) => {
        failedRef.current.add('scaling');
        setErr('scaling', err);
      })
      .finally(() => {
        inFlightRef.current.delete('scaling');
      });
  }, [setErr]);

  const ensureAtlas = useCallback((force = false) => {
    if (!force && (loadedRef.current.has('atlas') || inFlightRef.current.has('atlas') || failedRef.current.has('atlas'))) return;
    failedRef.current.delete('atlas');
    inFlightRef.current.add('atlas');
    setErr('atlas', null);
    setAtlasLoading(true);
    fetchDataJson('research_atlas.json', parseResearchAtlas, force ? { force: true } : undefined)
      .then((res) => {
        loadedRef.current.add('atlas');
        setAtlasData(res);
      })
      .catch((err) => {
        failedRef.current.add('atlas');
        setErr('atlas', err);
      })
      .finally(() => {
        inFlightRef.current.delete('atlas');
        setAtlasLoading(false);
      });
  }, [setErr]);

  const ensureLabs = useCallback((force = false) => {
    if (!force && (loadedRef.current.has('labs') || inFlightRef.current.has('labs') || failedRef.current.has('labs'))) return;
    failedRef.current.delete('labs');
    inFlightRef.current.add('labs');
    setErr('labs', null);
    setLabsLoading(true);
    fetchDataJson('labs_tracks_data.json', parseLabsTracksPayload, force ? { force: true } : undefined)
      .then((res) => {
        loadedRef.current.add('labs');
        setLabsData(res);
      })
      .catch((err) => {
        failedRef.current.add('labs');
        setErr('labs', err);
      })
      .finally(() => {
        inFlightRef.current.delete('labs');
        setLabsLoading(false);
      });
  }, [setErr]);

  const ensureClusterManifests = useCallback((force = false) => {
    if (!force && (loadedRef.current.has('cluster') || inFlightRef.current.has('cluster') || failedRef.current.has('cluster'))) return;
    failedRef.current.delete('cluster');
    inFlightRef.current.add('cluster');
    setErr('cluster', null);
    const opts = force ? { force: true } : undefined;
    Promise.all([
      hasT1Manifest ? fetchDataJson('t1_bridge.json', parseT1Bridge, opts) : null,
      fetchDataJson('t2_50b.json', parseT2Scaling, opts),
      fetchDataJson('t3_scaling.json', parseT3Scaling, opts),
      fetchDataJson('fixed_tpp_ladder.json', parseFixedTppLadder, opts),
    ])
      .then(([t1, t2, t3, ladder]) => {
        loadedRef.current.add('cluster');
        setT1Data(t1);
        setT2Data(t2);
        setT3Data(t3);
        setFixedTppData(ladder);
      })
      .catch((err) => {
        failedRef.current.add('cluster');
        setErr('cluster', err);
      })
      .finally(() => {
        inFlightRef.current.delete('cluster');
      });
  }, [setErr]);

  const ensureArena = useCallback((force = false) => {
    ensureLabs(force);
    if (!force && (loadedRef.current.has('arena') || inFlightRef.current.has('arena') || failedRef.current.has('arena'))) return;
    failedRef.current.delete('arena');
    inFlightRef.current.add('arena');
    setErr('arena', null);
    setArenaLoading(true);
    Promise.all([
      fetchDataJson('arena_cards.json', parseArenaCards, force ? { force: true } : undefined),
      fetchDataJson('arena_trajectories.json', parseArenaTrajectories, force ? { force: true } : undefined).catch(() => [] as ArenaTrajectory[]),
    ])
      .then(([cardsRes, trajRes]) => {
        loadedRef.current.add('arena');
        setArenaCards(cardsRes);
        setArenaTrajectories(trajRes);
      })
      .catch((err) => {
        failedRef.current.add('arena');
        setErr('arena', err);
      })
      .finally(() => {
        inFlightRef.current.delete('arena');
        setArenaLoading(false);
      });
  }, [ensureLabs, setErr]);

  const requestLabs = useCallback(() => ensureLabs(false), [ensureLabs]);
  const requestClusterManifests = useCallback(() => ensureClusterManifests(false), [ensureClusterManifests]);
  const requestAtlas = useCallback(() => ensureAtlas(false), [ensureAtlas]);
  const requestArena = useCallback(() => ensureArena(false), [ensureArena]);

  const needsKernelReport = workspace === 'scaling' && (subView === 'systems' || subView === 'roofline')
    && Boolean(scalingData) && !scalingData?.systems.kernel_capabilities;
  const scalingError = loadErrors.scaling ?? loadErrors.cluster ?? (needsKernelReport ? loadErrors.labs : null);

  // Lazy workspace data loading based on active route
  useEffect(() => {
    if (workspace === 'ablations' && !loadedRef.current.has('ablations') && !loadErrors.ablations) {
      ensureAblations();
    } else if (workspace === 'scaling') {
      if (needsKernelReport) ensureLabs();
      if (!loadedRef.current.has('scaling') && !loadErrors.scaling) {
        ensureScaling();
      }
      if (!loadedRef.current.has('cluster') && !loadErrors.cluster) {
        ensureClusterManifests();
      }
    } else if (workspace === 'architectures') {
      if (!loadedRef.current.has('atlas') && !loadErrors.atlas) ensureAtlas();
      if (subView === 'arena' && !loadedRef.current.has('arena') && !loadErrors.arena) ensureArena();
    }
  }, [workspace, subView, needsKernelReport, ensureLabs, loadErrors.ablations, loadErrors.scaling, loadErrors.cluster, loadErrors.atlas, loadErrors.arena, ensureAblations, ensureScaling, ensureAtlas, ensureArena, ensureClusterManifests]);

  // Load Atlas on demand whenever Dossier or Compare modal opens
  useEffect(() => {
    if ((dossierPresetName || compareOpen) && !loadedRef.current.has('atlas') && !loadErrors.atlas) {
      ensureAtlas();
    }
  }, [dossierPresetName, compareOpen, loadErrors.atlas, ensureAtlas]);

  // Synchronize ?preset=, ?compare=, and ?family= on browser back/forward navigation
  const urlPresetParam = params.get('preset');
  const urlCompareParam = params.get('compare');
  const urlFamilyParam = params.get('family') ?? 'all';
  useEffect(() => {
    setDossierPresetName(urlPresetParam);
  }, [urlPresetParam]);

  useEffect(() => {
    setActiveFamily((prev) => (prev === urlFamilyParam ? prev : urlFamilyParam));
  }, [urlFamilyParam]);

  useEffect(() => {
    const parsedCompare = compareNames(urlCompareParam);
    const joined = parsedCompare.join(',');
    if (joined !== lastSyncedCompareRef.current) {
      lastSyncedCompareRef.current = joined;
      setPinned(parsedCompare);
    }
  }, [urlCompareParam]);

  const runs = useMemo<IsoFlopRow[]>(() => {
    if (!coreData) return [];
    return coreData.isoflop.results.map((r) => ({
      ...r,
      config_summary: hydrateConfigSummary(r.config_summary, coreData.config_defaults),
    }));
  }, [coreData]);

  const baselineRun = useMemo(
    () => runs.find((r) => r.preset === 'dense_gqa'),
    [runs],
  );

  const protocolPreset = params.get('run') ?? dossierPresetName;
  const protocolRun = runs.find((row) => row.preset === protocolPreset) ?? baselineRun;

  const presetMap = useMemo(() => {
    const m = new Map<string, PresetRecord>();
    for (const p of atlasData?.presets ?? []) m.set(p.name, p);
    return m;
  }, [atlasData]);

  const labsList = useMemo(() => {
    const raw = labsData?.conjectures.labs;
    if (!raw) return [];
    return Array.isArray(raw) ? raw : Object.values(raw);
  }, [labsData]);

  useEffect(() => {
    const joined = pinned.join(',');
    lastSyncedCompareRef.current = joined;
    updateHashParams((q) => {
      if (pinned.length) q.set('compare', joined);
      else q.delete('compare');
    });
  }, [pinned]);

  const openDossier = useCallback((name: string) => {
    setDossierPresetName(name);
    updateHashParams((q) => q.set('preset', name), { push: true });
  }, []);

  const handleSelectFamily = useCallback((fam: string) => {
    const next = fam || 'all';
    setActiveFamily(next);
    updateHashParams((q) => {
      if (next !== 'all') q.set('family', next);
      else q.delete('family');
    });
  }, []);

  const navigateWorkspace = useCallback((ws: WorkspaceId, qs?: Record<string, string | undefined>) => {
    const compareVal = pinned.length ? pinned.join(',') : undefined;
    const familyVal = activeFamily !== 'all' ? activeFamily : undefined;
    window.location.hash = routeHash(ws, {
      ...(compareVal ? { compare: compareVal } : {}),
      ...(familyVal ? { family: familyVal } : {}),
      ...(qs ?? {}),
    });
  }, [pinned, activeFamily]);

  const handleSubChange = useCallback((ws: WorkspaceId, nextSub: string) => {
    updateHashParams((q) => {
      q.set('sub', nextSub);
      q.delete('section');
    }, { tab: ws });
  }, []);

  const handleTogglePin = useCallback((name: string) => {
    setPinned((prev) => (prev.includes(name) ? prev.filter((p) => p !== name) : addComparePreset(prev, name)));
  }, []);

  const handlePalettePick = useCallback((hit: PaletteHit) => {
    if (hit.kind === 'preset') {
      openDossier(hit.id);
    } else if (hit.kind === 'suite') {
      navigateWorkspace('ablations', { suite: hit.id });
    } else if (hit.kind === 'lab') {
      navigateWorkspace('ablations', { lab: hit.id, sub: 'labs' });
    } else if (hit.kind === 'optimizer') {
      navigateWorkspace('benchmarks', { sub: 'optimizers' });
    } else if (hit.kind === 'rule') {
      navigateWorkspace('architectures', { sub: 'rules' });
    }
  }, [navigateWorkspace]);

  const meta = coreData?.meta ?? searchIndex?.meta;
  const displayVersion = meta?.version ?? '0.1.0';
  const clusterCellCount =
    (t1Data?.cells.length ?? 0) +
    (t2Data?.cells?.length ?? 0) +
    (t3Data?.cells.length ?? 0) +
    (fixedTppData?.cells.length ?? 0);

  const workspaceOptions = useMemo(
    () =>
      WORKSPACE_TABS.map((wt) => {
        const count =
          wt.id === 'benchmarks'
            ? runs.length || undefined
            : wt.id === 'ablations'
              ? meta?.ablation_suite_count ?? 24
              : wt.id === 'scaling'
                ? clusterCellCount || 130
                : meta?.preset_count ?? 298;
        return {
          id: wt.id,
          label: lang === 'zh' ? wt.zh : wt.en,
          count,
        };
      }),
    [lang, runs.length, meta, clusterCellCount],
  );

  const renderLoadingSkeleton = (label: string) => (
    <div className="skeleton-stack" role="status" aria-label={label}>
      <div className="skeleton-card">
        <div className="skeleton-line title" />
        <div className="skeleton-line sub" />
        <div className="skeleton-line block" />
      </div>
      <div className="skeleton-card">
        <div className="skeleton-line title" />
        <div className="skeleton-line sub" />
      </div>
    </div>
  );

  return (
    <>
      <div id="obs-app-root" className={pinned.length > 0 ? 'obs-shell has-dock' : 'obs-shell'}>
        <a href="#main-workspace" className="skip-link">
          {lang === 'zh' ? '跳到主工作区' : 'Skip to workspace'}
        </a>

        {/* Non-sticky 44px Utility Topbar */}
        <header className="topbar">
          <div className="topbar-inner">
            <button
              type="button"
              className="brand"
              onClick={() => navigateWorkspace('benchmarks')}
            >
              <svg viewBox="0 0 36 36" width={26} height={26} aria-hidden="true" style={{ flexShrink: 0, display: 'block' }}>
                <rect
                  x="1"
                  y="1"
                  width="34"
                  height="34"
                  rx="8"
                  fill="#A83650"
                  stroke="#8C2A40"
                  strokeWidth="1"
                />
                <path
                  d="M18 6v4M18 26v4M6 18h4M26 18h4"
                  stroke="#FAF8F4"
                  strokeOpacity="0.42"
                  strokeWidth="1.35"
                  strokeLinecap="round"
                />
                <text
                  x="18"
                  y="22.4"
                  textAnchor="middle"
                  fontFamily="'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"
                  fontSize="13.5"
                  fontWeight="700"
                  letterSpacing="-0.4"
                  fill="#FAF8F4"
                >
                  TA
                </text>
              </svg>
              <span>TinyArch Lab <span className="brand-title-sub">{t(lang, 'brandSub')}</span></span>
              <span className="brand-version">V{displayVersion}</span>
            </button>

            <div className="topbar-tools">
              <button
                type="button"
                className="search-trigger"
                onClick={() => setPaletteOpen(true)}
                aria-label={t(lang, 'searchShortcutHint')}
              >
                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {lang === 'zh' ? '搜索预设 / 消融 / 实验室' : 'Search presets, suites, labs'}
                </span>
                <span className="kbd-hint">{isMac ? '⌘K' : 'Ctrl K'}</span>
              </button>

              <button type="button" className="util-btn" onClick={() => setProtocolOpen(true)}>
                {t(lang, 'navProtocol')}
              </button>
              <button
                type="button"
                className="util-btn"
                onClick={() => setLang((l) => (l === 'en' ? 'zh' : 'en'))}
              >
                {t(lang, 'langToggle')}
              </button>
              <button
                type="button"
                className="util-btn"
                onClick={() => setTheme((th) => (th === 'light' ? 'dark' : 'light'))}
              >
                {theme === 'light' ? t(lang, 'themeDark') : t(lang, 'themeLight')}
              </button>
              <a className="util-btn" href={docsUrl(lang, '')}>
                {t(lang, 'navDocs')} ↗
              </a>
              <a className="util-btn" href={REPO_URL} target="_blank" rel="noreferrer">
                {t(lang, 'navGitHub')} ↗
              </a>
            </div>
          </div>
        </header>

        {/* Sticky 50px Workspace Navigation */}
        <nav className="nav-sticky" aria-label={lang === 'zh' ? '主工作区导航' : 'Primary Workspace Navigation'}>
          <div
            className="nav-sticky-inner"
            onMouseEnter={() => {
              prefetchDataJson('ablations_data.json');
              prefetchDataJson('scaling_systems_data.json');
            }}
          >
            <div className="nav-tabs">
              <TabList
                ariaLabel={lang === 'zh' ? '主工作区' : 'Workspaces'}
                variant="workspace"
                value={workspace}
                onChange={(ws) => navigateWorkspace(ws)}
                options={workspaceOptions}
              />
            </div>

            {activeFamily !== 'all' && (
              <button
                type="button"
                className="nav-context-pill"
                style={{ flexShrink: 0 }}
                onClick={() => handleSelectFamily('all')}
              >
                <span>{familyLabel(activeFamily, lang)}</span>
                <span>×</span>
              </button>
            )}

            <button
              type="button"
              className="util-btn nav-contribute-btn"
              style={{ marginLeft: 'auto', flexShrink: 0 }}
              onClick={() => navigateWorkspace('architectures', { sub: 'rules' })}
            >
              {t(lang, 'navContribute')}
            </button>
          </div>
        </nav>

        {/* Main Workspace Canvas */}
        <main id="main-workspace" className="wrap">
          {bootError && (
            <div className="scope-banner warn" style={{ marginBottom: 16 }}>
              <strong>{lang === 'zh' ? '启动错误：' : 'Boot Error:'}</strong> {bootError}
            </div>
          )}

          {workspace === 'ablations' && (loadErrors.ablations || loadErrors.labs) && (
            <div className="scope-banner warn" style={{ marginBottom: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
              <span>{lang === 'zh' ? `消融/实验室数据加载失败：${loadErrors.ablations ?? loadErrors.labs}` : `Failed to load ablations/labs data: ${loadErrors.ablations ?? loadErrors.labs}`}</span>
              <button type="button" className="btn btn-sm" onClick={() => { if (loadErrors.ablations) ensureAblations(true); if (loadErrors.labs) ensureLabs(true); }}>{lang === 'zh' ? '重试' : 'Retry'}</button>
            </div>
          )}
          {workspace === 'scaling' && scalingError && (
            <div className="scope-banner warn" style={{ marginBottom: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
              <span>{lang === 'zh' ? `扩展与系统数据加载失败：${scalingError}` : `Failed to load scaling/cluster data: ${scalingError}`}</span>
              <button type="button" className="btn btn-sm" onClick={() => { if (loadErrors.scaling) ensureScaling(true); if (loadErrors.cluster) ensureClusterManifests(true); if (needsKernelReport && loadErrors.labs) ensureLabs(true); }}>{lang === 'zh' ? '重试' : 'Retry'}</button>
            </div>
          )}
          {workspace === 'architectures' && (loadErrors.atlas || loadErrors.arena || loadErrors.labs) && (
            <div className="scope-banner warn" style={{ marginBottom: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
              <span>{lang === 'zh' ? `架构图谱/竞技场加载失败：${loadErrors.atlas ?? loadErrors.arena ?? loadErrors.labs}` : `Failed to load atlas/arena data: ${loadErrors.atlas ?? loadErrors.arena ?? loadErrors.labs}`}</span>
              <button type="button" className="btn btn-sm" onClick={() => { if (loadErrors.atlas) ensureAtlas(true); if (loadErrors.arena || loadErrors.labs) ensureArena(true); }}>{lang === 'zh' ? '重试' : 'Retry'}</button>
            </div>
          )}

          {!coreData && !bootError && renderLoadingSkeleton(lang === 'zh' ? '正在加载交互式实验台核心实测数据...' : 'Loading Workbench core metrics...')}

          {coreData && workspace === 'benchmarks' && (
            <BenchmarksWorkspace
              runs={runs}
              baseline={baselineRun}
              presets={presetMap}
              optimizers={coreData.optimizers.results}
              parity={coreData.parity.results}
              precision={coreData.parity.precision}
              activeFamily={activeFamily}
              initialSubView={subView}
              initialRunId={params.get('run')}
              initialTrack={params.get('track')}
              initialMetric={params.get('metric')}
              pinned={pinned}
              lang={lang}
              theme={theme}
              onPinPreset={handleTogglePin}
              onOpenDossier={openDossier}
              onSelectFamily={handleSelectFamily}
              onResetFamily={() => handleSelectFamily('all')}
              onSubChange={(next) => handleSubChange('benchmarks', next)}
            />
          )}

          {workspace === 'ablations' && (
            <Suspense fallback={renderLoadingSkeleton(lang === 'zh' ? '加载消融工作区...' : 'Loading Ablations...')}>
              {ablationsData ? (
                <AblationsView
                  suitesInput={ablationsData.ablations.suites}
                  labs={labsList}
                  verticalTracks={labsData?.vertical_tracks}
                  labsLoading={labsLoading}
                  initialSub={subView}
                  initialSuiteId={params.get('suite')}
                  initialLabId={params.get('lab')}
                  lang={lang}
                  theme={theme}
                  onRequestLabs={requestLabs}
                  onSubChange={(next) => handleSubChange('ablations', next)}
                />
              ) : !loadErrors.ablations ? (
                renderLoadingSkeleton(lang === 'zh' ? '正在按需获取 24 套消融矩阵...' : 'Fetching 24 controlled ablation suites...')
              ) : null}
            </Suspense>
          )}

          {workspace === 'scaling' && (
            <Suspense fallback={renderLoadingSkeleton(lang === 'zh' ? '加载缩放与系统边界...' : 'Loading Scaling & Systems...')}>
              {scalingData ? (
                <ScalingSystemsView
                  scaling={scalingData.scaling.results}
                  scalingScope={scalingData.scaling.scope}
                  mup={scalingData.mup}
                  systems={scalingData.systems}
                  t1={t1Data}
                  t2={t2Data}
                  t3={t3Data}
                  universalRef={scalingData.universal_scaling_reference}
                  fixedTpp={fixedTppData}
                  kernelCapabilities={scalingData.systems.kernel_capabilities ?? labsData?.vertical_tracks.kernel_capabilities ?? atlasData?.kernel_capabilities}
                  initialHardwareId={params.get('hw')}
                  initialSubTab={subView}
                  lang={lang}
                  onRequestClusterManifests={requestClusterManifests}
                  onSubChange={(next) => handleSubChange('scaling', next)}
                />
              ) : !loadErrors.scaling ? (
                renderLoadingSkeleton(lang === 'zh' ? '正在获取扩展律与 Roofline 数据...' : 'Fetching scaling laws and systems rooflines...')
              ) : null}
            </Suspense>
          )}

          {workspace === 'architectures' && (
            <Suspense fallback={renderLoadingSkeleton(lang === 'zh' ? '加载架构图谱...' : 'Loading Architectures...')}>
              <ArchitecturesWorkspace
                presets={atlasData?.presets ?? []}
                pluginsInput={atlasData?.plugins ?? []}
                engineeringRules={atlasData?.engineering_rules ?? []}
                designTimeline={atlasData?.design_timeline ?? []}
                runs={runs}
                arenaCards={arenaCards}
                arenaTrajectories={arenaTrajectories}
                verticalTracks={labsData?.vertical_tracks}
                atlasLoading={atlasLoading}
                arenaLoading={arenaLoading}
                activeFamily={activeFamily}
                pinned={pinned}
                composerPreset={composerPreset}
                initialSubView={subView}
                initialSection={params.get('section')}
                lang={lang}
                theme={theme}
                onPinPreset={handleTogglePin}
                onOpenDossier={openDossier}
                onSelectComposerPreset={(preset) => setComposerPreset(preset)}
                onSelectArenaCard={(card) => setSelectedCard(card)}
                onResetFamily={() => handleSelectFamily('all')}
                onRequestAtlas={requestAtlas}
                onRequestArena={requestArena}
                onSubChange={(next) => handleSubChange('architectures', next)}
              />
            </Suspense>
          )}

          <footer style={{ marginTop: 40, paddingTop: 16, borderTop: '1px solid var(--line)', display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10, fontSize: 12.5, color: 'var(--muted)' }}>
            <span>{t(lang, 'footerLeft')}</span>
            <span className="mono">{t(lang, 'footerRight')} {coreData?.schema ?? 'tinyarch-lab-core-results-v2'}</span>
          </footer>
        </main>

        <CompareTray
          pinned={pinned}
          runs={runs}
          lang={lang}
          onAddAnchor={() => setPinned((p) => addComparePreset(p, 'dense_gqa'))}
          onRemove={(name) => setPinned((p) => p.filter((x) => x !== name))}
          onClear={() => setPinned([])}
          onOpen={() => setCompareOpen(true)}
        />
      </div>

      {/* Overlays mounted cleanly outside inert #obs-app-root */}
      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        index={searchIndex}
        lang={lang}
        onPick={handlePalettePick}
      />

      <ArchitectureDossier
        open={Boolean(dossierPresetName)}
        loading={atlasLoading}
        presetName={dossierPresetName}
        preset={dossierPresetName ? presetMap.get(dossierPresetName) ?? null : null}
        run={dossierPresetName ? runs.find((r) => r.preset === dossierPresetName) ?? null : null}
        anchorRun={baselineRun ?? null}
        anchorPreset={presetMap.get('dense_gqa') ?? null}
        initialTab={params.get('dtab')}
        pinned={dossierPresetName ? pinned.includes(dossierPresetName) : false}
        canCompare={dossierPresetName ? (pinned.includes(dossierPresetName) || pinned.length < MAX_COMPARE) : true}
        lang={lang}
        onClose={() => {
          setDossierPresetName(null);
          updateHashParams((q) => {
            q.delete('preset');
            q.delete('dtab');
          });
        }}
        onCompare={handleTogglePin}
        onOpenComposer={(p) => {
          setComposerPreset(p);
          setDossierPresetName(null);
          navigateWorkspace('architectures', { sub: 'composer' });
        }}
      />

      <ProtocolModal
        open={protocolOpen}
        fingerprint={protocolRun?.protocol_fingerprint}
        preset={protocolRun?.preset}
        scope={
          coreData?.isoflop.scope ??
          (lang === 'zh'
            ? '等算力 T0-v2 参考协议（±1% 预检，±2% 累计 FLOPs 约束）。'
            : 'Compute-matched T0-v2 reference protocol (±1% preflight, ±2% cumulative FLOPs).')
        }
        lang={lang}
        onClose={() => setProtocolOpen(false)}
      />

      <DisclosureModal
        card={selectedCard}
        lang={lang}
        onClose={() => setSelectedCard(null)}
        onOpenDrawer={openDossier}
      />

      {compareOpen && (
        <Suspense fallback={null}>
          <CompareModal
            open={compareOpen}
            names={pinned}
            presets={presetMap}
            runs={runs}
            lang={lang}
            theme={theme}
            onClose={() => setCompareOpen(false)}
            onRemove={(name) => setPinned((p) => p.filter((x) => x !== name))}
          />
        </Suspense>
      )}
    </>
  );
};

export default App;
