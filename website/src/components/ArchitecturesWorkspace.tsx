import React, { useEffect, useMemo, useState } from 'react';
import type {
  ArenaCard,
  ArenaTrajectory,
  ConfigSummary,
  DesignMilestone,
  EngineeringRule,
  IsoFlopRow,
  Lang,
  PluginRecord,
  PresetRecord,
  Theme,
  VerticalTracks,
} from '../lib/types';
import { configLabel, familyLabel, t } from '../lib/i18n';
import { FAMILY_ORDER, toneForFamily } from '../lib/palette';
import { fmtBytes, fmtCount, fmtFlops } from '../lib/math';
import { fuzzyMatch, docsUrl } from '../lib/routes';
import { MAX_COMPARE } from '../lib/compare';
import { TabList } from './TabList';
import { EpistemicBadge } from './EpistemicBadge';
import { FiveAxisComposer } from './FiveAxisComposer';
import { MechanismStudio } from './MechanismStudio';
import { ArenaGymView } from './ArenaGymView';

export type ArchitecturesSubView = 'atlas' | 'composer' | 'arena' | 'rules';
type PresetLens = 'all' | 'flagship' | 'reference' | 'study' | 'archive';

interface ArchitecturesWorkspaceProps {
  presets: PresetRecord[];
  pluginsInput: Record<string, PluginRecord> | PluginRecord[];
  engineeringRules?: EngineeringRule[];
  designTimeline?: DesignMilestone[];
  runs: IsoFlopRow[];
  arenaCards: ArenaCard[];
  arenaTrajectories?: ArenaTrajectory[];
  verticalTracks?: VerticalTracks | null;
  atlasLoading?: boolean;
  arenaLoading?: boolean;
  activeFamily: string;
  pinned: string[];
  composerPreset: PresetRecord | null;
  initialSubView?: string;
  initialSection?: string | null;
  lang: Lang;
  theme: Theme;
  onPinPreset: (name: string) => void;
  onOpenDossier: (presetName: string) => void;
  onSelectComposerPreset: (preset: PresetRecord) => void;
  onSelectArenaCard: (card: ArenaCard) => void;
  onResetFamily: () => void;
  onRequestAtlas: () => void;
  onRequestArena: () => void;
  onSubChange?: (sub: string) => void;
}

const ATLAS_PAGE_SIZE = 12;

export const ArchitecturesWorkspace: React.FC<ArchitecturesWorkspaceProps> = ({
  presets,
  pluginsInput,
  engineeringRules = [],
  designTimeline = [],
  runs,
  arenaCards,
  arenaTrajectories = [],
  verticalTracks,
  atlasLoading = false,
  arenaLoading = false,
  activeFamily,
  pinned,
  composerPreset,
  initialSubView,
  initialSection,
  lang,
  theme,
  onPinPreset,
  onOpenDossier,
  onSelectComposerPreset,
  onSelectArenaCard,
  onResetFamily,
  onRequestAtlas,
  onRequestArena,
  onSubChange,
}) => {
  const resolveSub = (raw?: string, sec?: string | null): ArchitecturesSubView => {
    const val = (raw || sec || '').toLowerCase();
    if (val === 'composer') return 'composer';
    if (val === 'arena') return 'arena';
    if (val === 'rules' || val === 'contribute') return 'rules';
    return 'atlas';
  };

  const [sub, setSub] = useState<ArchitecturesSubView>(() => resolveSub(initialSubView, initialSection));
  const [query, setQuery] = useState('');
  const [lens, setLens] = useState<PresetLens>('all');
  const [localFamily, setLocalFamily] = useState<string>('all');
  const [page, setPage] = useState(0);
  const [focusAxis, setFocusAxis] = useState<string>('mixer');
  const [liveComposerCfg, setLiveComposerCfg] = useState<Partial<ConfigSummary> | null>(null);
  const [ruleQuery, setRuleQuery] = useState('');
  const [copiedCli, setCopiedCli] = useState<'idle' | 'copied' | 'failed'>('idle');

  const contributeCmd =
    `python3 -m tinyarch_lab new-method my_mixer_v1 --family linear --hook mixer --with-test\n` +
    `python3 -m tinyarch_lab audit --preset my_mixer_v1\n` +
    `python3 -m tinyarch_lab plugins --audit --check-unknown-ops\n` +
    `python3 -m tinyarch_lab doctor --all\n` +
    `python3 -m tinyarch_lab export-site --workers 4`;

  useEffect(() => {
    setLiveComposerCfg(null);
  }, [composerPreset?.name]);

  const filteredRules = useMemo(() => {
    const q = ruleQuery.trim();
    if (!q) return engineeringRules;
    return engineeringRules.filter((r) =>
      fuzzyMatch(q, `${r.rank} ${r.domain} ${r.zh_domain ?? ''} ${r.pitfall} ${r.zh_pitfall ?? ''} ${r.rule} ${r.zh_rule ?? ''}`),
    );
  }, [engineeringRules, ruleQuery]);

  useEffect(() => {
    if (initialSubView || initialSection) {
      setSub(resolveSub(initialSubView, initialSection));
    }
  }, [initialSubView, initialSection]);

  useEffect(() => {
    if (sub === 'arena') onRequestArena();
    else onRequestAtlas();
  }, [sub, onRequestAtlas, onRequestArena]);

  const plugins = useMemo(
    () => (Array.isArray(pluginsInput) ? pluginsInput : Object.values(pluginsInput ?? {})),
    [pluginsInput],
  );
  const measuredMap = useMemo(() => new Map(runs.map((r) => [r.preset, r])), [runs]);
  const effectiveFamily = activeFamily !== 'all' ? activeFamily : localFamily;

  const filteredPresets = useMemo(() => {
    const q = query.trim();
    return presets.filter((p) => {
      if (effectiveFamily !== 'all' && p.family !== effectiveFamily) return false;
      if (lens !== 'all') {
        const tier = (p.tier || (measuredMap.has(p.name) ? 'reference' : 'study')).toLowerCase();
        if (tier !== lens) return false;
      }
      if (q && !fuzzyMatch(q, `${p.name} ${p.title} ${p.tagline} ${p.arxiv_id} ${p.key_mechanism} ${p.config_summary.mixer}`)) {
        return false;
      }
      return true;
    });
  }, [presets, effectiveFamily, lens, query, measuredMap]);

  const totalPages = Math.max(1, Math.ceil(filteredPresets.length / ATLAS_PAGE_SIZE));
  const safePage = Math.min(page, totalPages - 1);
  const visiblePresets = useMemo(
    () => filteredPresets.slice(safePage * ATLAS_PAGE_SIZE, (safePage + 1) * ATLAS_PAGE_SIZE),
    [filteredPresets, safePage],
  );

  const defaultPreset = useMemo(
    () => presets.find((p) => p.name === 'dense_gqa') ?? presets[0],
    [presets],
  );
  const blueprintCfg = liveComposerCfg ?? composerPreset?.config_summary ?? defaultPreset?.config_summary;
  const blueprintAxes = [
    { key: 'mixer', label: t(lang, 'mixerWord'), val: blueprintCfg?.mixer ?? 'gqa' },
    { key: 'pe', label: t(lang, 'peWord'), val: blueprintCfg?.pe ?? 'rope' },
    { key: 'residual', label: lang === 'zh' ? '残差 (Residual)' : 'Residual', val: blueprintCfg?.residual ?? 'prenorm' },
    { key: 'norm', label: lang === 'zh' ? '归一化 (Norm)' : 'Norm', val: blueprintCfg?.norm ?? 'rmsnorm' },
    { key: 'ffn', label: t(lang, 'ffnWord'), val: blueprintCfg?.ffn ?? 'swiglu' },
  ];

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">04 / {t(lang, 'atlasEyebrow')}</div>
          <h1>{lang === 'zh' ? '架构图谱与五轴配置器' : 'Architecture Atlas & Five-Axis Composer'}</h1>
          <p className="section-desc">
            {lang === 'zh'
              ? '按家族或层级筛选成本审计预设，查看插件，或在五轴配置器中编辑架构。'
              : 'Filter cost-audited presets by family or tier, browse plugins, or edit an architecture in the five-axis composer.'}
          </p>
        </div>
        <EpistemicBadge kind="analytical" lang={lang} detail={`${presets.length} ${lang === 'zh' ? '预设' : 'presets'}`} />
      </div>

      <div className="sub-toolbar">
        <TabList
          ariaLabel={lang === 'zh' ? '架构与规范子视图' : 'Architectures Subviews'}
          value={sub}
          onChange={(next) => {
            setSub(next);
            onSubChange?.(next);
          }}
          options={[
            { id: 'atlas', label: lang === 'zh' ? '架构目录与插件' : 'Atlas & Plugins', count: presets.length },
            { id: 'composer', label: lang === 'zh' ? '五轴蓝图设计器' : '5-Axis Blueprint' },
            { id: 'arena', label: lang === 'zh' ? '竞技场与 Gym' : 'Arena & Gym', count: arenaCards.length || undefined },
            { id: 'rules', label: lang === 'zh' ? '工程准则与贡献' : 'Rules & Contribute', count: engineeringRules.length },
          ]}
        />
      </div>

      {sub === 'atlas' && (
        atlasLoading && !presets.length ? (
          <div className="empty-state">{lang === 'zh' ? '正在按需加载架构图谱目录...' : 'Loading Architecture Atlas...'}</div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div className="card">
              <div className="sub-toolbar" style={{ marginBottom: 12 }}>
                <input
                  type="search"
                  placeholder={t(lang, 'searchPlaceholder')}
                  value={query}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    setPage(0);
                  }}
                  style={{ minWidth: 260, flex: '1 1 260px' }}
                />
                <TabList
                  ariaLabel={lang === 'zh' ? '预设层级筛选' : 'Preset Tier Lens'}
                  value={lens}
                  onChange={(v) => {
                    setLens(v);
                    setPage(0);
                  }}
                  options={[
                    { id: 'all', label: t(lang, 'lensAll') },
                    { id: 'flagship', label: t(lang, 'lensFlagship') },
                    { id: 'reference', label: t(lang, 'lensReference') },
                    { id: 'study', label: t(lang, 'lensStudy') },
                    { id: 'archive', label: t(lang, 'lensArchive') },
                  ]}
                />
              </div>

              <div className="chip-list" style={{ marginBottom: 12 }}>
                <button
                  type="button"
                  className={`family-chip ${effectiveFamily === 'all' ? 'active' : ''}`}
                  onClick={() => {
                    setLocalFamily('all');
                    onResetFamily();
                    setPage(0);
                  }}
                >
                  {t(lang, 'lensAll')}
                </button>
                {FAMILY_ORDER.map((fam) => (
                  <button
                    key={fam}
                    type="button"
                    className={`family-chip ${effectiveFamily === fam ? 'active' : ''}`}
                    onClick={() => {
                      if (activeFamily !== 'all') onResetFamily();
                      setLocalFamily(fam);
                      setPage(0);
                    }}
                  >
                    <span className="legend-dot" style={{ background: toneForFamily(fam, theme) }} />
                    {familyLabel(fam, lang)}
                  </button>
                ))}
              </div>

              <div className="sub-toolbar" style={{ marginBottom: 12 }}>
                <span className="mono" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                  {t(lang, 'showingCount')} {visiblePresets.length} {t(lang, 'ofTotal')} {filteredPresets.length} {t(lang, 'presetsWord')}
                </span>
                <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                  <button type="button" className="btn btn-sm" disabled={safePage <= 0} onClick={() => setPage((p) => Math.max(0, p - 1))}>
                    {t(lang, 'prevPage')}
                  </button>
                  <span className="mono" style={{ fontSize: 12 }}>{safePage + 1} / {totalPages}</span>
                  <button type="button" className="btn btn-sm" disabled={safePage >= totalPages - 1} onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}>
                    {t(lang, 'nextPage')}
                  </button>
                </div>
              </div>

              {visiblePresets.length > 0 ? (
                <div className="atlas-grid">
                  {visiblePresets.map((p) => {
                    const measured = measuredMap.get(p.name);
                    const isPinned = pinned.includes(p.name);
                    return (
                      <article key={p.name} className="preset-card">
                        <div>
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, marginBottom: 6 }}>
                            <span className="pill">
                              <span className="legend-dot" style={{ background: toneForFamily(p.family, theme) }} />
                              {familyLabel(p.family, lang)}
                            </span>
                            {measured ? (
                              <span className="status-badge ok">{t(lang, 'measuredT0')}</span>
                            ) : (
                              <span className="status-badge info">{t(lang, 'catalogOnly')}</span>
                            )}
                          </div>
                          <button
                            type="button"
                            className="row-anchor-btn"
                            style={{ fontSize: 15, marginBottom: 3 }}
                            onClick={() => onOpenDossier(p.name)}
                          >
                            {p.title}
                          </button>
                          <div className="mono" style={{ fontSize: 11.5, color: 'var(--muted)', marginBottom: 6 }}>
                            {p.name}{p.arxiv_id ? ` · arXiv:${p.arxiv_id}` : ''}
                          </div>
                          <p style={{ margin: 0, fontSize: 12.5, color: 'var(--ink-soft)' }}>{p.tagline}</p>
                        </div>

                        <div>
                          <div className="surface-inset mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 8 }} title={lang === 'zh' ? '解析成本审计' : 'Analytical cost audit'}>
                            <span>d={p.config_summary.d_model ?? '—'}</span>
                            <span>{fmtCount(p.cost_audit.params_active)}</span>
                            <span>{fmtFlops(p.cost_audit.flops_per_token)}</span>
                            <span>{fmtBytes(p.cost_audit.kv_or_state_bytes_per_token)}</span>
                          </div>
                          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                            <button type="button" className="btn btn-sm" onClick={() => onOpenDossier(p.name)}>
                              {t(lang, 'detailsWord')}
                            </button>
                            <button
                              type="button"
                              className={`btn btn-sm ${isPinned ? 'btn-primary' : ''}`}
                              disabled={!isPinned && pinned.length >= MAX_COMPARE}
                              onClick={() => onPinPreset(p.name)}
                            >
                              {isPinned ? (lang === 'zh' ? '✓ 已固定' : '✓ Pinned') : (lang === 'zh' ? '+ 对比' : '+ Pin')}
                            </button>
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() => {
                                onSelectComposerPreset(p);
                                setSub('composer');
                                onSubChange?.('composer');
                              }}
                            >
                              {lang === 'zh' ? '蓝图编辑' : 'Blueprint'}
                            </button>
                          </div>
                        </div>
                      </article>
                    );
                  })}
                </div>
              ) : (
                <div className="empty-state">{t(lang, 'noResults')}</div>
              )}
            </div>

            {plugins.length > 0 && (
              <div className="card">
                <div className="card-head">
                  <div>
                    <h2 className="card-title">{t(lang, 'pluginsHeading')} ({plugins.length})</h2>
                    <p className="card-sub">
                      {lang === 'zh'
                        ? '外部插件零执行发现协议（TINYARCH_LAB_METHOD_PATHS），审计通过后自动融入等算力目录。'
                        : 'Zero-execution discovery plugins via TINYARCH_LAB_METHOD_PATHS.'}
                    </p>
                  </div>
                </div>
                <div className="table-wrap">
                  <table className="ed-table">
                    <thead>
                      <tr>
                        <th>{lang === 'zh' ? '插件 ID' : 'Plugin ID'}</th>
                        <th>{lang === 'zh' ? '类型' : 'Type'}</th>
                        <th>{t(lang, 'familyWord')}</th>
                        <th>{lang === 'zh' ? '说明与来源' : 'Description & Source'}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {plugins.map((pl) => {
                        const paperObj = typeof pl.paper === 'object' && pl.paper ? (pl.paper as Record<string, unknown>) : null;
                        const paperTitle = typeof paperObj?.title === 'string' ? paperObj.title : '';
                        const sourcePath =
                          typeof pl.module === 'string'
                            ? pl.module
                            : typeof pl.source === 'string'
                              ? pl.source
                              : typeof pl.file === 'string'
                                ? pl.file
                                : '';
                        const summary = pl.description || pl.title || paperTitle || '';
                        return (
                          <tr key={pl.name}>
                            <td className="mono" style={{ fontWeight: 650 }}>{pl.name}</td>
                            <td className="mono">{String(pl.plugin_type ?? 'plugin')}</td>
                            <td>{familyLabel(pl.family ?? 'others', lang)}</td>
                            <td>
                              <div>{summary}</div>
                              {sourcePath && (
                                <div className="mono" style={{ fontSize: 11, color: 'var(--muted)', marginTop: 2 }}>
                                  {sourcePath}
                                </div>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )
      )}

      {sub === 'composer' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="card">
            <div className="card-head">
              <div>
                <h2 className="card-title">{lang === 'zh' ? '点击式五轴架构蓝图' : 'Interactive 5-Axis Architectural Blueprint'}</h2>
                <p className="card-sub">
                  {lang === 'zh'
                    ? '点击下方五个正交轴（Mixer · PE · Residual · Norm · FFN）定位结构，并在下方实时编辑与重算开销。'
                    : 'Select any of the 5 orthogonal axes (Mixer · PE · Residual · Norm · FFN) and mutate hyperparameters live with instant FLOPs, KV-footprint, and decode-AI estimation.'}
                </p>
              </div>
              <EpistemicBadge kind="analytical" lang={lang} />
            </div>

            <div className="blueprint-node-grid" style={{ marginBottom: 14 }}>
              {blueprintAxes.map((ax) => (
                <button
                  key={ax.key}
                  type="button"
                  className={`blueprint-node ${focusAxis === ax.key ? 'active' : ''}`}
                  onClick={() => setFocusAxis(ax.key)}
                >
                  <span style={{ fontSize: 11.5, color: 'var(--muted)', fontWeight: 600 }}>{ax.label}</span>
                  <strong className="mono" style={{ fontSize: 13, color: 'var(--ink-strong)' }}>{configLabel(ax.val, lang)}</strong>
                </button>
              ))}
            </div>

            <FiveAxisComposer
              presets={presets}
              composerPreset={composerPreset}
              lang={lang}
              embedded
              focusAxis={focusAxis}
              onConfigChange={setLiveComposerCfg}
            />
          </div>

          <details className="disclosure">
            <summary>{t(lang, 'studioHeading')}</summary>
            <div className="disclosure-body">
              <MechanismStudio lang={lang} />
            </div>
          </details>
        </div>
      )}

      {sub === 'arena' && (
        arenaLoading || !verticalTracks ? (
          <div className="empty-state">{lang === 'zh' ? '正在按需加载竞技场与 Gym 沙箱记录...' : 'Loading Arena & Signed Gym Sandbox...'}</div>
        ) : (
          <ArenaGymView
            cards={arenaCards}
            trajectories={arenaTrajectories}
            verticalTracks={verticalTracks}
            lang={lang}
            embedded
            onSelectCard={onSelectArenaCard}
            onOpenDrawer={onOpenDossier}
          />
        )
      )}

      {sub === 'rules' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="card">
            <div className="card-head">
              <div>
                <h2 className="card-title">{t(lang, 'contributeHeading')}</h2>
                <p className="card-sub">
                  {lang === 'zh' ? '通过标准化脚手架、算力预检与零污染公开审计流程提交新架构。' : 'Scaffold presets, run FLOPs calibration, and validate zero-leak hygiene.'}
                </p>
              </div>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    if (!navigator.clipboard?.writeText) {
                      setCopiedCli('failed');
                      return;
                    }
                    navigator.clipboard
                      .writeText(contributeCmd)
                      .then(() => setCopiedCli('copied'))
                      .catch(() => setCopiedCli('failed'));
                  }}
                >
                  {copiedCli === 'copied'
                    ? (lang === 'zh' ? '✓ 已复制' : '✓ Copied')
                    : copiedCli === 'failed'
                      ? (lang === 'zh' ? '复制失败' : 'Copy failed')
                      : (lang === 'zh' ? '复制 CLI' : 'Copy CLI')}
                </button>
                <a className="btn btn-secondary" href={docsUrl(lang, 'guides/submit-a-result/')}>
                  {t(lang, 'navDocs')} ↗
                </a>
              </div>
            </div>
            <pre className="code-block">{contributeCmd}</pre>
          </div>

          {designTimeline.length > 0 && (
            <div className="card">
              <div className="card-head">
                <h2 className="card-title">{lang === 'zh' ? '七项关键架构演进节点' : '7 Architectural Design Milestones'}</h2>
              </div>
              <div className="three-col">
                {designTimeline.map((m) => (
                  <div key={m.id} className="surface-inset">
                    <div className="mono" style={{ fontSize: 11.5, color: 'var(--muted)' }}>
                      #{m.stage} · {m.tag}
                    </div>
                    <strong style={{ fontSize: 13.5, color: 'var(--ink-strong)' }}>
                      {lang === 'zh' ? m.zh_title : m.title}
                    </strong>
                    <p style={{ margin: '5px 0 0', fontSize: 12.5 }}>{lang === 'zh' ? m.zh_rule : m.rule}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {engineeringRules.length > 0 && (
            <div className="card">
              <div className="card-head">
                <h2 className="card-title">{lang === 'zh' ? `${engineeringRules.length} 条工程验证规则` : `${engineeringRules.length} LLM Engineering Rules`}</h2>
                <input
                  type="search"
                  aria-label={lang === 'zh' ? '筛选工程规则' : 'Filter engineering rules'}
                  placeholder={lang === 'zh' ? '搜索规则 / 领域...' : 'Filter rules or domain...'}
                  value={ruleQuery}
                  onChange={(e) => setRuleQuery(e.target.value)}
                  style={{ minWidth: 220 }}
                />
              </div>
              {filteredRules.length > 0 ? (
                <div className="table-wrap">
                  <table className="ed-table compact-first">
                    <thead>
                      <tr>
                        <th className="num">#</th>
                        <th>{t(lang, 'domainWord')}</th>
                        <th>{t(lang, 'failureModeWord')}</th>
                        <th>{t(lang, 'verifRuleWord')}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredRules.map((r) => (
                        <tr key={r.rank}>
                          <td className="num mono">{r.rank}</td>
                          <td>{lang === 'zh' && r.zh_domain ? r.zh_domain : r.domain}</td>
                          <td style={{ color: 'var(--muted)' }}>{lang === 'zh' && r.zh_pitfall ? r.zh_pitfall : r.pitfall}</td>
                          <td style={{ fontWeight: 550 }}>{lang === 'zh' && r.zh_rule ? r.zh_rule : r.rule}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="empty-state">{t(lang, 'noResults')}</div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
};
