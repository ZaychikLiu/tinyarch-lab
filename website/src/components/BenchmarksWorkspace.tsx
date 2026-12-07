import React, { useMemo, useState } from 'react';
import type {
  IsoFlopRow,
  Lang,
  OptimizerRow,
  ParityRow,
  PresetRecord,
  Theme,
  TrackId,
} from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import { CURVE_REPLAY_PALETTE_DARK, CURVE_REPLAY_PALETTE_LIGHT, toneForFamily } from '../lib/palette';
import {
  extractCi95,
  extractMds6Scores,
  extractNoiseFloor,
  extractSeedStd,
  inferRunFamily,
  matchesTrack,
  resolveFairnessDisplay,
  TRACK_ORDER,
  trackLabel,
} from '../lib/tracks';
import {
  fmtBytes,
  fmtCount,
  fmtNum,
  fmtPct,
  fmtSigned,
  metricValueAtStep,
  rankWithTies,
  selectTrajectoryCandidate,
  type CurveMetric,
} from '../lib/math';
import { MAX_COMPARE } from '../lib/compare';
import { fuzzyMatch, updateHashParams } from '../lib/routes';
import { useStepReplay } from '../lib/useStepReplay';
import { TabList } from './TabList';
import { EpistemicBadge, EpistemicLegend } from './EpistemicBadge';
import { TermTooltip } from './TermTooltip';
import { Constellation } from './Constellation';
import { LearningChart } from './LearningChart';
import { FamilyTradeoffChart } from './FamilyTradeoffChart';
import { CoreBreakdownPanel } from './CoreBreakdownPanel';

export type BenchmarksSubView = 'leaderboard' | 'results' | 'pareto' | 'optimizers' | 'core';
type RankMetric = 'val_bpb' | 'mqar_acc' | 'induction_acc';
type SortKey = 'rank' | 'preset' | 'family' | 'admitted' | 'val_bpb' | 'mqar_acc' | 'induction_acc' | 'params_active' | 'rel_flops_err' | 'mds6';

const TRACK_SET = new Set<string>(TRACK_ORDER);

function resolveInitialTrack(raw?: string | null): TrackId {
  return raw && TRACK_SET.has(raw) ? (raw as TrackId) : 'all';
}

function resolveInitialMetric(raw?: string | null): RankMetric {
  if (raw === 'mqar_acc' || raw === 'induction_acc') return raw;
  return 'val_bpb';
}

function csvCell(v: unknown): string {
  const s = v === null || v === undefined ? '' : String(v);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function downloadBlob(filename: string, mime: string, text: string): void {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

interface BenchmarksWorkspaceProps {
  runs: IsoFlopRow[];
  baseline?: IsoFlopRow;
  presets: Map<string, PresetRecord>;
  optimizers: OptimizerRow[];
  parity: ParityRow[];
  precision?: Record<string, unknown>;
  activeFamily: string;
  initialSubView?: string;
  initialRunId?: string | null;
  initialTrack?: string | null;
  initialMetric?: string | null;
  pinned: string[];
  lang: Lang;
  theme: Theme;
  onPinPreset: (name: string) => void;
  onOpenDossier: (presetName: string) => void;
  onSelectFamily?: (family: string) => void;
  onResetFamily: () => void;
  onSubChange?: (sub: string) => void;
}

export const BenchmarksWorkspace: React.FC<BenchmarksWorkspaceProps> = ({
  runs,
  baseline,
  presets,
  optimizers,
  parity,
  activeFamily,
  initialSubView,
  initialRunId,
  initialTrack,
  initialMetric,
  pinned,
  lang,
  theme,
  onPinPreset,
  onOpenDossier,
  onSelectFamily,
  onResetFamily,
  onSubChange,
}) => {
  const resolveInitialSub = (s?: string): BenchmarksSubView => {
    if (s === 'leaderboard') return 'leaderboard';
    if (s === 'pareto') return 'pareto';
    if (s === 'optimizers' || s === 'parity') return 'optimizers';
    if (s === 'core' || s === 'mds6') return 'core';
    if (s === 'results') return 'results';
    return 'leaderboard';
  };

  const [subView, setSubView] = useState<BenchmarksSubView>(() => resolveInitialSub(initialSubView));
  const [track, setTrack] = useState<TrackId>(() => resolveInitialTrack(initialTrack));
  const [metric, setMetric] = useState<RankMetric>(() => resolveInitialMetric(initialMetric));
  const [sortKey, setSortKey] = useState<SortKey>('rank');
  const [sortAsc, setSortAsc] = useState(true);
  const [replayMode, setReplayMode] = useState<'final' | 'replay'>('final');
  const [curveMode, setCurveMode] = useState<'all' | 'delta' | 'vs_dense'>('all');
  const [curveMetric, setCurveMetric] = useState<CurveMetric>('val_bpb');
  const [focusedPreset, setFocusedPreset] = useState<string | null>(initialRunId ?? null);
  const [comparePreset, setComparePreset] = useState<string>(() => initialRunId ?? '');
  const [tableQuery, setTableQuery] = useState('');
  const [legendOpen, setLegendOpen] = useState(false);

  React.useEffect(() => {
    if (initialSubView) setSubView(resolveInitialSub(initialSubView));
  }, [initialSubView]);

  React.useEffect(() => {
    const resolvedTrack = resolveInitialTrack(initialTrack);
    setTrack((prev) => (prev === resolvedTrack ? prev : resolvedTrack));
  }, [initialTrack]);

  React.useEffect(() => {
    const nextMetric = resolveInitialMetric(initialMetric);
    setMetric((prev) => (prev === nextMetric ? prev : nextMetric));
  }, [initialMetric]);

  const handleTrackChange = (next: TrackId) => {
    setTrack(next);
    updateHashParams((q) => {
      if (next === 'all') q.delete('track');
      else q.set('track', next);
    });
  };

  const handleMetricChange = (next: RankMetric) => {
    setMetric(next);
    updateHashParams((q) => {
      if (next === 'val_bpb') q.delete('metric');
      else q.set('metric', next);
    });
  };

  React.useEffect(() => {
    if (!initialRunId) return;
    setFocusedPreset(initialRunId);
    if (initialRunId !== 'dense_gqa') setComparePreset(initialRunId);
  }, [initialRunId]);

  const pool = useMemo(
    () =>
      runs.filter((r) => {
        if (activeFamily !== 'all' && inferRunFamily(r, presets) !== activeFamily) return false;
        if (!matchesTrack(r, track, presets)) return false;
        return true;
      }),
    [runs, activeFamily, track, presets],
  );

  const steps = useMemo(() => {
    const first = runs.find((r) => r.learning_curve?.length);
    return first ? first.learning_curve.map((p) => p.step) : [1];
  }, [runs]);

  const { activeStepIdx, setStepIdx, playing, setPlaying } = useStepReplay(
    steps.length,
    820,
    replayMode === 'replay',
  );
  const activeStep = steps[replayMode === 'final' ? steps.length - 1 : activeStepIdx] ?? 1;

  const scoreStep = replayMode === 'replay' ? activeStep : undefined;
  const ranked = useMemo(() => rankWithTies(pool, metric, scoreStep), [pool, metric, scoreStep]);

  const sortedRows = useMemo(() => {
    const q = tableQuery.trim();
    const base = q
      ? ranked.filter(({ run }) => fuzzyMatch(q, `${run.preset} ${inferRunFamily(run, presets)}`))
      : ranked;
    if (sortKey === 'rank') return sortAsc ? base : [...base].reverse();
    return [...base].sort((a, b) => {
      let cmp = 0;
      if (sortKey === 'preset') cmp = a.run.preset.localeCompare(b.run.preset);
      else if (sortKey === 'family') cmp = inferRunFamily(a.run, presets).localeCompare(inferRunFamily(b.run, presets));
      else if (sortKey === 'admitted') {
        const ord = { admitted: 0, provisional: 1, disqualified: 2 };
        cmp = ord[resolveFairnessDisplay(a.run, lang).status] - ord[resolveFairnessDisplay(b.run, lang).status];
      } else if (sortKey === 'mds6') {
        const am = extractMds6Scores(a.run.mds6)?.composite ?? null;
        const bm = extractMds6Scores(b.run.mds6)?.composite ?? null;
        if (am === null && bm === null) return 0;
        if (am === null) return 1;
        if (bm === null) return -1;
        cmp = am - bm;
      } else if (sortKey === 'val_bpb' || sortKey === 'mqar_acc' || sortKey === 'induction_acc') {
        cmp = metricValueAtStep(a.run, sortKey, scoreStep) - metricValueAtStep(b.run, sortKey, scoreStep);
      } else {
        const av = Number(a.run[sortKey] ?? 0);
        const bv = Number(b.run[sortKey] ?? 0);
        cmp = av - bv;
      }
      return sortAsc ? cmp : -cmp;
    });
  }, [ranked, sortKey, sortAsc, presets, lang, scoreStep, tableQuery]);

  const kpis = useMemo(() => {
    const protocolValid = pool.filter((r) => resolveFairnessDisplay(r, lang).protocolValid).length;
    const bestBpbRow = [...pool].sort((a, b) => a.val_bpb - b.val_bpb)[0];
    const bestMqarRow = [...pool].sort((a, b) => b.mqar_acc - a.mqar_acc)[0];
    const denseBpb = baseline?.val_bpb ?? bestBpbRow?.val_bpb ?? 0;
    return {
      total: pool.length,
      protocolValid,
      bestBpbRow,
      bestMqarRow,
      deltaBestBpb: bestBpbRow ? bestBpbRow.val_bpb - denseBpb : 0,
    };
  }, [pool, baseline, lang]);

  const curveColorMap = useMemo(() => {
    const pal = theme === 'dark' ? CURVE_REPLAY_PALETTE_DARK : CURVE_REPLAY_PALETTE_LIGHT;
    const map = new Map<string, string>();
    pool.forEach((r, idx) => {
      map.set(r.preset, pal[idx % pal.length]!);
    });
    return map;
  }, [pool, theme]);

  const trajectoryCandidate = curveMode === 'vs_dense'
    ? selectTrajectoryCandidate(pool, comparePreset, focusedPreset)
    : undefined;
  const chartRuns = useMemo(() => {
    if (curveMode === 'vs_dense') {
      const anchorRow =
        pool.find((r) => r.preset === 'dense_gqa') ??
        runs.find((r) => r.preset === 'dense_gqa') ??
        baseline;
      const out: typeof pool = [];
      if (anchorRow) out.push(anchorRow);
      if (trajectoryCandidate && trajectoryCandidate.preset !== anchorRow?.preset) out.push(trajectoryCandidate);
      return out;
    }
    if (pool.length <= 14) return pool;
    const sliced = pool.slice(0, 14);
    const pinnedRun = pool.find((r) => r.preset === focusedPreset) ?? pool.find((r) => r.preset === comparePreset);
    if (pinnedRun && !sliced.includes(pinnedRun)) return [...sliced.slice(0, 13), pinnedRun];
    return sliced;
  }, [curveMode, comparePreset, focusedPreset, pool, runs, baseline, trajectoryCandidate]);

  const sortedOptimizers = useMemo(
    () => [...optimizers].sort((a, b) => (a.val_bpb ?? Infinity) - (b.val_bpb ?? Infinity)),
    [optimizers],
  );

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortAsc((v) => !v);
    else {
      setSortKey(key);
      setSortAsc(key === 'rank' || key === 'val_bpb' || key === 'rel_flops_err' || key === 'preset');
    }
  };

  const sortArrow = (key: SortKey) => (sortKey === key ? (sortAsc ? ' ↑' : ' ↓') : '');
  const ariaSort = (key: SortKey): 'ascending' | 'descending' | 'none' =>
    sortKey !== key ? 'none' : sortAsc ? 'ascending' : 'descending';

  const handleExportLeaderboardCsv = () => {
    const baselineBpb = baseline ? metricValueAtStep(baseline, 'val_bpb', scoreStep) : null;
    const header = [
      'rank',
      'preset',
      'family',
      'd_model',
      'protocol_status',
      'vs_anchor',
      'val_bpb',
      'delta_bpb_vs_anchor',
      'mqar_acc',
      'induction_acc',
      'mds6_composite',
      'params_active',
      'kv_or_state_bytes_per_token',
      'rel_flops_err',
    ];
    const rowsCsv = sortedRows.map(({ run, rank }) => {
      const fam = inferRunFamily(run, presets);
      const fair = resolveFairnessDisplay(run, lang);
      const mds = extractMds6Scores(run.mds6);
      const bpb = metricValueAtStep(run, 'val_bpb', scoreStep);
      const mqar = metricValueAtStep(run, 'mqar_acc', scoreStep);
      const ind = metricValueAtStep(run, 'induction_acc', scoreStep);
      const delta = baselineBpb !== null ? bpb - baselineBpb : '';
      return [
        rank,
        run.preset,
        fam,
        run.config_summary?.d_model ?? '',
        fair.status,
        fair.isAnchor ? 'anchor' : fair.vsAnchor,
        bpb,
        delta,
        mqar,
        ind,
        mds?.composite ?? '',
        run.params_active,
        run.kv_or_state_bytes_per_token,
        run.rel_flops_err,
      ].map(csvCell).join(',');
    });
    downloadBlob(`tinyarch-lab-leaderboard-${track}-${metric}.csv`, 'text/csv;charset=utf-8', [header.join(','), ...rowsCsv].join('\n'));
  };

  const handleExportLeaderboardJson = () => {
    const baselineBpb = baseline ? metricValueAtStep(baseline, 'val_bpb', scoreStep) : null;
    const payload = sortedRows.map(({ run, rank }) => {
      const fam = inferRunFamily(run, presets);
      const fair = resolveFairnessDisplay(run, lang);
      const mds = extractMds6Scores(run.mds6);
      const bpb = metricValueAtStep(run, 'val_bpb', scoreStep);
      return {
        rank,
        preset: run.preset,
        family: fam,
        d_model: run.config_summary?.d_model ?? null,
        protocol_status: fair.status,
        vs_anchor: fair.isAnchor ? 'anchor' : fair.vsAnchor,
        step: scoreStep ?? 'final',
        val_bpb: bpb,
        delta_bpb_vs_anchor: baselineBpb !== null ? bpb - baselineBpb : null,
        mqar_acc: metricValueAtStep(run, 'mqar_acc', scoreStep),
        induction_acc: metricValueAtStep(run, 'induction_acc', scoreStep),
        mds6_composite: mds?.composite ?? null,
        params_active: run.params_active,
        kv_or_state_bytes_per_token: run.kv_or_state_bytes_per_token,
        rel_flops_err: run.rel_flops_err,
      };
    });
    downloadBlob(`tinyarch-lab-leaderboard-${track}-${metric}.json`, 'application/json;charset=utf-8', JSON.stringify(payload, null, 2));
  };

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">01 / {lang === 'zh' ? '基准与对照' : 'BENCHMARKS'}</div>
          <h1>{lang === 'zh' ? 'T0-v2 受控对照与小尺度实验台' : 'T0-v2 Controlled Reference Workbench'}</h1>
          <p className="section-desc">
            {lang === 'zh'
              ? '算力准入以 Dense GQA 为锚点，预检误差上限为 1%，累计误差上限为 2%。'
              : 'Compute admission allows up to 1% preflight and 2% cumulative FLOPs deviation from Dense GQA.'}
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <EpistemicBadge kind="measured" lang={lang} detail={lang === 'zh' ? '微型 CPU · 60 步' : 'Micro-CPU · 60 steps'} />
          {activeFamily !== 'all' && (
            <button type="button" className="btn btn-sm" onClick={onResetFamily}>
              {familyLabel(activeFamily, lang)} ×
            </button>
          )}
        </div>
      </div>

      {/* Scope & Credit Attribution */}
      <div className="scope-banner" role="note" aria-label={t(lang, 'scopeCreditTitle')} style={{ padding: '10px 14px' }}>
        <div style={{ fontSize: 12.5, lineHeight: 1.55 }}>
          <strong>{t(lang, 'scopeCreditTitle')}:</strong>{' '}
          {lang === 'zh' ? (
            <>
              面向小尺度等算力（iso-FLOP）消融实验的独立净室 PyTorch 复现与组件组合实验台；所有架构与算子组件的原创学术归属均属于原论文作者（见{' '}
              <a
                href="https://github.com/ZaychikLiu/tinyarch-lab/blob/main/THIRD_PARTY_NOTICES.md"
                target="_blank"
                rel="noreferrer"
                className="mono"
                style={{ fontSize: 11.5 }}
              >
                THIRD_PARTY_NOTICES.md
              </a>
              ）。内置 <code className="mono">T0-v2</code>（<code className="mono">d=32</code>）数值仅为微型 CPU 受控基线而非前沿尺度结论（<code className="mono">T1/T2/T3</code> 均保持 <code className="mono">open</code>）。
            </>
          ) : (
            <>
              Independent clean-room PyTorch re-implementation &amp; composition workbench for small-scale iso-FLOP ablations. All component credit belongs to the original paper authors (
              <a
                href="https://github.com/ZaychikLiu/tinyarch-lab/blob/main/THIRD_PARTY_NOTICES.md"
                target="_blank"
                rel="noreferrer"
                className="mono"
                style={{ fontSize: 11.5 }}
              >
                THIRD_PARTY_NOTICES.md
              </a>
              ). Bundled <code className="mono">T0-v2</code> (<code className="mono">d=32</code>) numbers are micro-CPU controlled baselines rather than frontier claims (<code className="mono">T1/T2/T3</code> remain <code className="mono">open</code>).
            </>
          )}
        </div>
      </div>

      {/* KPI Strip */}
      <div className="kpi-strip">
        <div className="kpi-card">
          <div className="kpi-label">
            <TermTooltip term="isoflop" lang={lang}>{lang === 'zh' ? '等算力对齐运行' : 'Aligned Runs'}</TermTooltip>
          </div>
          <div className="kpi-value">{kpis.total}</div>
          <div className="kpi-meta">{kpis.protocolValid}/{kpis.total} {lang === 'zh' ? '满足协议合规' : 'protocol valid'}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <TermTooltip term="bpb" lang={lang}>{lang === 'zh' ? '最优验证 BPB' : 'Best Val BPB'}</TermTooltip>
          </div>
          <div className="kpi-value">{kpis.bestBpbRow ? fmtNum(kpis.bestBpbRow.val_bpb, 4) : '—'}</div>
          <div className="kpi-meta mono">
            {kpis.bestBpbRow?.preset ?? '—'} ({fmtSigned(kpis.deltaBestBpb, 4)})
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <TermTooltip term="mqar" lang={lang}>{lang === 'zh' ? '最高 MQAR 召回' : 'Top MQAR Recall'}</TermTooltip>
          </div>
          <div className="kpi-value">{kpis.bestMqarRow ? fmtPct(kpis.bestMqarRow.mqar_acc, 1) : '—'}</div>
          <div className="kpi-meta mono">{kpis.bestMqarRow?.preset ?? '—'}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <TermTooltip term="pion" lang={lang} align="right">{lang === 'zh' ? '优化器 / 一致性检查' : 'Optimizers / Parity'}</TermTooltip>
          </div>
          <div className="kpi-value">{optimizers.length} / {parity.length}</div>
          <div className="kpi-meta">{lang === 'zh' ? '同构基线几何对照 + 因果误差审校' : 'Isomorphic LR sweep + chunkwise parity'}</div>
        </div>
      </div>

      <div className="scope-banner" style={{ display: 'flex', flexDirection: 'column', gap: 6, padding: '8px 12px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10 }}>
          <div style={{ fontSize: 12 }}>
            <strong>{t(lang, 't0ScopeTitle')}:</strong> {t(lang, 't0ScopeBody')}
          </div>
          <button
            type="button"
            className="btn btn-sm"
            aria-expanded={legendOpen}
            title={lang === 'zh' ? '显示/收起四级证据图例' : 'Toggle epistemic tier legend'}
            onClick={() => setLegendOpen((v) => !v)}
            style={{ flexShrink: 0 }}
          >
            ? {lang === 'zh' ? '证据图例' : 'Legend'}
          </button>
        </div>
        {legendOpen && <EpistemicLegend lang={lang} />}
      </div>

      {/* Sub-view switcher + Track Filter */}
      <div className="sub-toolbar">
        <TabList
          ariaLabel={lang === 'zh' ? '基准评测子视图' : 'Benchmarks Subviews'}
          value={subView}
          onChange={(next) => {
            setSubView(next);
            onSubChange?.(next);
          }}
          options={[
            { id: 'leaderboard', label: lang === 'zh' ? 'T0-v2 受控对照矩阵' : 'T0-v2 Controlled Reference Matrix', count: pool.length },
            { id: 'results', label: lang === 'zh' ? '学习曲线' : 'Learning Curves' },
            { id: 'pareto', label: lang === 'zh' ? '家族帕累托' : 'Family Pareto' },
            { id: 'optimizers', label: lang === 'zh' ? '优化器与一致性' : 'Optimizers & Parity', count: optimizers.length },
            { id: 'core', label: 'CORE-22 & MDS-6' },
          ]}
        />

        {(subView === 'results' || subView === 'pareto') && (
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12.5 }}>
            <span style={{ color: 'var(--muted)' }}>{t(lang, 'trackFilterLabel')}:</span>
            <select
              aria-label={t(lang, 'trackFilterLabel')}
              value={track}
              onChange={(e) => handleTrackChange(e.target.value as TrackId)}
            >
              {TRACK_ORDER.map((tr) => (
                <option key={tr} value={tr}>
                  {trackLabel(tr, lang)}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      {subView === 'leaderboard' && (
        <div className="card">
          <div className="card-head" style={{ marginBottom: 8 }}>
            <div>
              <h2 className="card-title">{lang === 'zh' ? 'T0-v2 受控对照矩阵' : 'T0-v2 Controlled Reference Matrix'}</h2>
              <p className="card-sub">
                {scoreStep === undefined
                  ? (lang === 'zh' ? '按最终汇总指标排名。' : 'Ranked by final aggregate metrics.')
                  : (lang === 'zh' ? `按第 ${scoreStep} 步检查点排名。` : `Ranked at checkpoint step ${scoreStep}.`)}
              </p>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
              <input
                type="search"
                aria-label={lang === 'zh' ? '搜索预设或家族' : 'Search presets or families'}
                placeholder={lang === 'zh' ? '筛选模型...' : 'Filter models...'}
                value={tableQuery}
                onChange={(e) => setTableQuery(e.target.value)}
                style={{ width: 164 }}
              />
              <select
                aria-label={t(lang, 'trackFilterLabel')}
                value={track}
                onChange={(e) => handleTrackChange(e.target.value as TrackId)}
              >
                {TRACK_ORDER.map((tr) => (
                  <option key={tr} value={tr}>
                    {trackLabel(tr, lang)}
                  </option>
                ))}
              </select>
              <TabList
                ariaLabel={lang === 'zh' ? '排名指标' : 'Ranking metric'}
                value={metric}
                onChange={handleMetricChange}
                options={[
                  { id: 'val_bpb', label: t(lang, 'valBpb') },
                  { id: 'mqar_acc', label: t(lang, 'mqarAcc') },
                  { id: 'induction_acc', label: t(lang, 'inductionAcc') },
                ]}
              />
              <TabList
                ariaLabel={lang === 'zh' ? '回放模式' : 'Replay mode'}
                value={replayMode}
                onChange={setReplayMode}
                options={[
                  { id: 'final', label: t(lang, 'modeFinal') },
                  { id: 'replay', label: t(lang, 'modeReplay') },
                ]}
              />
              <button
                type="button"
                className="btn btn-sm"
                disabled={sortedRows.length === 0}
                onClick={handleExportLeaderboardCsv}
              >
                {lang === 'zh' ? '下载 CSV' : 'Download CSV'}
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={sortedRows.length === 0}
                onClick={handleExportLeaderboardJson}
              >
                {lang === 'zh' ? '导出 JSON' : 'Export JSON'}
              </button>
            </div>
          </div>

          {replayMode === 'replay' && (
            <div className="surface-inset" style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 12 }}>
              <button type="button" className="btn btn-sm" onClick={() => setPlaying((p) => !p)}>
                {playing ? t(lang, 'pauseLabel') : t(lang, 'playLabel')}
              </button>
              <input
                type="range"
                min={0}
                max={Math.max(0, steps.length - 1)}
                value={activeStepIdx}
                onChange={(e) => {
                  setPlaying(false);
                  setStepIdx(Number(e.target.value));
                }}
                style={{ flex: 1 }}
                aria-label={t(lang, 'stepLabel')}
              />
              <span className="mono" style={{ fontSize: 12.5 }}>{t(lang, 'stepLabel')} {activeStep}</span>
            </div>
          )}

          <div className="table-wrap">
            <table className="ed-table">
              <thead>
                <tr>
                  <th aria-sort={ariaSort('preset')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('preset')}>
                      {t(lang, 'modelWord')}{sortArrow('preset')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('rank')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('rank')}>
                      #{sortArrow('rank')}
                    </button>
                  </th>
                  <th aria-sort={ariaSort('family')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('family')}>
                      {t(lang, 'familyWord')}{sortArrow('family')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('admitted')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('admitted')}>
                      {lang === 'zh' ? 'Δ BPB 相对锚点' : 'Δ BPB vs Anchor'}{sortArrow('admitted')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('val_bpb')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('val_bpb')}>
                      {t(lang, 'valBpb')}{sortArrow('val_bpb')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('mqar_acc')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('mqar_acc')}>
                      {t(lang, 'mqarAcc')}{sortArrow('mqar_acc')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('induction_acc')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('induction_acc')}>
                      {t(lang, 'inductionAcc')}{sortArrow('induction_acc')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('mds6')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('mds6')}>
                      MDS-6{sortArrow('mds6')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('params_active')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('params_active')}>
                      {t(lang, 'paramsActive')}{sortArrow('params_active')}
                    </button>
                  </th>
                  <th className="num">{t(lang, 'kvPerTok')}</th>
                  <th className="num" aria-sort={ariaSort('rel_flops_err')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('rel_flops_err')}>
                      {t(lang, 'relErrWord')}{sortArrow('rel_flops_err')}
                    </button>
                  </th>
                  <th>{lang === 'zh' ? '对比' : 'Compare'}</th>
                </tr>
              </thead>
              <tbody>
                {sortedRows.map(({ run, rank }) => {
                  const fam = inferRunFamily(run, presets);
                  const fair = resolveFairnessDisplay(run, lang);
                  const mds = extractMds6Scores(run.mds6);
                  const bpbStd = extractSeedStd(run, 'val_bpb');
                  const ci = extractCi95(run, 'delta_val_bpb');
                  const nf = extractNoiseFloor(run);
                  const isPinned = pinned.includes(run.preset);
                  const bpbAtStep = metricValueAtStep(run, 'val_bpb', scoreStep);
                  const mqarAtStep = metricValueAtStep(run, 'mqar_acc', scoreStep);
                  const inductionAtStep = metricValueAtStep(run, 'induction_acc', scoreStep);
                  const ciText = scoreStep === undefined && ci ? `Δ95% [${fmtNum(ci.low, 3)}, ${fmtNum(ci.high, 3)}]` : '';
                  const baselineBpb = baseline ? metricValueAtStep(baseline, 'val_bpb', scoreStep) : null;
                  const deltaBpbAnchor = baselineBpb !== null ? bpbAtStep - baselineBpb : null;
                  const isAnchorRow = fair.isAnchor || run.preset === 'dense_gqa';
                  const dotTone = isAnchorRow ? 'anchor' : fair.tone;
                  const fullFairTip = [
                    fair.tooltip,
                    nf.above === false ? t(lang, 'withinNoiseLabel') : '',
                    ciText,
                  ]
                    .filter(Boolean)
                    .join(' · ');
                  return (
                    <tr
                      key={run.preset}
                      className={`row-click ${focusedPreset === run.preset ? 'row-selected' : ''}`}
                      onClick={(e) => {
                        if ((e.target as HTMLElement).closest('button, a, select, input')) return;
                        onOpenDossier(run.preset);
                      }}
                    >
                      <td>
                        <div style={{ display: 'flex', alignItems: 'baseline', gap: 6, whiteSpace: 'nowrap' }} title={ciText || undefined}>
                          <button
                            type="button"
                            className="row-anchor-btn mono"
                            onClick={() => onOpenDossier(run.preset)}
                          >
                            {run.preset}
                          </button>
                          <span className="mono" style={{ fontSize: 11.5, color: 'var(--muted)' }}>
                            d={run.config_summary?.d_model ?? '—'}
                          </span>
                        </div>
                      </td>
                      <td className="num mono" style={{ fontWeight: 700 }}>{rank}</td>
                      <td style={{ whiteSpace: 'nowrap' }}>
                        <span className="legend-dot" style={{ background: toneForFamily(fam, theme), marginRight: 6 }} />
                        {familyLabel(fam, lang)}
                      </td>
                      <td className="num" title={fullFairTip}>
                        <div style={{ display: 'inline-flex', alignItems: 'center', justifyContent: 'flex-end', gap: 6, whiteSpace: 'nowrap' }}>
                          <span className={`status-dot ${dotTone}`} aria-label={fair.label} />
                          {isAnchorRow ? (
                            <span className="status-badge anchor">{lang === 'zh' ? '锚点' : 'ANCHOR'}</span>
                          ) : (
                            <span
                              className="mono"
                              style={{
                                fontWeight: 600,
                                color:
                                  fair.status === 'disqualified'
                                    ? 'var(--err)'
                                    : fair.vsAnchor === 'superior' && deltaBpbAnchor !== null && deltaBpbAnchor < 0
                                      ? 'var(--ok)'
                                      : fair.vsAnchor === 'inferior' && deltaBpbAnchor !== null && deltaBpbAnchor > 0
                                        ? 'var(--err)'
                                        : 'var(--muted)',
                              }}
                            >
                              {deltaBpbAnchor !== null ? fmtSigned(deltaBpbAnchor, 3) : '—'}
                            </span>
                          )}
                        </div>
                      </td>
                      <td
                        className="num mono"
                        title={
                          [
                            scoreStep === undefined && bpbStd !== null ? `±${fmtNum(bpbStd, 4)}` : '',
                            ciText,
                          ].filter(Boolean).join(' · ') || undefined
                        }
                      >
                        <span>{fmtNum(bpbAtStep, 4)}</span>
                        {scoreStep === undefined && bpbStd !== null && (
                          <span style={{ fontSize: 11, color: 'var(--muted)', marginLeft: 4 }}>±{fmtNum(bpbStd, 3)}</span>
                        )}
                      </td>
                      <td className="num mono">{fmtPct(mqarAtStep, 1)}</td>
                      <td className="num mono">{fmtPct(inductionAtStep, 1)}</td>
                      <td className="num mono">{mds?.composite !== null && mds?.composite !== undefined ? fmtNum(mds.composite, 3) : '—'}</td>
                      <td className="num mono">{fmtCount(run.params_active)}</td>
                      <td className="num mono">{fmtBytes(run.kv_or_state_bytes_per_token)}</td>
                      <td className="num mono">{fmtPct(run.rel_flops_err, 2)}</td>
                      <td onClick={(e) => e.stopPropagation()}>
                        <button
                          type="button"
                          className={`btn btn-sm ${isPinned ? 'btn-primary' : ''}`}
                          disabled={!isPinned && pinned.length >= MAX_COMPARE}
                          title={!isPinned && pinned.length >= MAX_COMPARE ? (lang === 'zh' ? `最多固定 ${MAX_COMPARE} 个对比` : `Max ${MAX_COMPARE} pinned`) : undefined}
                          onClick={() => onPinPreset(run.preset)}
                        >
                          {isPinned ? (lang === 'zh' ? '✓ 已固定' : '✓ Pinned') : (lang === 'zh' ? '+ 对比' : '+ Pin')}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {sortedRows.length === 0 && (
              <div className="empty-state">
                {t(lang, 'noResults')}{' '}
                {(activeFamily !== 'all' || tableQuery.trim() || track !== 'all') && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => {
                      setTableQuery('');
                      handleTrackChange('all');
                      onResetFamily();
                    }}
                    style={{ marginLeft: 8 }}
                  >
                    {t(lang, 'resetFilter')}
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {subView === 'results' && (
        <div className="two-col">
          <div className="card">
            <div className="card-head">
              <div>
                <h2 className="card-title">{lang === 'zh' ? 'IsoFLOP 训练轨迹' : 'IsoFLOP Training Trajectories'}</h2>
                <p className="card-sub">{lang === 'zh' ? '悬停任意步数查看对照数值，点击曲线打开详情。' : 'Hover steps to inspect checkpoint values or click a trajectory.'}</p>
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                <TabList
                  ariaLabel={lang === 'zh' ? '曲线模式' : 'Curve mode'}
                  value={curveMode}
                  onChange={setCurveMode}
                  options={[
                    { id: 'all', label: t(lang, 'viewAll') },
                    { id: 'delta', label: t(lang, 'viewDelta') },
                    { id: 'vs_dense', label: t(lang, 'viewVsDense') },
                  ]}
                />
                {curveMode === 'vs_dense' && (
                  <select
                    aria-label={lang === 'zh' ? '选择对比候选' : 'Candidate vs Dense GQA'}
                    value={trajectoryCandidate?.preset ?? ''}
                    disabled={!trajectoryCandidate}
                    onChange={(e) => setComparePreset(e.target.value)}
                  >
                    {!trajectoryCandidate && <option value="">{t(lang, 'noResults')}</option>}
                    {pool
                      .filter((r) => r.preset !== 'dense_gqa')
                      .map((r) => (
                        <option key={r.preset} value={r.preset}>{r.preset}</option>
                      ))}
                  </select>
                )}
                <TabList
                  ariaLabel={lang === 'zh' ? '曲线指标' : 'Curve metric'}
                  value={curveMetric}
                  onChange={setCurveMetric}
                  options={[
                    { id: 'val_bpb', label: t(lang, 'valBpb') },
                    { id: 'mqar_acc', label: t(lang, 'mqarAcc') },
                  ]}
                />
              </div>
            </div>
            <LearningChart
              runs={chartRuns}
              baseline={baseline}
              metric={curveMetric}
              cursorStep={steps[steps.length - 1] ?? 1}
              colorMap={curveColorMap}
              focusedPreset={chartRuns.some((run) => run.preset === focusedPreset) ? focusedPreset : null}
              deltaMode={curveMode === 'delta'}
              lang={lang}
              onHoverPreset={setFocusedPreset}
              onSelectRun={(r) => onOpenDossier(r.preset)}
            />
            {curveMode !== 'vs_dense' && pool.length > 14 && (
              <p style={{ margin: '8px 0 0', fontSize: 12, color: 'var(--muted)' }}>
                {lang === 'zh'
                  ? `为保持曲线可读性，当前展示前 14 / ${pool.length} 个筛选结果；完整数据请见 T0-v2 受控对照矩阵。`
                  : `Showing top 14 of ${pool.length} filtered runs for readability; inspect T0-v2 Controlled Reference Matrix for the full table.`}
              </p>
            )}
          </div>

          <Constellation
            baseline={baseline}
            runs={pool}
            presets={presets}
            lang={lang}
            theme={theme}
            activeFamily={activeFamily}
            onSelectFamily={onSelectFamily}
            onPinPreset={onPinPreset}
            onSelectPreset={onOpenDossier}
          />
        </div>
      )}

      {subView === 'pareto' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <Constellation
            baseline={baseline}
            runs={pool}
            presets={presets}
            lang={lang}
            theme={theme}
            activeFamily={activeFamily}
            onSelectFamily={onSelectFamily}
            onPinPreset={onPinPreset}
            onSelectPreset={onOpenDossier}
          />
          <FamilyTradeoffChart
            runs={pool}
            presets={presets}
            optimizers={optimizers}
            lang={lang}
            theme={theme}
            onSelectRun={(r) => onOpenDossier(r.preset)}
          />
        </div>
      )}

      {subView === 'optimizers' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="card">
            <div className="card-head">
              <div>
                <h2 className="card-title">{t(lang, 'optimTitle')}</h2>
                <p className="card-sub">{t(lang, 'optimSub')}</p>
              </div>
              <EpistemicBadge kind="measured" lang={lang} />
            </div>
            <div className="table-wrap">
              <table className="ed-table">
                <thead>
                  <tr>
                    <th>{lang === 'zh' ? '优化器' : 'Optimizer'}</th>
                    <th>{t(lang, 'statusWord')}</th>
                    <th className="num">{t(lang, 'valBpb')}</th>
                    <th className="num">ΔBPB</th>
                    <th className="num">{lang === 'zh' ? '更新/权重 RMS' : 'Upd/Wt RMS'}</th>
                    <th className="num">{lang === 'zh' ? '有效秩' : 'Eff. Rank'}</th>
                    <th className="num">{lang === 'zh' ? '步算力开销' : 'Step FLOPs %'}</th>
                  </tr>
                </thead>
                <tbody>
                  {sortedOptimizers.map((opt) => {
                    const f = opt.fairness;
                    const optDisp = f
                      ? resolveFairnessDisplay({ admitted: Boolean(opt.admitted), fairness: f }, lang)
                      : null;
                    const badgeTone = optDisp?.vsAnchorTone ?? (opt.admitted ? 'ok' : 'warn');
                    return (
                      <tr key={opt.optimizer}>
                        <td className="mono" style={{ fontWeight: 600 }}>{opt.optimizer}</td>
                        <td>
                          <span className={`status-badge ${badgeTone}`} title={optDisp?.tooltip}>
                            {optDisp?.vsAnchorLabel ?? (opt.admitted ? t(lang, 'admittedLabel') : t(lang, 'checkLabel'))}
                          </span>
                        </td>
                        <td className="num mono">{fmtNum(opt.val_bpb, 4)}</td>
                        <td className="num mono">{opt.delta_val_bpb !== undefined ? fmtSigned(opt.delta_val_bpb, 4) : '—'}</td>
                        <td className="num mono">{fmtNum(opt.update_to_weight_rms, 4)}</td>
                        <td className="num mono">{fmtNum(opt.effective_rank, 1)}</td>
                        <td className="num mono">
                          {opt.optimizer_step_flops_overhead_pct !== undefined
                            ? fmtPct(opt.optimizer_step_flops_overhead_pct / 100, 2)
                            : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <div className="card-head">
              <div>
                <h2 className="card-title">{t(lang, 'parityHealthTitle')}</h2>
                <p className="card-sub">{t(lang, 'parityHealthSub')}</p>
              </div>
              <EpistemicBadge kind="measured" lang={lang} />
            </div>
            <div className="table-wrap">
              <table className="ed-table">
                <thead>
                  <tr>
                    <th>{t(lang, 'modelWord')}</th>
                    <th>{t(lang, 'statusWord')}</th>
                    <th className="num">{lang === 'zh' ? '最大绝对误差' : 'Max Abs Diff'}</th>
                    <th className="num">{lang === 'zh' ? '余弦相似度' : 'Cosine Sim'}</th>
                    <th className="num">{lang === 'zh' ? 'Top-1 翻转率' : 'Top-1 Flip Rate'}</th>
                  </tr>
                </thead>
                <tbody>
                  {parity.map((p) => {
                    const fp = p.chunk_vs_recurrent;
                    return (
                      <tr key={p.preset}>
                        <td className="mono">{p.preset}</td>
                        <td>
                          <span className={`status-badge ${fp?.passed ? 'ok' : fp?.skipped ? 'info' : 'err'}`}>
                            {fp?.passed ? t(lang, 'passLabel') : fp?.skipped ? t(lang, 'skippedLabel') : t(lang, 'driftLabel')}
                          </span>
                        </td>
                        <td className="num mono">{fp?.max_abs_diff !== undefined ? fmtNum(fp.max_abs_diff, 6) : '—'}</td>
                        <td className="num mono">{fp?.cosine_sim !== undefined ? fmtNum(fp.cosine_sim, 5) : '—'}</td>
                        <td className="num mono">{fp?.top1_flip_rate !== undefined ? fmtPct(fp.top1_flip_rate, 2) : '—'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {subView === 'core' && (
        <CoreBreakdownPanel runs={runs} presets={presets} lang={lang} theme={theme} defaultOpen />
      )}
    </section>
  );
};
