import React, { useMemo, useState } from 'react';
import type { IsoFlopRow, Lang, OptimizerRow, PresetRecord, Theme } from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import { FAMILY_ORDER, toneForFamily } from '../lib/palette';
import { COMPOSER_OPTIMIZERS } from '../lib/composerConfig';
import { fmtBytes, fmtNum, fmtPct, niceTicks, placeScatterLabels } from '../lib/math';
import { inferRunFamily } from '../lib/tracks';
import { TabList } from './TabList';

interface FamilyTradeoffChartProps {
  runs: IsoFlopRow[];
  presets: Map<string, PresetRecord>;
  optimizers: OptimizerRow[];
  lang: Lang;
  theme: Theme;
  onSelectRun?: (run: IsoFlopRow) => void;
}

type TradeoffMetric = 'val_bpb' | 'mqar_acc' | 'kv_bytes' | 'tokens_per_sec';
type OptYAxis = 'update_to_weight_rms' | 'effective_rank' | 'max_attn_logit';

function median(nums: number[]): number {
  if (!nums.length) return 0;
  const s = [...nums].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid]! : (s[mid - 1]! + s[mid]!) / 2;
}

export const FamilyTradeoffChart: React.FC<FamilyTradeoffChartProps> = ({
  runs,
  presets,
  optimizers,
  lang,
  theme,
  onSelectRun,
}) => {
  const [metric, setMetric] = useState<TradeoffMetric>('val_bpb');
  const [optY, setOptY] = useState<OptYAxis>('update_to_weight_rms');
  const [hoverFam, setHoverFam] = useState<string | null>(null);
  const [hoverOpt, setHoverOpt] = useState<string | null>(null);

  const familyStats = useMemo(() => {
    const groups = new Map<string, IsoFlopRow[]>();
    for (const r of runs) {
      const fam = inferRunFamily(r, presets);
      const arr = groups.get(fam) ?? [];
      arr.push(r);
      groups.set(fam, arr);
    }
    const order = FAMILY_ORDER.filter((f) => groups.has(f));
    const extras = Array.from(groups.keys()).filter((f) => !(FAMILY_ORDER as readonly string[]).includes(f));
    return [...order, ...extras].map((fam) => {
      const rows = groups.get(fam)!;
      const valFor = (r: IsoFlopRow) =>
        metric === 'val_bpb'
          ? r.val_bpb
          : metric === 'mqar_acc'
            ? r.mqar_acc
            : metric === 'kv_bytes'
              ? r.kv_or_state_bytes_per_token
              : r.tokens_per_sec;
      const lowerIsBetter = metric === 'val_bpb' || metric === 'kv_bytes';
      const vals = rows.map(valFor).filter(Number.isFinite);
      const bestRow = [...rows].sort((a, b) => (lowerIsBetter ? valFor(a) - valFor(b) : valFor(b) - valFor(a)))[0]!;
      return {
        family: fam,
        count: rows.length,
        bestRow,
        bestVal: valFor(bestRow),
        medVal: median(vals),
        minVal: vals.length ? Math.min(...vals) : 0,
        maxVal: vals.length ? Math.max(...vals) : 0,
      };
    });
  }, [runs, presets, metric]);

  const famDomain = useMemo<[number, number]>(() => {
    const vals = familyStats.flatMap((s) => [s.minVal, s.maxVal]).filter(Number.isFinite);
    if (!vals.length) return [0, 1];
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    if (metric === 'mqar_acc') return [0, Math.max(0.1, hi)];
    if (metric === 'kv_bytes' || metric === 'tokens_per_sec') return [0, Math.max(1, hi * 1.08)];
    const pad = Math.max(0.02, (hi - lo) * 0.14);
    return [Math.max(0, lo - pad), hi + pad];
  }, [familyStats, metric]);

  const fw = 610;
  const fRowH = 26;
  const fpad = { l: 206, r: 92, t: 18, b: 30 };
  const fh = Math.max(170, fpad.t + fpad.b + familyStats.length * fRowH);
  const fMapX = (v: number) => {
    const [lo, hi] = famDomain;
    return fpad.l + ((v - lo) / Math.max(1e-6, hi - lo)) * (fw - fpad.l - fpad.r);
  };
  const famSpan = Math.max(0, famDomain[1] - famDomain[0]);
  const fmtFamVal = (v: number) => {
    if (metric === 'val_bpb') {
      const decimals = famSpan < 0.02 || (v !== 0 && Math.abs(v) < 0.005) ? 4 : 3;
      return fmtNum(v, decimals);
    }
    if (metric === 'mqar_acc') return fmtPct(v, 1);
    if (metric === 'kv_bytes') return fmtBytes(v);
    if (v === 0) return '0';
    if (Math.abs(v) < 500) return `${Math.round(v)}/s`;
    return `${(v / 1000).toFixed(1)}k/s`;
  };
  const famTicks = useMemo(() => {
    const raw = niceTicks(famDomain[0], famDomain[1], 4).filter((v) => v >= famDomain[0] && v <= famDomain[1]);
    const out: number[] = [];
    for (const v of raw) {
      if (out.every((prev) => Math.abs(fMapX(v) - fMapX(prev)) >= 56)) out.push(v);
    }
    return out.length >= 2 ? out : [famDomain[0], (famDomain[0] + famDomain[1]) / 2, famDomain[1]];
  }, [famDomain]);

  // Optimizer Scatter coords
  const validOpts = useMemo(
    () => optimizers.filter((o) => Number.isFinite(o.val_bpb) && Number.isFinite(o[optY])),
    [optimizers, optY],
  );
  const ow = 540;
  const oh = 286;
  const opad = { l: 76, r: 22, t: 20, b: 42 };
  const oxVals = validOpts.map((o) => o.val_bpb);
  const oyVals = validOpts.map((o) => Number(o[optY] ?? 0));
  const oxMin = oxVals.length ? Math.min(...oxVals) - Math.max(0.01, (Math.max(...oxVals) - Math.min(...oxVals)) * 0.14) : 0;
  const oxMax = oxVals.length ? Math.max(...oxVals) + Math.max(0.01, (Math.max(...oxVals) - Math.min(...oxVals)) * 0.14) : 1;

  const allNonNegY = oyVals.length > 0 && oyVals.every((v) => v >= 0);
  const posOyVals = oyVals.filter((v) => v > 0);
  const medPosY = posOyVals.length ? median(posOyVals) : 0;
  const maxPosY = posOyVals.length ? Math.max(...posOyVals) : 0;
  const useLogY = posOyVals.length === oyVals.length && oyVals.length > 1 && maxPosY / Math.max(1e-9, medPosY) > 4;

  const oyRawMin = oyVals.length ? Math.min(...oyVals) : 0;
  const oyRawMax = oyVals.length ? Math.max(...oyVals) : 1;
  const oySpan = Math.max(1e-4, oyRawMax - oyRawMin);
  const oyMin = useLogY
    ? Math.max(1e-6, Math.min(...posOyVals) * 0.78)
    : allNonNegY
      ? Math.max(0, oyRawMin - oySpan * 0.14)
      : oyRawMin - oySpan * 0.14;
  const oyMax = useLogY
    ? Math.max(...posOyVals) * 1.28
    : oyRawMax + oySpan * 0.16;

  const oMapX = (v: number) => opad.l + ((v - oxMin) / Math.max(1e-6, oxMax - oxMin)) * (ow - opad.l - opad.r);
  const oMapY = (v: number) => {
    if (useLogY) {
      const lv = Math.log10(Math.max(oyMin, v));
      const lMin = Math.log10(oyMin);
      const lMax = Math.log10(oyMax);
      return oh - opad.b - ((lv - lMin) / Math.max(1e-6, lMax - lMin)) * (oh - opad.t - opad.b);
    }
    return oh - opad.b - ((v - oyMin) / Math.max(1e-6, oyMax - oyMin)) * (oh - opad.t - opad.b);
  };

  const optXTicks = useMemo(() => {
    const raw = niceTicks(oxMin, oxMax, 4).filter((v) => v >= oxMin && v <= oxMax);
    const out: number[] = [];
    for (const v of raw) {
      if (out.every((prev) => Math.abs(oMapX(v) - oMapX(prev)) >= 52)) out.push(v);
    }
    return out.length >= 2 ? out : [oxMin, (oxMin + oxMax) / 2, oxMax];
  }, [oxMin, oxMax]);

  const optYTicks = useMemo(() => {
    if (useLogY) {
      const candidates = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500];
      const inRange = candidates.filter((v) => v >= oyMin * 0.95 && v <= oyMax * 1.05);
      if (inRange.length >= 2) return inRange.slice(0, 6);
    }
    const raw = niceTicks(oyMin, oyMax, 4).filter((v) => v >= oyMin && v <= oyMax);
    const out: number[] = [];
    for (const v of raw) {
      if (out.every((prev) => Math.abs(oMapY(v) - oMapY(prev)) >= 26)) out.push(v);
    }
    return out.length >= 2 ? out : [oyMin, (oyMin + oyMax) / 2, oyMax];
  }, [useLogY, oyMin, oyMax]);

  const optPlacedLabels = useMemo(() => {
    if (!validOpts.length) return new Map();
    const bestBpbOpt = [...validOpts].sort((a, b) => a.val_bpb - b.val_bpb)[0]?.optimizer;
    const maxYOpt = [...validOpts].sort((a, b) => Number(b[optY] ?? 0) - Number(a[optY] ?? 0))[0]?.optimizer;
    const landmarks = new Set(['adamw', 'muon', 'pion', 'muonh', bestBpbOpt, maxYOpt].filter(Boolean));
    const allPts = validOpts.map((op) => {
      const isLandmark = landmarks.has(op.optimizer);
      const pri =
        (op.optimizer === 'adamw' ? 1000 : 0) +
        (op.optimizer === bestBpbOpt ? 950 : 0) +
        (op.optimizer === maxYOpt ? 900 : 0) +
        (op.optimizer === 'pion' || op.optimizer === 'muon' || op.optimizer === 'muonh' ? 800 : 0) +
        (isLandmark ? 100 : -1_000_000) -
        op.val_bpb;
      return {
        id: op.optimizer,
        px: oMapX(op.val_bpb),
        py: oMapY(Number(op[optY] ?? 0)),
        r: 7,
        label: op.optimizer,
        priority: pri,
      };
    });
    const placed = placeScatterLabels(allPts, { minX: opad.l + 2, maxX: ow - opad.r - 2, minY: opad.t + 2, maxY: oh - opad.b - 2 });
    const filtered = new Map<string, ReturnType<typeof placed.get> extends infer V ? NonNullable<V> : never>();
    for (const [id, box] of placed.entries()) {
      if (landmarks.has(id) || validOpts.length <= 12) {
        filtered.set(id, box);
      }
    }
    return filtered;
  }, [validOpts, optY, oxMin, oxMax, oyMin, oyMax, useLogY]);

  const optYAxisTitle =
    (optY === 'update_to_weight_rms' ? 'Upd/W RMS' : optY === 'effective_rank' ? 'Eff. Rank' : 'Max Logit') +
    (useLogY ? ' (log)' : '');

  const hoveredFamStat = hoverFam ? familyStats.find((s) => s.family === hoverFam) : null;
  const hoveredOptRow = hoverOpt ? validOpts.find((o) => o.optimizer === hoverOpt) : null;
  const famTipLeft = hoveredFamStat ? fMapX(hoveredFamStat.bestVal) > fw * 0.55 : false;
  const optTipLeft = hoveredOptRow ? oMapX(hoveredOptRow.val_bpb) > ow * 0.55 : false;

  return (
    <div className="two-col">
      {/* Family Trade-off Comparison Chart */}
      <div className="card">
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 10 }}>
          <div>
            <h2 className="card-title">
              {lang === 'zh' ? '家族性能权衡对比' : 'Family Trade-off Comparison'} ({familyStats.length})
            </h2>
            <p className="card-sub">
              {lang === 'zh' ? '横线为家族区间，实心点为家族最优，空心环为中位数' : 'Whisker shows spread · solid dot = family best · ring = median'}
            </p>
          </div>
          <TabList
            ariaLabel={lang === 'zh' ? '家族对比指标' : 'Family tradeoff metric'}
            variant="segmented"
            value={metric}
            onChange={setMetric}
            options={[
              { id: 'val_bpb', label: t(lang, 'valBpb') },
              { id: 'mqar_acc', label: 'MQAR' },
              { id: 'kv_bytes', label: 'KV/State' },
              { id: 'tokens_per_sec', label: 'tok/s' },
            ]}
          />
        </div>

        <div className="plot-shell">
          {familyStats.length === 0 ? (
            <div className="empty-state">{t(lang, 'noResults')}</div>
          ) : (
          <svg
            viewBox={`0 0 ${fw} ${fh}`}
            style={{ width: '100%', height: 'auto', display: 'block' }}
            role="group"
            aria-label={lang === 'zh' ? '10 家族性能权衡图' : '10-family tradeoff chart'}
            onMouseLeave={() => setHoverFam(null)}
          >
            {familyStats.map((st, idx) => {
              const y = fpad.t + idx * fRowH + 10;
              const tone = toneForFamily(st.family, theme);
              const x1 = fMapX(st.minVal);
              const x2 = fMapX(st.maxVal);
              const xBest = fMapX(st.bestVal);
              const xMed = fMapX(st.medVal);
              const dim = hoverFam !== null && hoverFam !== st.family;
              return (
                <g
                  key={st.family}
                  opacity={dim ? 0.3 : 1}
                  tabIndex={0}
                  role="button"
                  aria-label={`${familyLabel(st.family, lang)} (${st.count}): ${fmtFamVal(st.bestVal)} (${st.bestRow.preset})`}
                  style={{ cursor: 'pointer', transition: 'opacity 140ms ease' }}
                  onFocus={() => setHoverFam(st.family)}
                  onBlur={() => setHoverFam(null)}
                  onMouseEnter={() => setHoverFam(st.family)}
                  onClick={() => onSelectRun?.(st.bestRow)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      onSelectRun?.(st.bestRow);
                    }
                  }}
                >
                  <circle cx={fpad.l - 12} cy={y} r={3} fill={tone} />
                  <text x={fpad.l - 20} y={y + 4} textAnchor="end" fontSize={11.5} fontWeight={600} fill="var(--ink-strong)">
                    {familyLabel(st.family, lang)} ({st.count})
                  </text>
                  <line x1={fpad.l} y1={y} x2={fw - fpad.r} y2={y} stroke="var(--line)" strokeDasharray="2 3" opacity={0.55} />
                  <line x1={x1} y1={y} x2={x2} y2={y} stroke={tone} strokeOpacity={0.55} strokeWidth={3} strokeLinecap="round" />
                  <circle cx={xMed} cy={y} r={4.2} fill="var(--surface)" stroke={tone} strokeWidth={1.8} />
                  <circle cx={xBest} cy={y} r={5.4} fill={tone} stroke="var(--surface)" strokeWidth={1.2} />
                  <text x={fw - 6} y={y + 4} textAnchor="end" fontSize={11} className="mono" fill="var(--ink-soft)">
                    {fmtFamVal(st.bestVal)}
                  </text>
                </g>
              );
            })}
            <line x1={fpad.l} y1={fh - fpad.b + 4} x2={fw - fpad.r} y2={fh - fpad.b + 4} stroke="var(--line-strong)" />
            {famTicks.map((tv, i) => (
              <text
                key={`ft-${i}`}
                x={fMapX(tv)}
                y={fh - 8}
                textAnchor="middle"
                fontSize={10.5}
                className="mono"
                fill="var(--muted)"
              >
                {fmtFamVal(tv)}
              </text>
            ))}
          </svg>
          )}

          {hoveredFamStat && (
            <div className="plot-tooltip" style={famTipLeft ? { left: 14, right: 'auto' } : undefined}>
              <div style={{ fontWeight: 600, color: 'var(--ink-strong)' }}>
                {familyLabel(hoveredFamStat.family, lang)} ({hoveredFamStat.count})
              </div>
              <div className="plot-tooltip-row">
                <span>{lang === 'zh' ? '最优代表' : 'Best preset'}</span>
                <strong className="mono">{hoveredFamStat.bestRow.preset}</strong>
              </div>
              <div className="plot-tooltip-row">
                <span>{lang === 'zh' ? '最优 / 中位' : 'Best / Median'}</span>
                <strong className="mono">{fmtFamVal(hoveredFamStat.bestVal)} / {fmtFamVal(hoveredFamStat.medVal)}</strong>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Optimizer Geometry Scatter Chart */}
      <div className="card">
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 10 }}>
          <div>
            <h2 className="card-title">
              {lang === 'zh' ? '优化器几何散点图' : 'Optimizer Geometry Scatter'} ({validOpts.length}/{COMPOSER_OPTIMIZERS.length})
            </h2>
            <p className="card-sub">
              {lang === 'zh' ? '同构 Dense GQA 下验证 BPB 与几何指标关系' : 'Val BPB vs update geometry under matched Dense GQA'}
            </p>
          </div>
          <TabList
            ariaLabel={lang === 'zh' ? '优化器散点 Y 轴' : 'Optimizer scatter Y axis'}
            variant="segmented"
            value={optY}
            onChange={setOptY}
            options={[
              { id: 'update_to_weight_rms', label: 'Upd/W RMS' },
              { id: 'effective_rank', label: 'Eff Rank' },
              { id: 'max_attn_logit', label: 'Max Logit' },
            ]}
          />
        </div>

        <div className="plot-shell">
          {validOpts.length === 0 ? (
            <div className="empty-state">{t(lang, 'noResults')}</div>
          ) : (
          <svg
            viewBox={`0 0 ${ow} ${oh}`}
            style={{ width: '100%', height: 'auto', display: 'block' }}
            role="group"
            aria-label={lang === 'zh' ? '优化器几何散点图' : 'Optimizer geometry scatter chart'}
            onMouseLeave={() => setHoverOpt(null)}
          >
            <line x1={opad.l} y1={oh - opad.b} x2={ow - opad.r} y2={oh - opad.b} stroke="var(--line-strong)" />
            <line x1={opad.l} y1={opad.t} x2={opad.l} y2={oh - opad.b} stroke="var(--line-strong)" />
            {optXTicks.map((xv, idx) => {
              const gx = oMapX(xv);
              return (
                <g key={`ox-${idx}`}>
                  <line x1={gx} y1={opad.t} x2={gx} y2={oh - opad.b} stroke="var(--line)" strokeDasharray="3 4" opacity={0.7} />
                  <text x={gx} y={oh - opad.b + 14} textAnchor="middle" fontSize={10.5} fill="var(--muted)" className="mono">
                    {fmtNum(xv, oxMax - oxMin < 0.05 ? 3 : 2)}
                  </text>
                </g>
              );
            })}
            {optYTicks.map((tv, idx) => {
              const gy = oMapY(tv);
              const fmtY =
                optY === 'update_to_weight_rms'
                  ? (tv > 0 && tv < 0.005 ? tv.toFixed(4) : tv < 0.02 ? tv.toFixed(3) : fmtNum(tv, 2))
                  : fmtNum(tv, 1);
              return (
                <g key={`oy-${idx}`}>
                  <line x1={opad.l} y1={gy} x2={ow - opad.r} y2={gy} stroke="var(--line)" strokeDasharray="3 4" opacity={0.7} />
                  <text x={opad.l - 6} y={gy + 3.5} textAnchor="end" fontSize={10.5} fill="var(--muted)" className="mono">
                    {fmtY}
                  </text>
                </g>
              );
            })}
            <text
              transform={`translate(15 ${(opad.t + oh - opad.b) / 2}) rotate(-90)`}
              textAnchor="middle"
              fontSize={11}
              fill="var(--muted)"
            >
              {optYAxisTitle}
            </text>
            <text x={(opad.l + ow - opad.r) / 2} y={oh - 8} textAnchor="middle" fontSize={11} fill="var(--muted)">
              {t(lang, 'constellationX')}
            </text>

            {validOpts.map((op) => {
              const cx = oMapX(op.val_bpb);
              const cy = oMapY(Number(op[optY] ?? 0));
              const isMuon =
                op.optimizer.includes('muon') ||
                op.optimizer.includes('pion') ||
                op.optimizer.includes('dion') ||
                op.optimizer.includes('sso') ||
                op.optimizer.includes('hyperball') ||
                op.optimizer.includes('anvil') ||
                op.optimizer.includes('scion') ||
                op.optimizer.includes('echelon') ||
                op.optimizer.includes('psgd') ||
                op.optimizer.includes('shampoo') ||
                op.optimizer.includes('polar');
              const fill = isMuon ? 'var(--purple)' : 'var(--blue)';
              const isHov = hoverOpt === op.optimizer;
              const dim = hoverOpt !== null && !isHov;
              return (
                <g
                  key={op.optimizer}
                  aria-label={`${op.optimizer}: BPB ${fmtNum(op.val_bpb, 3)}`}
                  opacity={dim ? 0.28 : 1}
                  tabIndex={0}
                  onFocus={() => setHoverOpt(op.optimizer)}
                  onBlur={() => setHoverOpt(null)}
                  onMouseEnter={() => setHoverOpt(op.optimizer)}
                >
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isHov ? 7 : 5}
                    fill={fill}
                    stroke="var(--surface)"
                    strokeWidth={1.5}
                  />
                </g>
              );
            })}
            {validOpts.map((op) => {
              const isHov = hoverOpt === op.optimizer;
              const placed = optPlacedLabels.get(op.optimizer);
              if (!isHov && !placed) return null;
              const cx = oMapX(op.val_bpb);
              const cy = oMapY(Number(op[optY] ?? 0));
              const dim = hoverOpt !== null && !isHov;
              const anchorRight = cx > ow - 96;
              const anchorLeft = cx < opad.l + 48;
              const labelAnchor = placed?.anchor ?? (anchorRight ? 'end' : anchorLeft ? 'start' : 'middle');
              const labelX = placed?.x ?? cx;
              const labelY = placed?.y ?? (cy < opad.t + 16 ? cy + 16 : cy - 9);
              return (
                <text
                  key={`opt-lbl-${op.optimizer}`}
                  x={labelX}
                  y={labelY}
                  textAnchor={labelAnchor}
                  fontSize={10.5}
                  fontWeight={600}
                  fill="var(--ink-strong)"
                  opacity={dim ? 0.28 : 0.96}
                  className="mono"
                  style={{ pointerEvents: 'none' }}
                  paintOrder="stroke"
                  stroke="var(--surface)"
                  strokeWidth={3.5}
                  strokeLinejoin="round"
                >
                  {op.optimizer}
                </text>
              );
            })}
          </svg>
          )}

          {hoveredOptRow && (
            <div className="plot-tooltip" style={optTipLeft ? { left: 14, right: 'auto' } : undefined}>
              <div className="mono" style={{ fontWeight: 600, color: 'var(--ink-strong)' }}>{hoveredOptRow.optimizer}</div>
              <div className="plot-tooltip-row"><span>{t(lang, 'valBpb')}</span><strong className="mono">{fmtNum(hoveredOptRow.val_bpb, 3)}</strong></div>
              <div className="plot-tooltip-row"><span>{t(lang, 'mqarAcc')}</span><strong className="mono">{fmtPct(hoveredOptRow.mqar_acc, 1)}</strong></div>
              <div className="plot-tooltip-row"><span>{lang === 'zh' ? '更新/权重 RMS' : 'Upd/W RMS'}</span><strong className="mono">{fmtNum(hoveredOptRow.update_to_weight_rms, 4)}</strong></div>
              <div className="plot-tooltip-row"><span>{lang === 'zh' ? '有效秩' : 'Eff Rank'}</span><strong className="mono">{fmtNum(hoveredOptRow.effective_rank, 1)}</strong></div>
            </div>
          )}
        </div>
        <div className="constellation-legend" style={{ marginTop: 4 }}>
          <span className="legend-dot"><i style={{ background: 'var(--purple)' }} /> {lang === 'zh' ? '矩阵正交 / 二阶预处理类' : 'Matrix-Orthogonal / Preconditioned'}</span>
          <span className="legend-dot"><i style={{ background: 'var(--blue)' }} /> {lang === 'zh' ? '自适应一阶类' : 'Adaptive First-Order'}</span>
        </div>
      </div>
    </div>
  );
};
