import { useElementWidth } from '../lib/useElementWidth';
import React, { useCallback, useId, useMemo, useState } from 'react';
import type { IsoFlopRow, Lang } from '../lib/types';
import {
  deltaVsBaselineAtStep,
  fmtNum,
  fmtPct,
  fmtSigned,
  metricValueAtStep,
  niceTicks,
  type CurveMetric,
} from '../lib/math';

interface LearningChartProps {
  runs: IsoFlopRow[];
  baseline?: IsoFlopRow;
  metric: CurveMetric;
  cursorStep: number;
  colorMap: Map<string, string>;
  focusedPreset: string | null;
  allRange?: boolean;
  deltaMode?: boolean;
  gapFill?: boolean;
  height?: number;
  lang: Lang;
  onHoverPreset?: (preset: string | null) => void;
  onSelectRun?: (run: IsoFlopRow) => void;
}

export const LearningChart: React.FC<LearningChartProps> = ({
  runs,
  baseline,
  metric,
  cursorStep,
  colorMap,
  focusedPreset,
  allRange = true,
  deltaMode = false,
  gapFill = false,
  height = 330,
  lang,
  onHoverPreset,
  onSelectRun,
}) => {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const [wrapRef, width] = useElementWidth<HTMLDivElement>(740);
  const [hoverStep, setHoverStep] = useState<number | null>(null);
  const [legendExpanded, setLegendExpanded] = useState(false);



  const steps = useMemo(() => {
    const set = new Set<number>();
    for (const r of runs) {
      for (const p of r.learning_curve ?? []) set.add(p.step);
    }
    const sorted = Array.from(set).sort((a, b) => a - b);
    return sorted.length ? sorted : [1];
  }, [runs]);

  const minStep = (allRange || steps.length < 3 ? steps[0] : steps[Math.min(1, steps.length - 1)]) ?? 1;
  const maxStep = Math.max(minStep + 1, steps[steps.length - 1] ?? 1);

  const getValue = useCallback(
    (row: IsoFlopRow, step: number): number =>
      deltaMode
        ? deltaVsBaselineAtStep(row, baseline, metric, step)
        : metricValueAtStep(row, metric, step),
    [baseline, deltaMode, metric],
  );

  const [yMin, yMax] = useMemo<[number, number]>(() => {
    const vals: number[] = [];
    for (const r of runs) {
      for (const p of r.learning_curve ?? []) {
        if (p.step >= minStep && p.step <= maxStep) {
          const v = getValue(r, p.step);
          if (Number.isFinite(v)) vals.push(v);
        }
      }
    }
    if (deltaMode) vals.push(0);
    if (!vals.length) return [0, 1];
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    const pad = Math.max(deltaMode ? 0.01 : 0.02, (hi - lo) * 0.12);
    if ((metric === 'mqar_acc' || metric === 'induction_acc') && !deltaMode) {
      return [Math.max(0, lo - pad * 0.5), Math.min(1.05, hi + pad)];
    }
    return [lo - pad, hi + pad];
  }, [runs, baseline, getValue, metric, minStep, maxStep, deltaMode]);

  const narrow = width < 520;
  const H = narrow ? Math.max(250, height - 50) : height;
  const pad = { l: narrow ? 62 : 72, r: narrow ? 16 : 24, t: 18, b: 44 };
  const mapX = (s: number) =>
    pad.l + ((s - minStep) / Math.max(1, maxStep - minStep)) * (width - pad.l - pad.r);
  const mapY = (v: number) =>
    H - pad.b - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * (H - pad.t - pad.b);

  const yTicks = useMemo(() => niceTicks(yMin, yMax, 5), [yMin, yMax]);
  const yAxisLabel = useMemo(() => {
    const base =
      metric === 'val_bpb'
        ? 'Val BPB'
        : metric === 'val_loss'
          ? 'Val Loss'
          : metric === 'mqar_acc'
            ? 'MQAR'
            : 'Induction';
    return deltaMode ? `Δ ${base}` : base;
  }, [metric, deltaMode]);

  const fmtTick = (v: number) => {
    if (deltaMode) {
      if (metric === 'mqar_acc' || metric === 'induction_acc') {
        return `${v >= 0 ? '+' : ''}${(v * 100).toFixed(0)}pp`;
      }
      return fmtSigned(v, v !== 0 && Math.abs(v) < 0.005 ? 4 : 3);
    }
    return metric === 'mqar_acc' || metric === 'induction_acc' ? fmtPct(v, 0) : fmtNum(v, 3);
  };

  const snapStep = useMemo(() => {
    if (hoverStep === null) return null;
    const valid = steps.filter((s) => s <= cursorStep && s >= minStep);
    if (!valid.length) return null;
    return valid.reduce((a, b) => (Math.abs(b - hoverStep) < Math.abs(a - hoverStep) ? b : a), valid[0] ?? 1);
  }, [hoverStep, steps, cursorStep, minStep]);

  const gapPath = useMemo(() => {
    if (!gapFill || !baseline || deltaMode) return '';
    const candidate = runs.find((r) => r.preset !== baseline.preset);
    if (!candidate) return '';
    const candPts = (candidate.learning_curve ?? []).filter((p) => p.step >= minStep && p.step <= cursorStep);
    const baseAt = new Map((baseline.learning_curve ?? []).map((p) => [p.step, p]));
    const shared = candPts.filter((p) => baseAt.has(p.step));
    if (shared.length < 2) return '';
    const fwd = shared.map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p.step).toFixed(1)} ${mapY(p[metric]).toFixed(1)}`).join(' ');
    const rev = [...shared].reverse().map((p) => `L ${mapX(p.step).toFixed(1)} ${mapY(baseAt.get(p.step)![metric]).toFixed(1)}`).join(' ');
    return `${fwd} ${rev} Z`;
  }, [gapFill, baseline, runs, deltaMode, minStep, cursorStep, metric, width, H, yMin, yMax]);

  const tipRows = useMemo(() => {
    if (snapStep === null) return [];
    const items = runs.map((r) => ({
      run: r,
      val: getValue(r, snapStep),
      color: r.preset === 'dense_gqa' ? 'var(--ink-soft)' : colorMap.get(r.preset) ?? 'var(--blue)',
    }));
    const lowerIsBetter = metric === 'val_bpb' || metric === 'val_loss';
    items.sort((a, b) => (lowerIsBetter ? a.val - b.val : b.val - a.val));
    if (focusedPreset) {
      return items.filter((it) => it.run.preset === focusedPreset || it.run.preset === 'dense_gqa');
    }
    return items.slice(0, 5);
  }, [snapStep, runs, baseline, getValue, focusedPreset, metric, deltaMode, colorMap]);

  const visibleSteps = useMemo(() => {
    if (steps.length <= 8) return steps;
    const stride = Math.ceil(steps.length / 8);
    return steps.filter((s, idx) => idx === 0 || idx === steps.length - 1 || s === cursorStep || idx % stride === 0);
  }, [steps, cursorStep]);

  const handlePointerX = (clientX: number, rect: DOMRect) => {
    const plotW = width - pad.l - pad.r;
    if (plotW <= 10) return;
    const sx = ((clientX - rect.left) / Math.max(1, rect.width)) * width;
    const stepEst = minStep + ((sx - pad.l) / plotW) * (maxStep - minStep);
    const clamped = Math.max(minStep, Math.min(maxStep, stepEst));
    const valid = steps.filter((s) => s <= cursorStep && s >= minStep);
    if (!valid.length) return;
    const snapped = valid.reduce((a, b) => (Math.abs(b - clamped) < Math.abs(a - clamped) ? b : a), valid[0]!);
    setHoverStep((prev) => (prev === snapped ? prev : snapped));
  };

  return (
    <div className="plot-shell" ref={wrapRef}>
      <svg
        viewBox={`0 0 ${width} ${H}`}
        style={{ width: '100%', height: 'auto', display: 'block', touchAction: 'pan-y' }}
        role="group"
        aria-label={deltaMode ? (lang === 'zh' ? '相对 Dense GQA 差值' : 'Delta vs Dense GQA') : (lang === 'zh' ? `${metric} 学习曲线` : `Learning curve for ${metric}`)}
        onMouseMove={(e) => handlePointerX(e.clientX, e.currentTarget.getBoundingClientRect())}
        onTouchMove={(e) => {
          const touch = e.touches[0];
          if (touch) handlePointerX(touch.clientX, e.currentTarget.getBoundingClientRect());
        }}
        onTouchEnd={() => setHoverStep(null)}
        onMouseLeave={() => setHoverStep(null)}
      >
        <defs>
          <clipPath id={`${uid}-clip`}>
            <rect x={pad.l - 4} y={pad.t - 6} width={Math.max(10, width - pad.l - pad.r + 8)} height={Math.max(10, H - pad.t - pad.b + 12)} />
          </clipPath>
        </defs>

        {yTicks.map((v) => {
          const y = mapY(v);
          return (
            <g key={v}>
              <line x1={pad.l} y1={y} x2={width - pad.r} y2={y} stroke="var(--line)" strokeDasharray="3 4" />
              <text x={pad.l - 8} y={y + 4} textAnchor="end" fontSize={narrow ? 10.5 : 11.5} className="mono" fill="var(--muted)">
                {fmtTick(v)}
              </text>
            </g>
          );
        })}

        <text
          transform={`translate(12 ${(pad.t + H - pad.b) / 2}) rotate(-90)`}
          textAnchor="middle"
          fontSize={11}
          fill="var(--muted)"
        >
          {yAxisLabel}
        </text>

        {visibleSteps.map((s) => (
          <text
            key={s}
            x={mapX(s)}
            y={H - pad.b + 15}
            textAnchor="middle"
            fontSize={narrow ? 10 : 11}
            className="mono"
            fill={s === cursorStep ? 'var(--ink-strong)' : 'var(--muted)'}
            fontWeight={s === cursorStep ? 600 : 400}
          >
            {s}
          </text>
        ))}

        <text x={(pad.l + width - pad.r) / 2} y={H - 6} textAnchor="middle" fontSize={11} fill="var(--muted)">
          {lang === 'zh' ? '训练步数 (Step)' : 'Training Step'}
        </text>

        <g clipPath={`url(#${uid}-clip)`}>
          {deltaMode && yMin <= 0 && yMax >= 0 && (
            <line x1={pad.l} y1={mapY(0)} x2={width - pad.r} y2={mapY(0)} stroke="var(--line-strong)" strokeDasharray="5 5" />
          )}

          {gapPath && (
            <path
              d={gapPath}
              fill={colorMap.get(runs.find((r) => r.preset !== baseline?.preset)?.preset ?? '') ?? 'var(--blue)'}
              opacity={0.16}
            />
          )}

          {cursorStep < maxStep && (
            <line
              x1={mapX(cursorStep)}
              y1={pad.t}
              x2={mapX(cursorStep)}
              y2={H - pad.b}
              stroke="var(--purple)"
              strokeDasharray="4 3"
              opacity={0.7}
            />
          )}

          {snapStep !== null && (
            <line
              x1={mapX(snapStep)}
              y1={pad.t}
              x2={mapX(snapStep)}
              y2={H - pad.b}
              stroke="var(--ink-soft)"
              strokeDasharray="2 4"
              opacity={0.65}
            />
          )}

          {runs.map((row) => {
            const isBase = row.preset === 'dense_gqa';
            const isFocused = focusedPreset === row.preset;
            const dim = focusedPreset !== null && !isFocused && !isBase;
            const stroke = isBase ? 'var(--ink-soft)' : colorMap.get(row.preset) ?? 'var(--blue)';
            const pts = (row.learning_curve ?? []).filter((p) => p.step >= minStep && p.step <= cursorStep);
            if (!pts.length) return null;
            const d = pts
              .map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p.step).toFixed(1)} ${mapY(getValue(row, p.step)).toFixed(1)}`)
              .join(' ');
            const lastPt = pts[pts.length - 1];
            return (
              <g
                key={row.preset}
                opacity={dim ? 0.16 : 1}
                style={{ transition: 'opacity 140ms ease', cursor: 'pointer' }}
                onMouseEnter={() => onHoverPreset?.(row.preset)}
                onMouseLeave={() => onHoverPreset?.(null)}
                onClick={() => onSelectRun?.(row)}
              >
                <path
                  d={d}
                  fill="none"
                  stroke="transparent"
                  strokeWidth={12}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
                <path
                  d={d}
                  fill="none"
                  stroke={stroke}
                  strokeWidth={isFocused ? 2.8 : isBase ? 2.1 : 1.85}
                  strokeDasharray={isBase ? '5 4' : undefined}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
                {lastPt && (
                  <circle
                    cx={mapX(lastPt.step)}
                    cy={mapY(getValue(row, lastPt.step))}
                    r={isFocused || isBase ? 4.3 : 3}
                    fill={stroke}
                  />
                )}
              </g>
            );
          })}
        </g>
      </svg>

      {snapStep !== null && tipRows.length > 0 && (
        <div
          className="plot-tooltip"
          style={mapX(snapStep) > width * 0.55 ? { left: 14, right: 'auto' } : undefined}
        >
          <div style={{ fontWeight: 600, color: 'var(--ink-strong)', marginBottom: 4 }}>
            {lang === 'zh' ? '检查点' : 'Step'} {snapStep}
          </div>
          {tipRows.map((it) => (
            <div key={it.run.preset} className="plot-tooltip-row">
              <span style={{ color: it.color, fontWeight: 600 }}>● {it.run.preset}</span>
              <strong className="mono">{fmtTick(it.val)}</strong>
            </div>
          ))}
          {!focusedPreset && runs.length > tipRows.length && (
            <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 3 }}>
              +{runs.length - tipRows.length} {lang === 'zh' ? '条曲线' : 'more'}
            </div>
          )}
        </div>
      )}

      <div className="constellation-legend" style={{ marginTop: 8, gap: '4px 8px' }}>
        {(legendExpanded ? runs : runs.slice(0, 10)).map((row) => {
          const isBase = row.preset === 'dense_gqa';
          const col = isBase ? 'var(--ink-soft)' : colorMap.get(row.preset) ?? 'var(--blue)';
          const isFocused = focusedPreset === row.preset;
          return (
            <button
              key={row.preset}
              type="button"
              className="legend-dot mono"
              style={{ fontSize: 11.5 }}
              aria-pressed={isFocused}
              onMouseEnter={() => onHoverPreset?.(row.preset)}
              onMouseLeave={() => onHoverPreset?.(null)}
              onClick={() => onSelectRun?.(row)}
            >
              <i style={{ background: col }} />
              <span>{row.preset}{isBase ? (lang === 'zh' ? ' (锚点)' : ' (anchor)') : ''}</span>
            </button>
          );
        })}
        {runs.length > 10 && (
          <button
            type="button"
            className="btn btn-sm"
            style={{ fontSize: 11, height: 22, padding: '0 7px' }}
            onClick={() => setLegendExpanded((v) => !v)}
          >
            {legendExpanded
              ? (lang === 'zh' ? '收起' : 'Less')
              : `+${runs.length - 10} ${lang === 'zh' ? '更多' : 'more'}`}
          </button>
        )}
      </div>
    </div>
  );
};
