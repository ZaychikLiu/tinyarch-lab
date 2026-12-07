import { paretoFrontier } from '../lib/pareto';
import { useElementWidth } from '../lib/useElementWidth';
import React, { useState } from 'react';
import type { IsoFlopRow, Lang, PresetRecord, Theme } from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import { toneForFamily } from '../lib/palette';
import { fmtNum, fmtPct, fmtSigned, niceTicks, placeScatterLabels } from '../lib/math';
import { inferRunFamily } from '../lib/tracks';
import { TabList } from './TabList';

interface ConstellationProps {
  runs: IsoFlopRow[];
  baseline?: IsoFlopRow;
  presets: Map<string, PresetRecord>;
  lang: Lang;
  theme: Theme;
  activeFamily?: string;
  onSelectFamily?: (family: string) => void;
  onPinPreset?: (name: string) => void;
  onSelectPreset: (presetName: string) => void;
}

type YAxisMode = 'mqar_acc' | 'tokens_per_sec';

export const Constellation: React.FC<ConstellationProps> = ({
  runs,
  baseline,
  presets,
  lang,
  theme,
  onSelectPreset,
  activeFamily = 'all',
  onSelectFamily,
  onPinPreset,
}) => {
  const [wrapRef, width] = useElementWidth<HTMLDivElement>(580);
  const [hovered, setHovered] = useState<string | null>(null);
  const [yMode, setYMode] = useState<YAxisMode>('mqar_acc');



  const w = Math.max(340, width);
  const h = w < 460 ? 290 : 340;
  const pad = { l: w < 460 ? 54 : 64, r: 22, t: 24, b: 44 };

  const valid = React.useMemo(
    () =>
      runs.filter(
        (r) =>
          Number.isFinite(r.val_bpb) &&
          Number.isFinite(yMode === 'tokens_per_sec' ? r.tokens_per_sec : r.mqar_acc),
      ),
    [runs, yMode],
  );

  const baselineY = yMode === 'tokens_per_sec' ? baseline?.tokens_per_sec : baseline?.mqar_acc;
  const xs = valid.map((r) => r.val_bpb);
  const ys = valid.map((r) => (yMode === 'tokens_per_sec' ? r.tokens_per_sec : r.mqar_acc));

  if (baseline && Number.isFinite(baseline.val_bpb)) xs.push(baseline.val_bpb);
  if (baselineY !== undefined && Number.isFinite(baselineY)) ys.push(baselineY);

  const rawMinX = xs.length ? Math.min(...xs) : 2;
  const rawMaxX = xs.length ? Math.max(...xs) : 3;
  const xMargin = Math.max(0.05, (rawMaxX - rawMinX) * 0.14);
  const minX = rawMinX - xMargin;
  const maxX = rawMaxX + xMargin;

  const rawMinY = ys.length ? Math.min(...ys) : 0;
  const rawMaxY = ys.length ? (yMode === 'mqar_acc' ? Math.max(0.1, ...ys) : Math.max(...ys)) : 1;
  const ySpan = Math.max(1e-4, rawMaxY - rawMinY);
  const minY = Math.max(0, rawMinY - ySpan * 0.12);
  const maxY = rawMaxY + ySpan * 0.14;

  const mapX = (val: number) =>
    pad.l + ((val - minX) / Math.max(1e-6, maxX - minX)) * (w - pad.l - pad.r);
  const mapY = (val: number) =>
    h - pad.b - ((val - minY) / Math.max(1e-6, maxY - minY)) * (h - pad.t - pad.b);

  const anchorX = baseline && Number.isFinite(baseline.val_bpb) ? mapX(baseline.val_bpb) : null;
  const anchorY = baselineY !== undefined && Number.isFinite(baselineY) ? mapY(baselineY) : null;

  const { points, placed, frontier } = React.useMemo(() => {
    if (!valid.length) {
      return { points: [], placed: new Map(), frontier: [] };
    }
    const pts = valid.map((r) => {
      const family = inferRunFamily(r, presets);
      const yVal = yMode === 'tokens_per_sec' ? r.tokens_per_sec : r.mqar_acc;
      const px = mapX(r.val_bpb);
      const py = mapY(yVal);
      const isBase = r.preset === 'dense_gqa';
      const rad = isBase ? 7.5 : 5.8;
      const priority =
        (isBase ? 1000 : 0) +
        (r.preset === 'loop_prc' || r.preset === 'engram_gqa' || r.preset === 'mla' ? 500 : 0) +
        (r.preset === 'kda' || r.preset === 'hybrid_kda_mla_3_1' || r.preset === 'dsa' ? 300 : 0) +
        (yVal / Math.max(1e-4, rawMaxY)) * 100 -
        r.val_bpb * 10;
      return {
        row: r,
        family,
        px,
        py,
        r: rad,
        label: r.preset,
        priority,
      };
    });
    const labels = placeScatterLabels(
      pts.map((p) => ({
        id: p.row.preset,
        px: p.px,
        py: p.py,
        r: p.r,
        label: p.label,
        priority: p.priority,
      })),
      { minX: pad.l + 4, maxX: w - pad.r - 4, minY: pad.t + 6, maxY: h - pad.b - 4 },
      [{ x1: pad.l, y1: pad.t, x2: pad.l + 128, y2: pad.t + 36 }],
    );
    const front = paretoFrontier(pts, (p) => p.row.val_bpb, (p) => (yMode === 'tokens_per_sec' ? p.row.tokens_per_sec : p.row.mqar_acc));
    const frontIds = new Set(front.map((p) => p.row.preset));
    // Keep dense_gqa + up to 8 highest-signal Pareto/landmark labels to avoid overlap
    const rankedLabels = pts
      .map((p) => ({
        id: p.row.preset,
        score: (p.row.preset === 'dense_gqa' ? 10_000 : 0) + (frontIds.has(p.row.preset) ? 1000 : 0) + p.priority,
      }))
      .sort((a, b) => b.score - a.score)
      .slice(0, 8);
    const keepIds = new Set(rankedLabels.map((l) => l.id));
    const cappedLabels = new Map(
      Array.from(labels.entries()).filter(([id]) => keepIds.has(id)),
    );
    return { points: pts, placed: cappedLabels, frontier: front };
  }, [valid, presets, yMode, w, h, pad.l, pad.r, pad.t, pad.b, minX, maxX, minY, maxY, rawMaxY]);

  if (!valid.length) {
    return (
      <div className="constellation-card" ref={wrapRef}>
        <div className="empty-state">{t(lang, 'noResults')}</div>
      </div>
    );
  }
  const hoveredPoint = hovered ? points.find((p) => p.row.preset === hovered) : null;
  const seenFamilies = Array.from(new Set(points.map((p) => p.family)));

  const xTicks = React.useMemo(() => {
    const raw = niceTicks(minX, maxX, 5).filter((v) => v >= minX && v <= maxX);
    const out: number[] = [];
    for (const v of raw) {
      if (out.every((prev) => Math.abs(mapX(v) - mapX(prev)) >= 48)) out.push(v);
    }
    return out;
  }, [minX, maxX, w, pad.l, pad.r]);

  const yTicks = React.useMemo(() => {
    const raw = niceTicks(minY, maxY, 5).filter((v) => v >= minY && v <= maxY);
    const out: number[] = [];
    for (const v of raw) {
      if (out.every((prev) => Math.abs(mapY(v) - mapY(prev)) >= 22)) out.push(v);
    }
    return out;
  }, [minY, maxY, h, pad.t, pad.b]);

  const fmtTickY = (v: number) => {
    if (yMode === 'tokens_per_sec') {
      if (v === 0) return '0';
      if (Math.abs(v) < 500) return `${Math.round(v)}`;
      const k = v / 1000;
      return `${Number.isInteger(k) || k >= 10 ? k.toFixed(0) : k.toFixed(1)}k`;
    }
    return fmtPct(v, 0);
  };

  const fmtTokVal = (v: number) =>
    Math.abs(v) < 500 ? `${Math.round(v)}/s` : `${(v / 1000).toFixed(1)}k/s`;

  return (
    <div className="constellation-card" ref={wrapRef}>
      <div className="constellation-head">
        <div>
          <h2 className="card-title">{t(lang, 'constellationTitle')}</h2>
          <p className="card-sub">{t(lang, 'constellationSub')}</p>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          {onPinPreset && (
            <select
              aria-label={lang === 'zh' ? '加入对比（也可 Shift+点击）' : 'Pin to compare (or Shift+click)'}
              value=""
              onChange={(e) => {
                if (e.target.value) onPinPreset(e.target.value);
              }}
            >
              <option value="">{lang === 'zh' ? '+ 固定到对比' : '+ Pin to compare'}</option>
              {valid.map((row) => (
                <option key={row.preset} value={row.preset}>
                  {row.preset}
                </option>
              ))}
            </select>
          )}
          <TabList
            ariaLabel={lang === 'zh' ? '星图 Y 轴' : 'Constellation Y axis'}
            variant="segmented"
            value={yMode}
            onChange={setYMode}
            options={[
              { id: 'mqar_acc', label: t(lang, 'mqarAcc') },
              { id: 'tokens_per_sec', label: t(lang, 'tokPerSec') },
            ]}
          />
        </div>
      </div>

      <div className="plot-shell">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="constellation-svg"
        role="group"
        aria-label={t(lang, 'constellationTitle')}
      >
        {/* Top-left Pareto preference quadrant anchored to Dense GQA */}
        {anchorX !== null && anchorY !== null && (
          <g>
            <rect
              x={pad.l}
              y={pad.t}
              width={Math.max(0, anchorX - pad.l)}
              height={Math.max(0, anchorY - pad.t)}
              rx={10}
              fill="var(--ok-tint)"
              opacity={0.55}
            />

            <line x1={anchorX} y1={pad.t} x2={anchorX} y2={h - pad.b} stroke="var(--line-strong)" strokeDasharray="4 4" opacity={0.65} />
            <line x1={pad.l} y1={anchorY} x2={w - pad.r} y2={anchorY} stroke="var(--line-strong)" strokeDasharray="4 4" opacity={0.65} />
          </g>
        )}

        {xTicks.map((xv) => {
          const gx = mapX(xv);
          return (
            <g key={`xt-${xv}`}>
              <line x1={gx} y1={pad.t} x2={gx} y2={h - pad.b} stroke="var(--line)" strokeDasharray="3 4" opacity={0.75} />
              <text x={gx} y={h - pad.b + 15} textAnchor="middle" fill="var(--muted)" fontSize={10.5} className="mono">
                {fmtNum(xv, 2)}
              </text>
            </g>
          );
        })}

        {yTicks.map((yv) => {
          const gy = mapY(yv);
          return (
            <g key={`yt-${yv}`}>
              <line x1={pad.l} y1={gy} x2={w - pad.r} y2={gy} stroke="var(--line)" strokeDasharray="3 4" opacity={0.75} />
              <text x={pad.l - 7} y={gy + 3.5} textAnchor="end" fill="var(--muted)" fontSize={10.5} className="mono">
                {fmtTickY(yv)}
              </text>
            </g>
          );
        })}

        <line x1={pad.l} y1={h - pad.b} x2={w - pad.r} y2={h - pad.b} stroke="var(--line-strong)" />
        <line x1={pad.l} y1={pad.t} x2={pad.l} y2={h - pad.b} stroke="var(--line-strong)" />

        <text x={w / 2} y={h - 9} textAnchor="middle" fill="var(--muted)" fontSize={12}>
          {t(lang, 'constellationX')}
        </text>
        <text
          x={15}
          y={h / 2}
          textAnchor="middle"
          fill="var(--muted)"
          fontSize={12}
          transform={`rotate(-90 15 ${h / 2})`}
        >
          {yMode === 'tokens_per_sec' ? t(lang, 'constellationYTok') : t(lang, 'constellationYMqar')}
        </text>

        <polyline points={frontier.map(p => `${p.px},${p.py}`).join(' ')} fill="none" stroke="var(--sage)" strokeWidth={2} strokeDasharray="6 4"><title>{lang === 'zh' ? '帕累托前沿：BPB 越低且 Y 越高越好' : 'Pareto frontier: lower BPB and higher Y are better'}</title></polyline>
        {points.map((pt) => {
          const tone = toneForFamily(pt.family, theme);
          const isHover = hovered === pt.row.preset;
          const isBase = pt.row.preset === 'dense_gqa';
          const dim = (hovered !== null && !isHover) || (activeFamily !== 'all' && pt.family !== activeFamily);
          return (
            <g
              key={pt.row.preset}
              role="button"
              tabIndex={0}
              aria-label={`${pt.row.preset}: BPB ${fmtNum(pt.row.val_bpb, 3)}`}
              style={{ cursor: 'pointer', transition: 'opacity 140ms ease' }}
              opacity={dim ? 0.28 : 1}
              onFocus={() => setHovered(pt.row.preset)}
              onBlur={() => setHovered(null)}
              onMouseEnter={() => setHovered(pt.row.preset)}
              onMouseLeave={() => setHovered(null)}
              onClick={(e) => e.shiftKey && onPinPreset ? onPinPreset(pt.row.preset) : onSelectPreset(pt.row.preset)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  if (e.shiftKey && onPinPreset) onPinPreset(pt.row.preset);
                  else onSelectPreset(pt.row.preset);
                }
              }}
            >
              {isBase && (
                <circle
                  cx={pt.px}
                  cy={pt.py}
                  r={pt.r + 4}
                  fill="none"
                  stroke={tone}
                  strokeDasharray="3 2"
                  strokeWidth={1.4}
                />
              )}
              <circle
                cx={pt.px}
                cy={pt.py}
                r={isHover ? pt.r + 2 : pt.r}
                fill={tone}
                fillOpacity={0.92}
                stroke="var(--surface)"
                strokeWidth={1.6}
              />
            </g>
          );
        })}

        {points.map((pt) => {
          const pos = placed.get(pt.row.preset);
          if (!pos) return null;
          const isHover = hovered === pt.row.preset;
          const tone = toneForFamily(pt.family, theme);
          return (
            <g key={`lbl-${pt.row.preset}`} style={{ pointerEvents: 'none' }} opacity={(hovered && !isHover) || (activeFamily !== 'all' && pt.family !== activeFamily) ? 0.25 : 0.96}>
              {pos.leader && (
                <line
                  x1={pos.leader.x1}
                  y1={pos.leader.y1}
                  x2={pos.leader.x2}
                  y2={pos.leader.y2}
                  stroke={tone}
                  strokeOpacity={0.65}
                  strokeWidth={1}
                />
              )}
              <text
                x={pos.x}
                y={pos.y}
                textAnchor={pos.anchor}
                fontSize={isHover || pt.row.preset === 'dense_gqa' ? 11.5 : 11}
                fontWeight={isHover || pt.row.preset === 'dense_gqa' ? 600 : 500}
                fill={isHover ? tone : 'var(--ink-soft)'}
                paintOrder="stroke"
                stroke="var(--surface)"
                strokeWidth={3.5}
                strokeLinejoin="round"
              >
                {pos.text}
              </text>
            </g>
          );
        })}

      </svg>

      {hoveredPoint && (
        <div
          className="plot-tooltip"
          style={hoveredPoint.px > w * 0.55 ? { left: 14, right: 'auto' } : undefined}
        >
          <div className="mono" style={{ fontWeight: 600, color: 'var(--ink-strong)' }}>
            {hoveredPoint.row.preset}
          </div>
          <div className="plot-tooltip-row">
            <span>{t(lang, 'valBpb')}</span>
            <strong className="mono">
              {fmtNum(hoveredPoint.row.val_bpb, 3)}
              {baseline ? ` (${fmtSigned(hoveredPoint.row.val_bpb - baseline.val_bpb, 3)})` : ''}
            </strong>
          </div>
          <div className="plot-tooltip-row">
            <span>{t(lang, 'mqarAcc')}</span>
            <strong className="mono">{fmtPct(hoveredPoint.row.mqar_acc, 1)}</strong>
          </div>
          <div className="plot-tooltip-row">
            <span>{t(lang, 'tokPerSec')}</span>
            <strong className="mono">{fmtTokVal(hoveredPoint.row.tokens_per_sec)}</strong>
          </div>
          <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 2 }}>
            {familyLabel(hoveredPoint.family, lang)}
          </div>
        </div>
      )}
      </div>

      <div className="constellation-legend" style={{ marginTop: 6 }}>
        <span>{lang === 'zh' ? '虚线：帕累托前沿' : 'Dashed: Pareto frontier'}</span>
        {seenFamilies.map((fam) => (
          onSelectFamily ? (
            <button
              key={fam}
              type="button"
              className="legend-dot"
              aria-pressed={activeFamily === fam}
              onClick={() => onSelectFamily(activeFamily === fam ? 'all' : fam)}
            >
              <i style={{ background: toneForFamily(fam, theme) }} />
              <span>{familyLabel(fam, lang)}</span>
            </button>
          ) : (
            <span key={fam} className="legend-dot">
              <i style={{ background: toneForFamily(fam, theme) }} />
              <span>{familyLabel(fam, lang)}</span>
            </span>
          )
        ))}
      </div>
    </div>
  );
};
