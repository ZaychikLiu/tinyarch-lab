import { useMemo, useState } from 'react';
import type { Lang, MuPData, MuPWidthRow, ScalingModel } from '../lib/types';
import { localizeTerm, t } from '../lib/i18n';
import { fmtCount, fmtNum, niceTicks } from '../lib/math';
import { EpistemicBadge } from './EpistemicBadge';
import { TermTooltip } from './TermTooltip';

export function IsoWidthMupPanel({ scaling, scalingScope, mup, lang }: { scaling: ScalingModel[]; scalingScope?: string; mup: MuPData; lang: Lang }) {
  const [hoveredPt, setHoveredPt] = useState<{ preset: string; N: number; loss: number; color: string } | null>(null);
  // Scaling SVG
  const allRungs = scaling.flatMap((m) => m.rungs.map((r) => ({ preset: m.preset, ...r })));
  const minN = allRungs.length ? Math.max(1, Math.min(...allRungs.map((r) => r.N))) : 1e5;
  const maxN = allRungs.length ? Math.max(minN * 2, Math.max(...allRungs.map((r) => r.N))) : 1e7;
  const rawMinL = allRungs.length ? Math.min(...allRungs.map((r) => r.loss)) : 4;
  const rawMaxL = allRungs.length ? Math.max(...allRungs.map((r) => r.loss)) : 6;
  const lSpan = Math.max(0.05, rawMaxL - rawMinL);
  const minL = rawMinL - lSpan * 0.1;
  const maxL = rawMaxL + lSpan * 0.1;
  const sw = 520;
  const sh = 252;
  const spad = { l: 62, r: 24, t: 18, b: 42 };
  const sMapX = (N: number) =>
    spad.l + 10 +
    ((Math.log10(Math.max(1, N)) - Math.log10(minN)) / Math.max(1e-6, Math.log10(maxN) - Math.log10(minN))) *
      (sw - spad.l - spad.r - 20);
  const sMapY = (loss: number) =>
    sh - spad.b - ((loss - minL) / Math.max(1e-6, maxL - minL)) * (sh - spad.t - spad.b);
  const yTicks = useMemo(() => niceTicks(minL, maxL, 5), [minL, maxL]);

  const mupRows = useMemo(() => {
    const normalize = (src: unknown): Array<[string, number]> => {
      if (Array.isArray(src)) {
        return src.map((x: Record<string, unknown>, i) => [
          String(x.metric ?? `m${i}`),
          Number(x.slope),
        ]);
      }
      if (src && typeof src === 'object') {
        return Object.entries(src as Record<string, unknown>).map(([k, v]) => [k, Number(v)]);
      }
      return [];
    };
    const spMap = new Map(normalize(mup.parameterizations?.SP?.slopes));
    const mupMap = new Map(normalize(mup.parameterizations?.muP?.slopes));
    const keys = Array.from(new Set([...spMap.keys(), ...mupMap.keys()]));
    return keys.map((k) => ({ key: k, sp: spMap.get(k) ?? NaN, mup: mupMap.get(k) ?? NaN }));
  }, [mup]);

  const spWidths = (mup.parameterizations?.SP?.widths ?? []).filter(
    (w): w is MuPWidthRow => typeof w === 'object' && w !== null && 'width' in w,
  );
  const mupWidths = (mup.parameterizations?.muP?.widths ?? []).filter(
    (w): w is MuPWidthRow => typeof w === 'object' && w !== null && 'width' in w,
  );
  const widthValues = [...spWidths, ...mupWidths].map((w) => w.width).filter(Number.isFinite);
  const widthRangeLabel = widthValues.length
    ? `d=${Math.min(...widthValues)}–${Math.max(...widthValues)}`
    : 'd=64–512';


return (
          <div className="two-col">
            <div className="card">
              <div className="card-head">
                <h2 className="card-title">{t(lang, 'scalingHeading')}</h2>
              </div>
              {allRungs.length === 0 ? (
                <div className="empty-state">{t(lang, 'noResults')}</div>
              ) : (
              <div className="plot-shell">
                <svg
                  viewBox={`0 0 ${sw} ${sh}`}
                  role="group"
                  aria-label={lang === 'zh' ? 'T0 宽度幂律缩放曲线' : 'T0 width power-law scaling curves'}
                  style={{ width: '100%', height: 'auto', display: 'block' }}
                  onMouseLeave={() => setHoveredPt(null)}
                >
                  <line x1={spad.l} y1={sh - spad.b} x2={sw - spad.r} y2={sh - spad.b} stroke="var(--line-strong)" />
                  <line x1={spad.l} y1={spad.t} x2={spad.l} y2={sh - spad.b} stroke="var(--line-strong)" />
                  {yTicks.map((tv) => {
                    const gy = sMapY(tv);
                    return (
                      <g key={tv}>
                        <line x1={spad.l} y1={gy} x2={sw - spad.r} y2={gy} stroke="var(--line)" strokeDasharray="3 4" opacity={0.7} />
                        <text x={spad.l - 7} y={gy + 3.5} textAnchor="end" fontSize={10.5} className="mono" fill="var(--muted)">
                          {fmtNum(tv, 2)}
                        </text>
                      </g>
                    );
                  })}
                  <text
                    transform={`translate(15 ${(spad.t + sh - spad.b) / 2}) rotate(-90)`}
                    textAnchor="middle"
                    fontSize={11}
                    fill="var(--muted)"
                  >
                    {lang === 'zh' ? '验证 Loss' : 'Val Loss'}
                  </text>
                  {scaling.map((model, idx) => {
                    const stroke = ['var(--blue)', 'var(--purple)', 'var(--emerald)'][idx % 3] ?? 'var(--blue)';
                    const sorted = [...model.rungs].sort((a, b) => a.N - b.N);
                    const d = sorted
                      .map((r, i) => `${i === 0 ? 'M' : 'L'} ${sMapX(r.N).toFixed(1)} ${sMapY(r.loss).toFixed(1)}`)
                      .join(' ');
                    return (
                      <g key={model.preset}>
                        <path d={d} fill="none" stroke={stroke} strokeWidth={2.2} />
                        {sorted.map((r, i) => {
                          const isHov = hoveredPt?.preset === model.preset && hoveredPt?.N === r.N;
                          return (
                            <circle
                              key={i}
                              cx={sMapX(r.N)}
                              cy={sMapY(r.loss)}
                              r={isHov ? 5.5 : 3.8}
                              fill={stroke}
                              stroke="var(--surface)"
                              strokeWidth={1.2}
                              tabIndex={0}
                              style={{ cursor: 'pointer' }}
                              onMouseEnter={() => setHoveredPt({ preset: model.preset, N: r.N, loss: r.loss, color: stroke })}
                              onFocus={() => setHoveredPt({ preset: model.preset, N: r.N, loss: r.loss, color: stroke })}
                              onBlur={() => setHoveredPt(null)}
                            >
                              <title>{`${model.preset} · N=${fmtCount(r.N)} · Val Loss ${fmtNum(r.loss, 4)}`}</title>
                            </circle>
                          );
                        })}
                      </g>
                    );
                  })}
                  <text x={spad.l} y={sh - spad.b + 14} fontSize={10.5} className="mono" fill="var(--muted)">{fmtCount(minN)}</text>
                  <text x={sw - spad.r} y={sh - spad.b + 14} textAnchor="end" fontSize={10.5} className="mono" fill="var(--muted)">{fmtCount(maxN)}</text>
                  <text x={(spad.l + sw - spad.r) / 2} y={sh - 5} textAnchor="middle" fontSize={11} fill="var(--muted)">
                    {lang === 'zh' ? '参数量 N（对数）' : 'Parameters N (log)'}
                  </text>
                </svg>
                {hoveredPt && (
                  <div
                    className="plot-tooltip"
                    style={sMapX(hoveredPt.N) > sw * 0.55 ? { left: 14, right: 'auto' } : undefined}
                  >
                    <div className="mono" style={{ fontWeight: 650, color: hoveredPt.color }}>{hoveredPt.preset}</div>
                    <div className="plot-tooltip-row"><span>N</span><strong className="mono">{fmtCount(hoveredPt.N)}</strong></div>
                    <div className="plot-tooltip-row"><span>{lang === 'zh' ? '验证 Loss' : 'Val Loss'}</span><strong className="mono">{fmtNum(hoveredPt.loss, 4)}</strong></div>
                  </div>
                )}
              </div>
              )}
              <div className="constellation-legend" style={{ marginTop: 8 }}>
                {scaling.map((m, idx) => {
                  const col = ['var(--blue)', 'var(--purple)', 'var(--emerald)'][idx % 3] ?? 'var(--blue)';
                  return (
                    <span key={m.preset} className="legend-dot">
                      <i style={{ background: col }} />
                      <strong className="mono">{m.preset}</strong>
                      <span className="mono">R²={fmtNum(m.fit?.r2, 3)}</span>
                    </span>
                  );
                })}
              </div>
              {scalingScope && <div className="scope-banner">{scalingScope}</div>}
            </div>

            <div className="card">
              <div className="card-head" style={{ marginBottom: 8 }}>
                <h2 className="card-title">
                  <TermTooltip term="mup" lang={lang}>{t(lang, 'mupHeading')}</TermTooltip>
                </h2>
                <EpistemicBadge kind="measured" lang={lang} detail={widthRangeLabel} />
              </div>
              <p style={{ margin: '0 0 10px', fontSize: 13, color: 'var(--ink-soft)' }}>
                {lang === 'zh'
                  ? '斜率越接近 0 表示跨宽度激活/更新尺度越稳定（对每行更平坦的一侧标绿）。'
                  : 'Slopes closer to 0 indicate scale-invariant width transfer (flatter parameterization highlighted in green).'}
              </p>
              <div className="table-wrap" style={{ marginBottom: 12 }}>
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th>{lang === 'zh' ? '激活 / 梯度项' : 'Activation / Grad'}</th>
                      <th className="num">{lang === 'zh' ? 'SP 斜率' : 'SP Slope'}</th>
                      <th className="num">{lang === 'zh' ? 'μP 斜率' : 'μP Slope'}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {mupRows.map((row) => {
                      const bothFinite = Number.isFinite(row.sp) && Number.isFinite(row.mup);
                      const diff = bothFinite ? Math.abs(row.sp) - Math.abs(row.mup) : 0;
                      const isTie = !bothFinite || Math.abs(diff) <= 1e-6;
                      const spCls = isTie ? '' : diff < 0 ? 'delta-good' : 'delta-bad';
                      const mupCls = isTie ? '' : diff > 0 ? 'delta-good' : 'delta-bad';
                      return (
                        <tr key={row.key}>
                          <td className="mono">{localizeTerm(row.key, lang)}</td>
                          <td className={`num mono ${spCls}`}>{fmtNum(row.sp, 3)}</td>
                          <td className={`num mono ${mupCls}`}>{fmtNum(row.mup, 3)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              {spWidths.length > 0 && mupWidths.length > 0 && (
                <div className="table-wrap">
                  <table className="ed-table compact-first">
                    <thead>
                      <tr>
                        <th className="num">{lang === 'zh' ? '宽度' : 'Width'}</th>
                        <th className="num">{lang === 'zh' ? 'SP 激活 RMS' : 'SP act_rms'}</th>
                        <th className="num">{lang === 'zh' ? 'μP 激活 RMS' : 'μP act_rms'}</th>
                        <th className="num">{lang === 'zh' ? 'SP 损失' : 'SP loss'}</th>
                        <th className="num">{lang === 'zh' ? 'μP 损失' : 'μP loss'}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {spWidths.map((row) => {
                        const mp = mupWidths.find((x) => x.width === row.width);
                        return (
                          <tr key={row.width}>
                            <td className="num mono">{row.width}</td>
                            <td className="num mono">{fmtNum(row.act_rms, 3)}</td>
                            <td className="num mono">{fmtNum(mp?.act_rms, 3)}</td>
                            <td className="num mono">{fmtNum(row.final_loss, 3)}</td>
                            <td className="num mono">{fmtNum(mp?.final_loss, 3)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
              {mup.scope && <div className="scope-banner">{mup.scope}</div>}
            </div>
          </div>

);
}
