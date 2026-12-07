import { useEffect, useState } from 'react';
import type { KvWallPoint, SystemsData, Lang } from '../lib/types';
import { hardwareProfiles } from '../lib/roofline';
import { t } from '../lib/i18n';
import { estimateSvgTextWidth, fmtNum } from '../lib/math';

const COLORS = Array.from({ length: 12 }, (_, i) => `var(--kv-${i})`);
const gb = (point: number | KvWallPoint) => (typeof point === 'number' ? point : point.total_gb ?? point.kv_gb + point.state_gb);

export function KvWallChart({ systems, lang, selectedHwId }: { systems: SystemsData; lang: Lang; selectedHwId?: string }) {
  const [target, setTarget] = useState<'b200' | 'h100'>(() => (selectedHwId?.includes('h100') ? 'h100' : 'b200'));
  const [scaleMode, setScaleMode] = useState<'log' | 'linear'>('log');
  const [isolated, setIsolated] = useState<string | null>(null);
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);
  const [hover, setHover] = useState('');
  const [crosshair, setCrosshair] = useState<{ seq: number; size: number } | null>(null);
  const tr = (en: string, zh: string) => (lang === 'zh' ? zh : en);

  useEffect(() => {
    if (!selectedHwId) return;
    if (selectedHwId.includes('h100')) setTarget('h100');
    else if (selectedHwId.includes('b200') || selectedHwId.includes('b100')) setTarget('b200');
  }, [selectedHwId]);

  const block = target === 'h100' && systems.kv_wall_7b_h100 ? systems.kv_wall_7b_h100 : systems.kv_wall;
  const keys = Object.keys(block.curves);
  const activeIsolated = isolated && keys.includes(isolated) ? isolated : null;
  const profiles = hardwareProfiles(systems.hardware);
  const memory = profiles.find((hw) => hw.id === block.hw_id)?.memoryGb;
  const available = memory === undefined ? undefined : Math.max(0, memory - block.model_weight_gb);

  const allSizes = Object.values(block.curves)
    .flatMap((points) => points.map(gb))
    .filter((v) => Number.isFinite(v) && v >= 0);
  const posSizes = allSizes.filter((v) => v > 0);
  const maxVal = Math.max(1, available ?? 0, ...(allSizes.length ? allSizes : [1]));
  const logMin = Math.max(0.01, Math.min(...(posSizes.length ? posSizes : [0.05]), (available ?? 1) * 0.5) * 0.65);
  const logMax = maxVal * 1.35;

  const minSeq = Math.max(1, block.seq_lens[0] ?? 1);
  const maxSeq = Math.max(minSeq * 2, block.seq_lens.at(-1) ?? minSeq * 2);
  const x = (seq: number) => 65 + (Math.log(Math.max(1, seq) / minSeq) / Math.log(maxSeq / minSeq)) * 440;
  const y = (value: number) => {
    if (scaleMode === 'log') {
      const clamped = Math.max(logMin, value);
      const frac = (Math.log10(clamped) - Math.log10(logMin)) / Math.max(1e-6, Math.log10(logMax) - Math.log10(logMin));
      return 230 - frac * 200;
    }
    return 230 - (Math.max(0, value) / maxVal) * 200;
  };

  const baseLogTicks = [0.01, 0.1, 1, 10, 100, 1000].filter((v) => v >= logMin * 0.9 && v <= logMax * 1.05);
  const logTicks =
    3000 >= logMin * 0.9 &&
    3000 <= logMax * 1.05 &&
    (!baseLogTicks.includes(1000) || y(1000) - y(3000) >= 18)
      ? [...baseLogTicks, 3000]
      : baseLogTicks;
  const seqTicks = [1024, 4096, 16384, 65536, 262144, 1048576].filter((v) => v >= minSeq && v <= maxSeq);
  const fmtSeqTick = (v: number) => (v >= 1048576 ? '1M' : `${Math.round(v / 1024)}K`);
  const availY = available !== undefined ? y(available) : null;
  const availLabel = available !== undefined ? `${tr('HBM − weights', 'HBM 扣除权重')}: ${fmtNum(available, 1)} GB` : '';
  const availPillW = Math.min(260, Math.ceil(estimateSvgTextWidth(availLabel, 10.5) + 16));
  const availPillY = availY !== null ? (availY < 56 ? availY + 6 : availY - 22) : 0;
  const crosshairLabel = crosshair
    ? `${crosshair.seq.toLocaleString()} ${tr('tokens', 'Token')} · ${fmtNum(crosshair.size, 3)} GB`
    : '';
  const crosshairPillW = crosshair ? Math.min(260, Math.ceil(estimateSvgTextWidth(crosshairLabel, 10.5) + 16)) : 0;

  return (
    <div className="card">
      <div className="card-head" style={{ marginBottom: 6 }}>
        <div>
          <h2 className="card-title">{t(lang, 'kvWallHeading')} ({keys.length})</h2>
          <p className="card-sub mono">
            {block.model_scale} · {block.hw_id} · {tr('weights', '权重')} {fmtNum(block.model_weight_gb, 1)} GB
          </p>
        </div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          <div className="seg-group" role="group" aria-label={tr('Y-axis scale', '纵轴刻度')}>
            {(['log', 'linear'] as const).map((m) => (
              <button
                key={m}
                type="button"
                className={`seg-btn ${scaleMode === m ? 'active' : ''}`}
                aria-pressed={scaleMode === m}
                onClick={() => setScaleMode(m)}
              >
                {m === 'log' ? tr('Log GB', '对数 GB') : tr('Linear GB', '线性 GB')}
              </button>
            ))}
          </div>
          {systems.kv_wall_7b_h100 && (
            <div className="seg-group" role="group" aria-label={tr('KV wall target', '硬件目标')}>
              {(['b200', 'h100'] as const).map((id) => (
                <button
                  key={id}
                  type="button"
                  className={`seg-btn ${target === id ? 'active' : ''}`}
                  aria-pressed={target === id}
                  onClick={() => {
                    setTarget(id);
                    setIsolated(null);
                    setHoveredKey(null);
                    setHover('');
                    setCrosshair(null);
                  }}
                >
                  {id.toUpperCase()}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
      <svg
        viewBox="0 0 585 285"
        role="img"
        aria-label={tr('KV and state memory versus log context length', 'KV 与状态显存随上下文长度变化曲线')}
        style={{ width: '100%', maxWidth: '100%', height: 'auto', display: 'block' }}
        onMouseLeave={() => {
          setHover('');
          setHoveredKey(null);
          setCrosshair(null);
        }}
      >
        <line x1={65} y1={230} x2={505} y2={230} stroke="var(--line)" />
        <line x1={65} y1={30} x2={65} y2={230} stroke="var(--line)" />
        <text transform="translate(15 130) rotate(-90)" textAnchor="middle" fill="var(--muted)" fontSize={11.5}>
          GB
        </text>
        {scaleMode === 'log' ? (
          logTicks.map((tv) => (
            <g key={tv}>
              <line x1={65} x2={505} y1={y(tv)} y2={y(tv)} stroke="var(--line)" strokeDasharray="2 4" opacity={0.65} />
              <text x={58} y={y(tv) + 4} textAnchor="end" fill="var(--muted)" fontSize={10.5} className="mono">
                {tv < 1 ? String(tv) : tv}
              </text>
            </g>
          ))
        ) : (
          <>
            <text x={58} y={40} textAnchor="end" fill="var(--muted)" fontSize={11} className="mono">{fmtNum(maxVal, 0)}</text>
            <text x={58} y={135} textAnchor="end" fill="var(--muted)" fontSize={11} className="mono">{fmtNum(maxVal / 2, 0)}</text>
            <text x={58} y={230} textAnchor="end" fill="var(--muted)" fontSize={11} className="mono">0</text>
          </>
        )}
        {available !== undefined && availY !== null && (
          <g>
            <line x1={65} x2={505} y1={availY} y2={availY} stroke="var(--ink-strong)" strokeDasharray="6 4" strokeWidth={1.6} />
            <rect
              x={72}
              y={availPillY}
              width={availPillW}
              height={18}
              rx={4}
              fill="var(--surface)"
              fillOpacity={0.92}
              stroke="var(--line)"
            />
            <text
              x={79}
              y={availPillY + 12.5}
              textAnchor="start"
              fontSize={10.5}
              fontWeight={600}
              fill="var(--ink-strong)"
              className="mono"
            >
              {availLabel}
            </text>
          </g>
        )}
        {Object.entries(block.crossovers).map(([name, raw]) => {
          const value =
            raw && typeof raw === 'object'
              ? Number(
                  'equal_seq_len' in raw && raw.equal_seq_len != null
                    ? raw.equal_seq_len
                    : 'first_smaller_seq_len' in raw
                      ? raw.first_smaller_seq_len
                      : NaN,
                )
              : NaN;
          if (!Number.isFinite(value) || value < minSeq || value > maxSeq || (activeIsolated && !name.includes(activeIsolated))) {
            return null;
          }
          const msg =
            lang === 'zh'
              ? `${name}：在 ${Math.round(value)} Token 处显存交叉`
              : `${name}: equal memory at ${Math.round(value)} tokens`;
          return (
            <g key={name}>
              <line x1={x(value)} x2={x(value)} y1={45} y2={230} stroke="var(--muted)" strokeDasharray="2 5" opacity={0.4} />
              <circle
                cx={x(value)}
                cy={230}
                r={4}
                fill="var(--muted)"
                tabIndex={0}
                role="button"
                aria-label={msg}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHover(msg)}
                onFocus={() => setHover(msg)}
                onBlur={() => setHover('')}
              >
                <title>{msg}</title>
              </circle>
            </g>
          );
        })}
        {keys.map((key, index) => {
          const points = block.curves[key] ?? [];
          const color = COLORS[index % COLORS.length] ?? 'var(--blue)';
          const pts = points
            .map((point, i) => ({ size: gb(point), seq: typeof point === 'number' ? block.seq_lens[i] ?? minSeq : point.seq_len }))
            .filter((p) => Number.isFinite(p.size));
          if (!pts.length) return null;
          const lastPt = pts[pts.length - 1]!;
          const showEndLabel = activeIsolated === key || hoveredKey === key;
          const endLabelY = Math.max(36, Math.min(228, y(lastPt.size) + 3.5));
          return (
            <g key={key} opacity={activeIsolated && activeIsolated !== key ? 0.14 : 1}>
              <path
                d={pts.map((point, i) => `${i ? 'L' : 'M'} ${x(point.seq)} ${y(point.size)}`).join(' ')}
                stroke={color}
                fill="none"
                strokeWidth={activeIsolated === key || hoveredKey === key ? 3 : 2}
              />
              {(!activeIsolated || activeIsolated === key) &&
                pts.map((point) => {
                  const label =
                    lang === 'zh'
                      ? `${key} · 上下文 ${point.seq.toLocaleString()} · ${fmtNum(point.size, 3)} GB`
                      : `${key} · context ${point.seq.toLocaleString()} · ${fmtNum(point.size, 3)} GB`;
                  return (
                    <circle
                      key={point.seq}
                      cx={x(point.seq)}
                      cy={y(point.size)}
                      r={4}
                      fill={color}
                      tabIndex={0}
                      role="button"
                      aria-label={label}
                      style={{ cursor: 'crosshair' }}
                      onMouseEnter={() => {
                        setHover(label);
                        setHoveredKey(key);
                        setCrosshair(point);
                      }}
                      onFocus={() => {
                        setHover(label);
                        setHoveredKey(key);
                        setCrosshair(point);
                      }}
                      onBlur={() => {
                        setHover('');
                        setHoveredKey(null);
                        setCrosshair(null);
                      }}
                    >
                      <title>{label}</title>
                    </circle>
                  );
                })}
              {showEndLabel && (
                <text
                  x={511}
                  y={endLabelY}
                  textAnchor="start"
                  fontSize={10.5}
                  fontWeight={600}
                  className="mono"
                  fill={color}
                >
                  {key.length > 10 ? `${key.slice(0, 9)}…` : key}
                </text>
              )}
            </g>
          );
        })}
        {crosshair && (
          <g pointerEvents="none">
            <line x1={x(crosshair.seq)} x2={x(crosshair.seq)} y1={30} y2={230} stroke="var(--ink-strong)" strokeDasharray="3 3" />
            <line x1={65} x2={505} y1={y(crosshair.size)} y2={y(crosshair.size)} stroke="var(--ink-strong)" strokeDasharray="3 3" />
            <rect
              x={505 - crosshairPillW}
              y={5}
              width={crosshairPillW}
              height={18}
              rx={4}
              fill="var(--surface-elevated)"
              stroke="var(--line-strong)"
            />
            <text x={505 - crosshairPillW + 8} y={18} textAnchor="start" fill="var(--ink-strong)" fontSize={10.5} fontWeight={600} className="mono">
              {crosshairLabel}
            </text>
          </g>
        )}
        {seqTicks.length > 0 ? (
          seqTicks.map((sv) => (
            <g key={sv}>
              <line x1={x(sv)} x2={x(sv)} y1={30} y2={230} stroke="var(--line)" strokeDasharray="2 4" opacity={0.4} />
              <text x={x(sv)} y={248} textAnchor="middle" fill="var(--muted)" fontSize={10.5} className="mono">
                {fmtSeqTick(sv)}
              </text>
            </g>
          ))
        ) : (
          <>
            <text x={65} y={249} fill="var(--muted)" fontSize={11} className="mono">{minSeq.toLocaleString()}</text>
            <text x={505} y={249} textAnchor="end" fill="var(--muted)" fontSize={11} className="mono">{maxSeq.toLocaleString()}</text>
          </>
        )}
        <text x={285} y={275} textAnchor="middle" fill="var(--muted)" fontSize={12}>
          {tr('Context length (log)', '上下文长度（对数）')}
        </text>
      </svg>
      <div role="status" style={{ fontSize: 12, color: 'var(--muted)', margin: '8px 0 6px' }}>
        {hover ||
          tr(
            'Hover points for memory details; click a legend chip to isolate its curve.',
            '悬停数据点查看显存详情，点击下方图例可单独隔离某条曲线。',
          )}
      </div>
      <div className="constellation-legend" style={{ marginBottom: 10 }}>
        {keys.map((key, i) => (
          <button
            key={key}
            type="button"
            className="legend-dot seg-btn"
            aria-pressed={activeIsolated === key}
            onClick={() => setIsolated(activeIsolated === key ? null : key)}
          >
            <i style={{ background: COLORS[i % COLORS.length] }} />
            <span>{key}</span>
          </button>
        ))}
      </div>
      <details className="disclosure">
        <summary>{tr('State / KV crossover annotations', '状态与 KV 显存交叉点')}</summary>
        <ul>
          {Object.entries(block.crossovers).map(([name, raw]) => {
            const value =
              raw && typeof raw === 'object'
                ? Number(
                    'equal_seq_len' in raw && raw.equal_seq_len != null
                      ? raw.equal_seq_len
                      : 'first_smaller_seq_len' in raw
                        ? raw.first_smaller_seq_len
                        : NaN,
                  )
                : NaN;
            return (
              <li key={name}>
                {name}:{' '}
                {Number.isFinite(value)
                  ? `${tr('crossover at', '交叉点')} ${fmtNum(value, 0)} ${tr('tokens', 'Token')}`
                  : tr('no finite crossover', '无有限交叉点')}
              </li>
            );
          })}
        </ul>
      </details>
      <p style={{ margin: '10px 0 0', fontSize: 12, color: 'var(--muted)' }}>{block.assumptions}</p>
    </div>
  );
}
