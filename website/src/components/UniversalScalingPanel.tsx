import React, { useMemo, useState } from 'react';
import type { Lang, UniversalScalingReference, UniversalScheduleFit } from '../lib/types';
import { localizeWarning, t } from '../lib/i18n';
import { fmtCount, fmtNum, fmtPct } from '../lib/math';
import { EpistemicBadge } from './EpistemicBadge';
import { TabList } from './TabList';
import { TermTooltip } from './TermTooltip';

interface UniversalScalingPanelProps {
  universalRef?: UniversalScalingReference | null;
  lang: Lang;
}

type ScheduleKey = 'cosine' | 'wsd_linear' | 'constant_contrast';
type HorizonRule = 'sqrt_t' | 'completep' | 'wd_only';

function interpolateCurve(xs: number[], ys: number[], targetX: number): number {
  if (!xs.length || !ys.length) return 0;
  if (targetX <= xs[0]!) return ys[0]!;
  if (targetX >= xs[xs.length - 1]!) return ys[ys.length - 1]!;
  for (let i = 1; i < xs.length; i += 1) {
    const x0 = xs[i - 1]!;
    const x1 = xs[i]!;
    if (targetX <= x1) {
      const ratio = (targetX - x0) / Math.max(1e-9, x1 - x0);
      return ys[i - 1]! * (1 - ratio) + ys[i]! * ratio;
    }
  }
  return ys[ys.length - 1]!;
}

export const UniversalScalingPanel: React.FC<UniversalScalingPanelProps> = ({
  universalRef,
  lang,
}) => {
  const [schedule, setSchedule] = useState<ScheduleKey>('cosine');
  const [prefixPct, setPrefixPct] = useState<number>(20);
  const [horizonRule, setHorizonRule] = useState<HorizonRule>('sqrt_t');

  const schedulesMap = universalRef?.schedules ?? {};
  const availableKeys = useMemo(
    () =>
      (['cosine', 'wsd_linear', 'constant_contrast'] as ScheduleKey[]).filter(
        (k) => Boolean(schedulesMap[k]) || (k === 'constant_contrast' && Boolean(schedulesMap['constant'])),
      ),
    [schedulesMap],
  );

  const activeFit: UniversalScheduleFit | undefined =
    schedulesMap[schedule] ??
    (schedule === 'constant_contrast' ? schedulesMap['constant'] : undefined) ??
    schedulesMap[availableKeys[0] ?? 'cosine'] ??
    universalRef?.fit;

  // Live early-stop trajectory extrapolation at user-chosen observation prefix (10% -> 80%)
  const extrapAllowed = activeFit?.scale_regime_guard?.extrapolation_valid !== false;
  const forecast = useMemo(() => {
    const held = activeFit?.held_out_trajectory;
    const gridX = activeFit?.grid_x ?? [];
    const meanPhi = activeFit?.mean_phi ?? [];
    if (!extrapAllowed || !held || held.steps.length < 3 || !gridX.length || !meanPhi.length) {
      return {
        predictedLoss: extrapAllowed ? (activeFit?.early_stop_20pct?.predicted_terminal_loss ?? activeFit?.predicted_terminal_loss ?? null) : null,
        trueLoss: extrapAllowed ? (activeFit?.early_stop_20pct?.true_terminal_loss ?? activeFit?.early_stop_terminal_loss ?? null) : null,
        relError: extrapAllowed ? (activeFit?.early_stop_20pct?.terminal_rel_error ?? null) : null,
        curvePoints: [] as Array<{ x: number; observed?: number; predicted?: number }>,
      };
    }

    const totalSteps = held.steps[held.steps.length - 1] || 1;
    const prefixFrac = prefixPct / 100;
    const offset = activeFit.L_offset ?? 0;

    let num = 0;
    let den = 0;
    const observedPts: Array<{ x: number; y: number }> = [];
    for (let i = 0; i < held.steps.length; i += 1) {
      const x = held.steps[i]! / totalSteps;
      const y = held.losses[i]!;
      observedPts.push({ x, y });
      if (x <= prefixFrac + 1e-6 && x >= gridX[0]! - 0.05) {
        const phi = interpolateCurve(gridX, meanPhi, x);
        num += (y - offset) * phi;
        den += phi * phi;
      }
    }

    if (den <= 1e-9) {
      return {
        predictedLoss: null,
        trueLoss: held.losses[held.losses.length - 1] ?? null,
        relError: null,
        curvePoints: gridX.map((gx) => ({
          x: gx,
          observed: gx <= prefixFrac + 1e-6
            ? interpolateCurve(observedPts.map((p) => p.x), observedPts.map((p) => p.y), gx)
            : undefined,
          predicted: undefined as number | undefined,
        })),
      };
    }

    const qHat = num / den;
    const phiTerminal = meanPhi[meanPhi.length - 1] ?? 1;
    const predictedLoss = offset + qHat * phiTerminal;
    const trueLoss = held.losses[held.losses.length - 1]!;
    const relError = Math.abs(predictedLoss - trueLoss) / Math.max(1e-9, Math.abs(trueLoss));

    const curvePoints = gridX.map((gx, gi) => {
      const predY = offset + qHat * meanPhi[gi]!;
      const obsY = gx <= prefixFrac + 1e-6
        ? interpolateCurve(observedPts.map((p) => p.x), observedPts.map((p) => p.y), gx)
        : undefined;
      return { x: gx, observed: obsY, predicted: predY };
    });

    const observedCurve = observedPts.filter((p) => p.x <= prefixFrac + 1e-6);

    return { predictedLoss, trueLoss, relError, curvePoints, observedCurve };
  }, [activeFit, extrapAllowed, prefixPct]);

  const horizonRules = universalRef?.horizon_scaling_rules ?? {};
  const activeRule = horizonRules[horizonRule] as Record<string, unknown> | undefined;
  const warnings = (activeFit?.scale_regime_guard?.warnings ?? []).map((w) => localizeWarning(w, lang));

  if (!universalRef || !activeFit) {
    return (
      <div className="card epistemic-synthetic">
        <div className="empty-state">
          {lang === 'zh'
            ? '正在等待导出 Universal Scaling Reference 合成求解器数据...'
            : 'Universal Scaling Reference solver payload not yet loaded.'}
        </div>
      </div>
    );
  }

  const W = 520;
  const H = 258;
  const P = { l: 58, r: 22, t: 18, b: 42 };

  const phiPts = activeFit.grid_x && activeFit.mean_phi
    ? activeFit.grid_x.map((x, idx) => ({ x, y: activeFit.mean_phi![idx]! }))
    : [];
  const phiYs = phiPts.map((p) => p.y);
  const phiLo = phiYs.length ? Math.min(0.8, ...phiYs) : 0.8;
  const phiHi = phiYs.length ? Math.max(1.2, ...phiYs) : 3.2;

  const mapX = (x: number) => P.l + x * (W - P.l - P.r);
  const mapPhiY = (y: number) => H - P.b - ((y - phiLo) / Math.max(1e-6, phiHi - phiLo)) * (H - P.t - P.b);

  const predictedPts = forecast.curvePoints.flatMap((pt) =>
    typeof pt.predicted === 'number' && Number.isFinite(pt.predicted)
      ? [{ x: pt.x, predicted: pt.predicted }]
      : [],
  );
  const obsLinePts: Array<{ x: number; y: number }> =
    'observedCurve' in forecast && Array.isArray(forecast.observedCurve) && forecast.observedCurve.length
      ? forecast.observedCurve
      : forecast.curvePoints.flatMap((pt) =>
          typeof pt.observed === 'number' && Number.isFinite(pt.observed)
            ? [{ x: pt.x, y: pt.observed }]
            : [],
        );
  const forecastYs: number[] = [
    ...predictedPts.map((pt) => pt.predicted),
    ...obsLinePts.map((pt) => pt.y),
  ];
  const fLo = forecastYs.length ? Math.min(...forecastYs) - 0.04 : 1.5;
  const fHi = forecastYs.length ? Math.max(...forecastYs) + 0.04 : 3.5;
  const mapForecastY = (y: number) => H - P.b - ((y - fLo) / Math.max(1e-6, fHi - fLo)) * (H - P.t - P.b);
  const hasHeldOut = Boolean(extrapAllowed && predictedPts.length > 1);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="card epistemic-synthetic">
        <div className="card-head">
          <div>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap', marginBottom: 4 }}>
              <EpistemicBadge kind="synthetic" lang={lang} detail="arXiv:2611.35517" />
              <span className="status-badge warn">
                {lang === 'zh' ? '严禁 T0 微尺跨尺度外推' : 'T0 Micro Extrapolation Prohibited'}
              </span>
            </div>
            <h2 className="card-title">
              <TermTooltip term="collapse" lang={lang}>
                {lang === 'zh' ? 'Universal Scaling Collapse 与全轨迹早期预测' : 'Universal Scaling Collapse & Early-Stop Forecasting'}
              </TermTooltip>
            </h2>
            <p className="card-sub">
              {lang === 'zh'
                ? '演示相同 TPP 家族在不同 LR 调度下的坍缩稳定性，并用前 k% 检查点外推终局损失。'
                : 'Inspect fixed-TPP trajectory collapse across LR schedules and drag the observation prefix to extrapolate terminal loss.'}
            </p>
          </div>
          <TabList
            ariaLabel={lang === 'zh' ? '学习率调度坍缩对照' : 'LR Schedule Collapse Contrast'}
            value={schedule}
            onChange={(next) => setSchedule(next as ScheduleKey)}
            options={[
              { id: 'cosine', label: 'Cosine' },
              { id: 'wsd_linear', label: 'WSD Linear' },
              { id: 'constant_contrast', label: lang === 'zh' ? 'Constant 对照（失效）' : 'Constant (Contrast)' },
            ].filter((o) => availableKeys.length === 0 || availableKeys.includes(o.id as ScheduleKey))}
          />
        </div>

        {warnings.length > 0 && (
          <div className="scope-banner warn" style={{ marginBottom: 12 }}>
            {warnings.map((w, idx) => (
              <div key={idx}>{w}</div>
            ))}
          </div>
        )}

        <div className="kpi-strip" style={{ marginBottom: 14 }}>
          <div className="kpi-card">
            <div className="kpi-label">{lang === 'zh' ? '坍缩决定系数 R²' : 'Collapse R²'}</div>
            <div className="kpi-value" style={{ color: activeFit.collapse_r2 >= 0.99 ? 'var(--ok)' : 'var(--err)' }}>
              {fmtNum(activeFit.collapse_r2, 5)}
            </div>
            <div className="kpi-meta mono">RMSE {fmtNum(activeFit.collapse_rmse, 5)}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">{lang === 'zh' ? '不可约熵下界 L*' : 'Irreducible L*'}</div>
            <div className="kpi-value">{activeFit.L_star !== undefined ? fmtNum(activeFit.L_star, 4) : '—'}</div>
            <div className="kpi-meta mono">β = {activeFit.beta !== undefined ? fmtNum(activeFit.beta, 4) : '—'}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">{lang === 'zh' ? '非零燃尽偏移 T_offset' : 'Burn-in T_offset'}</div>
            <div className="kpi-value">{activeFit.T_offset !== undefined ? fmtNum(activeFit.T_offset, 2) : '—'}</div>
            <div className="kpi-meta mono">L_offset {activeFit.L_offset !== undefined ? fmtNum(activeFit.L_offset, 4) : '—'}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">{lang === 'zh' ? `前 ${prefixPct}% 终局预测` : `${prefixPct}% Prefix Forecast`}</div>
            <div className="kpi-value">
              {forecast.predictedLoss !== null ? fmtNum(forecast.predictedLoss, 4) : '—'}
            </div>
            <div className="kpi-meta mono">
              {forecast.trueLoss !== null ? `${lang === 'zh' ? '真值' : 'True'} ${fmtNum(forecast.trueLoss, 4)}` : '—'}
              {forecast.relError !== null ? (lang === 'zh' ? ` (误差 ${fmtPct(forecast.relError, 2)})` : ` (${fmtPct(forecast.relError, 2)} err)`) : ''}
            </div>
          </div>
        </div>

        <div className="two-col">
          <div className="surface-inset">
            <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 6, color: 'var(--ink-strong)' }}>
              {lang === 'zh' ? '归一化主塌缩轨迹 Φ(x)（合成参考）' : 'Collapsed Master Curve Φ(x) (Synthetic)'}
            </div>
            <svg
              viewBox={`0 0 ${W} ${H}`}
              role="img"
              aria-label={lang === 'zh' ? '归一化主塌缩轨迹 Φ(x) 图' : 'Collapsed master curve Φ(x) chart'}
              style={{ width: '100%', height: 'auto', display: 'block' }}
            >
              <line x1={P.l} y1={H - P.b} x2={W - P.r} y2={H - P.b} stroke="var(--line-strong)" />
              <line x1={P.l} y1={P.t} x2={P.l} y2={H - P.b} stroke="var(--line-strong)" />
              {[0.25, 0.5, 0.75, 1.0].map((fx) => (
                <g key={`px-${fx}`}>
                  <line x1={mapX(fx)} y1={P.t} x2={mapX(fx)} y2={H - P.b} stroke="var(--line)" strokeDasharray="3 4" opacity={0.7} />
                  <text x={mapX(fx)} y={H - P.b + 14} textAnchor={fx === 1 ? 'end' : 'middle'} fontSize={10.5} fill="var(--muted)" className="mono">
                    {fx === 1 ? (lang === 'zh' ? '1.0（终局）' : '1.0') : fx.toFixed(2)}
                  </text>
                </g>
              ))}
              {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                const gy = P.t + f * (H - P.t - P.b);
                const gv = phiHi - f * (phiHi - phiLo);
                return (
                  <g key={f}>
                    <line x1={P.l} y1={gy} x2={W - P.r} y2={gy} stroke="var(--line)" strokeDasharray="3 4" />
                    <text x={P.l - 7} y={gy + 4} textAnchor="end" fontSize={10.5} fill="var(--muted)" className="mono">{fmtNum(gv, 2)}</text>
                  </g>
                );
              })}
              <text transform={`translate(15 ${(P.t + H - P.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize={11} fill="var(--muted)">
                Φ(x)
              </text>
              <text x={(P.l + W - P.r) / 2} y={H - 5} textAnchor="middle" fontSize={11} fill="var(--muted)">
                {lang === 'zh' ? '归一化训练进度 x' : 'Normalized Progress x'}
              </text>
              {phiPts.length > 1 && (
                <path
                  d={phiPts
                    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mapX(pt.x).toFixed(1)} ${mapPhiY(pt.y).toFixed(1)}`)
                    .join(' ')}
                  fill="none"
                  stroke="var(--accent)"
                  strokeWidth={2.5}
                />
              )}
              {activeFit.parametric_phi?.fitted_phi && activeFit.grid_x && (
                <path
                  d={activeFit.grid_x
                    .map((x, i) => `${i === 0 ? 'M' : 'L'} ${mapX(x).toFixed(1)} ${mapPhiY(activeFit.parametric_phi!.fitted_phi![i] ?? 1).toFixed(1)}`)
                    .join(' ')}
                  fill="none"
                  stroke="var(--cta)"
                  strokeDasharray="4 3"
                  strokeWidth={1.8}
                />
              )}
              <text x={P.l} y={H - P.b + 14} fontSize={10.5} fill="var(--muted)" className="mono">0.0</text>
            </svg>
            <div className="constellation-legend" style={{ marginTop: 6 }}>
              <span className="legend-dot"><i style={{ background: 'var(--accent)' }} />{lang === 'zh' ? '合成参考 Φ(x)' : 'Synthetic Φ(x) reference'}</span>
              <span className="legend-dot"><i style={{ background: 'var(--cta)' }} />{lang === 'zh' ? '闭式参数拟合（虚线）' : 'Closed-form fit (dashed)'}</span>
            </div>
          </div>

          <div className="surface-inset">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 6 }}>
              <strong style={{ fontSize: 13, color: 'var(--ink-strong)' }}>
                {lang === 'zh' ? '保留规模早期外推曲线' : 'Held-Out Scale Trajectory Extrapolation'}
              </strong>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 12 }}>
                <span>{t(lang, 'prefixSliderLabel')}: <strong className="mono">{prefixPct}%</strong></span>
                <input
                  type="range"
                  min={10}
                  max={80}
                  step={5}
                  disabled={!extrapAllowed}
                  value={prefixPct}
                  onChange={(e) => setPrefixPct(Number(e.target.value))}
                  style={{ accentColor: 'var(--cta)' }}
                />
              </label>
            </div>
            {!hasHeldOut ? (
              <div className="empty-state" style={{ minHeight: 200, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                {lang === 'zh'
                  ? 'Constant 学习率缺少衰减相，轨迹无法坍缩且禁止早期外推。'
                  : 'Constant LR lacks an explicit decay phase; collapse and early-stop extrapolation are disabled.'}
              </div>
            ) : (
            <svg
              viewBox={`0 0 ${W} ${H}`}
              role="img"
              aria-label={lang === 'zh' ? '保留规模轨迹外推图' : 'Held-out scale trajectory extrapolation chart'}
              style={{ width: '100%', height: 'auto', display: 'block' }}
            >
              <line x1={P.l} y1={H - P.b} x2={W - P.r} y2={H - P.b} stroke="var(--line-strong)" />
              <line x1={P.l} y1={P.t} x2={P.l} y2={H - P.b} stroke="var(--line-strong)" />
              {[0.25, 0.5, 0.75, 1.0].map((fx) => (
                <g key={`fx-${fx}`}>
                  <line x1={mapX(fx)} y1={P.t} x2={mapX(fx)} y2={H - P.b} stroke="var(--line)" strokeDasharray="3 4" opacity={0.7} />
                  <text x={mapX(fx)} y={H - P.b + 14} textAnchor={fx === 1 ? 'end' : 'middle'} fontSize={10.5} fill="var(--muted)" className="mono">
                    {fx === 1 ? (lang === 'zh' ? '1.0（终局）' : '1.0') : fx.toFixed(2)}
                  </text>
                </g>
              ))}
              {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                const gy = P.t + f * (H - P.t - P.b);
                const gv = fHi - f * (fHi - fLo);
                return (
                  <g key={f}>
                    <line x1={P.l} y1={gy} x2={W - P.r} y2={gy} stroke="var(--line)" strokeDasharray="3 4" />
                    <text x={P.l - 7} y={gy + 4} textAnchor="end" fontSize={10.5} fill="var(--muted)" className="mono">{fmtNum(gv, 2)}</text>
                  </g>
                );
              })}
              <text transform={`translate(15 ${(P.t + H - P.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize={11} fill="var(--muted)">
                {lang === 'zh' ? '验证 Loss' : 'Val Loss'}
              </text>
              <text x={(P.l + W - P.r) / 2} y={H - 5} textAnchor="middle" fontSize={11} fill="var(--muted)">
                {lang === 'zh' ? '归一化训练进度 x' : 'Normalized Progress x'}
              </text>
              <line
                x1={mapX(prefixPct / 100)}
                y1={P.t}
                x2={mapX(prefixPct / 100)}
                y2={H - P.b}
                stroke="var(--warn)"
                strokeDasharray="4 3"
                strokeWidth={1.6}
              />
              {predictedPts.length > 1 && (
                <path
                  d={predictedPts
                    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mapX(pt.x).toFixed(1)} ${mapForecastY(pt.predicted).toFixed(1)}`)
                    .join(' ')}
                  fill="none"
                  stroke="var(--cta)"
                  strokeDasharray="5 3"
                  strokeWidth={2}
                />
              )}
              {obsLinePts.length > 1 && (
                <path
                  d={obsLinePts
                    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mapX(pt.x).toFixed(1)} ${mapForecastY(pt.y).toFixed(1)}`)
                    .join(' ')}
                  fill="none"
                  stroke="var(--ok)"
                  strokeWidth={2.6}
                />
              )}
              <text
                x={prefixPct > 55 ? mapX(prefixPct / 100) - 6 : mapX(prefixPct / 100) + 5}
                y={P.t + 12}
                textAnchor={prefixPct > 55 ? 'end' : 'start'}
                fontSize={11}
                fill="var(--warn)"
                paintOrder="stroke"
                stroke="var(--surface-tint)"
                strokeWidth={3.5}
                strokeLinejoin="round"
              >
                {lang === 'zh' ? `观测截断 (${prefixPct}%)` : `Prefix cutoff (${prefixPct}%)`}
              </text>
              <text x={P.l} y={H - P.b + 14} fontSize={10.5} fill="var(--muted)" className="mono">0.0</text>
            </svg>
            )}
            <div className="constellation-legend" style={{ marginTop: 6 }}>
              <span className="legend-dot"><i style={{ background: 'var(--ok)' }} />{lang === 'zh' ? '已观测前缀' : 'Observed prefix'}</span>
              <span className="legend-dot"><i style={{ background: 'var(--cta)' }} />{lang === 'zh' ? '合成外推轨迹（虚线）' : 'Synthetic forecast (dashed)'}</span>
            </div>
          </div>
        </div>
      </div>

      {/* Horizon Hyperparameter Scaling Comparator */}
      <div className="card">
        <div className="card-head">
          <div>
            <h2 className="card-title">{lang === 'zh' ? '训练步长扩展超参规则对比 (4× Horizon)' : 'Horizon Hyperparameter Scaling Rules (4× Steps)'}</h2>
            <p className="card-sub">
              {lang === 'zh'
                ? '对比对称 √T 规则、CompleteP 与纯 Weight Decay 规则在保持累积衰减暴露量不变时的 LR / WD 缩放差异。'
                : 'Compares symmetric 1/√T scaling vs CompleteP and WD-only rules while preserving cumulative decay exposure η·λ·T.'}
            </p>
          </div>
          <TabList
            ariaLabel={lang === 'zh' ? '训练步长扩展超参规则' : 'Horizon Scaling Rule'}
            value={horizonRule}
            onChange={setHorizonRule}
            options={[
              { id: 'sqrt_t', label: 'sqrt_t (1/√T)' },
              { id: 'completep', label: 'completep (T^-1/3)' },
              { id: 'wd_only', label: 'wd_only (1/T)' },
            ]}
          />
        </div>
        {activeRule && (
          <div className="kv-grid">
            <div className="kv-item">
              <span>{lang === 'zh' ? '优化器' : 'Optimizer'}</span>
              <strong className="mono">{String(activeRule.optimizer ?? 'pion')}</strong>
            </div>
            <div className="kv-item">
              <span>{lang === 'zh' ? '目标步数' : 'Target Steps'}</span>
              <strong className="mono">{fmtCount(Number(activeRule.target_steps ?? 4000))}</strong>
            </div>
            <div className="kv-item">
              <span>{lang === 'zh' ? 'LR 缩放 / 有效 LR' : 'LR Scale / LR'}</span>
              <strong className="mono">
                {fmtNum(Number(activeRule.horizon_lr_scale ?? 1), 3)}× ({fmtNum(Number(activeRule.lr ?? 0), 6)})
              </strong>
            </div>
            <div className="kv-item">
              <span>{lang === 'zh' ? 'WD 缩放 / 有效 WD' : 'WD Scale / WD'}</span>
              <strong className="mono">
                {fmtNum(Number(activeRule.wd_scale ?? 1), 3)}× ({fmtNum(Number(activeRule.weight_decay ?? 0), 5)})
              </strong>
            </div>
            <div className="kv-item">
              <span>{lang === 'zh' ? '累积衰减暴露比 η·λ·T' : 'η·λ·T Ratio'}</span>
              <strong className="mono">{fmtNum(Number(activeRule.cumulative_decay_exposure_ratio ?? 1), 4)}</strong>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
