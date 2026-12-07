import React, { useEffect, useMemo, useState } from 'react';
import { DialogShell } from './DialogShell';
import type { IsoFlopRow, Lang, PresetRecord, Theme } from '../lib/types';
import { t, familyLabel, configLabel, localizeTerm } from '../lib/i18n';
import { CURVE_REPLAY_PALETTE_DARK, CURVE_REPLAY_PALETTE_LIGHT, toneForFamily } from '../lib/palette';
import { fmtBytes, fmtCount, fmtFlops, fmtNum, fmtPct } from '../lib/math';
import {
  differingConfigKeys,
  normalizeMds6Radar,
  normalizeRadar,
  mds6RadarAxes,
  radarAxes,
} from '../lib/compare';
import { TabList } from './TabList';
import { EpistemicBadge } from './EpistemicBadge';

interface CompareModalProps {
  open: boolean;
  names: string[];
  presets: Map<string, PresetRecord>;
  runs: IsoFlopRow[];
  lang: Lang;
  theme: Theme;
  onClose: () => void;
  onRemove: (name: string) => void;
}

type ScaleTab = 'measured' | 'analytical';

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

export const CompareModal: React.FC<CompareModalProps> = ({
  open,
  names,
  presets,
  runs,
  lang,
  theme,
  onClose,
  onRemove,
}) => {
  const [scaleTab, setScaleTab] = useState<ScaleTab>('measured');
  const [radarMode, setRadarMode] = useState<'perf' | 'mds6'>('perf');

  const colors = theme === 'dark' ? CURVE_REPLAY_PALETTE_DARK : CURVE_REPLAY_PALETTE_LIGHT;
  const rows = useMemo(
    () =>
      names.map((name, i) => ({
        name,
        color: colors[i % colors.length]!,
        run: runs.find((r) => r.preset === name),
        preset: presets.get(name),
      })),
    [names, runs, presets, colors],
  );

  const measuredRows = rows.filter((r) => r.run);
  const catalogRows = rows.filter((r) => r.preset);
  const configRows = (scaleTab === 'measured' ? measuredRows : catalogRows).map((r) => ({
    ...r,
    cfg: (scaleTab === 'measured' ? r.run?.config_summary : r.preset?.config_summary) ?? {},
  }));
  const diffKeys = differingConfigKeys(configRows.map((r) => r.cfg));

  useEffect(() => {
    if (open && names.length === 0) {
      onClose();
      return;
    }
    if (open && measuredRows.length === 0) {
      setScaleTab('analytical');
    }
  }, [open, names.length, measuredRows.length, onClose]);

  const vw = 460;
  const vh = 306;
  const cx = 230;
  const cy = 152;
  const radius = 84;

  const axisMeta = radarMode === 'perf' ? radarAxes : mds6RadarAxes;
  const angleFor = (i: number) => -Math.PI / 2 + (i * 2 * Math.PI) / axisMeta.length;

  const handleExportCsv = () => {
    const activeRows = scaleTab === 'measured' ? measuredRows : catalogRows;
    const headers = ['metric', ...activeRows.map((r) => r.name)];
    const lines: string[][] = [headers];
    if (scaleTab === 'measured') {
      const fields: Array<[string, (r: (typeof activeRows)[number]) => unknown]> = [
        ['d_model', (r) => r.run?.config_summary?.d_model ?? ''],
        ['val_bpb', (r) => r.run?.val_bpb ?? ''],
        ['mqar_acc', (r) => r.run?.mqar_acc ?? ''],
        ['induction_acc', (r) => r.run?.induction_acc ?? ''],
        ['tokens_per_sec', (r) => r.run?.tokens_per_sec ?? ''],
        ['kv_or_state_bytes_per_token', (r) => r.run?.kv_or_state_bytes_per_token ?? ''],
        ['rel_flops_err', (r) => r.run?.rel_flops_err ?? ''],
      ];
      for (const [label, getter] of fields) {
        lines.push([label, ...activeRows.map((r) => getter(r))].map(csvCell));
      }
    } else {
      const fields: Array<[string, (r: (typeof activeRows)[number]) => unknown]> = [
        ['family', (r) => r.preset?.family ?? ''],
        ['d_model', (r) => r.preset?.config_summary?.d_model ?? ''],
        ['params_active', (r) => r.preset?.cost_audit?.params_active ?? ''],
        ['params_total', (r) => r.preset?.cost_audit?.params_total ?? ''],
        ['flops_per_token', (r) => r.preset?.cost_audit?.flops_per_token ?? ''],
        ['kv_or_state_bytes_per_token', (r) => r.preset?.cost_audit?.kv_or_state_bytes_per_token ?? ''],
      ];
      for (const [label, getter] of fields) {
        lines.push([label, ...activeRows.map((r) => getter(r))].map(csvCell));
      }
    }
    for (const key of diffKeys) {
      lines.push([
        `config.${String(key)}`,
        ...activeRows.map((r) => {
          const cfg = (scaleTab === 'measured' ? r.run?.config_summary : r.preset?.config_summary) as Record<string, unknown> | undefined;
          const v = cfg?.[String(key)];
          return v === undefined ? '' : typeof v === 'string' ? v : JSON.stringify(v);
        }),
      ].map(csvCell));
    }
    const csv = lines.map((row) => row.join(',')).join('\n');
    downloadBlob(`tinyarch-lab-compare-${scaleTab}.csv`, 'text/csv;charset=utf-8', csv);
  };

  const handleExportJson = () => {
    const activeRows = scaleTab === 'measured' ? measuredRows : catalogRows;
    const payload = {
      mode: scaleTab,
      presets: activeRows.map((r) => ({
        name: r.name,
        measured: r.run
          ? {
              val_bpb: r.run.val_bpb,
              mqar_acc: r.run.mqar_acc,
              induction_acc: r.run.induction_acc,
              tokens_per_sec: r.run.tokens_per_sec,
              kv_or_state_bytes_per_token: r.run.kv_or_state_bytes_per_token,
              rel_flops_err: r.run.rel_flops_err,
              d_model: r.run.config_summary?.d_model ?? null,
            }
          : null,
        analytical: r.preset
          ? {
              family: r.preset.family,
              d_model: r.preset.config_summary?.d_model ?? null,
              cost_audit: r.preset.cost_audit ?? null,
            }
          : null,
      })),
      differing_config: diffKeys.map((key) => ({
        key: String(key),
        values: Object.fromEntries(
          configRows.map((r) => [r.name, (r.cfg as Record<string, unknown>)[String(key)] ?? null]),
        ),
      })),
    };
    downloadBlob(`tinyarch-lab-compare-${scaleTab}.json`, 'application/json;charset=utf-8', JSON.stringify(payload, null, 2));
  };

  return (
    <DialogShell
      open={open}
      onClose={onClose}
      dialogClassName="dialog-card compare-dialog-card"
      ariaLabel={lang === 'zh' ? '并排对比矩阵' : 'Architecture Comparison Matrix'}
    >
      <div className="card-head">
        <div>
          <h2 className="card-title">{lang === 'zh' ? '跨维度架构对比矩阵' : 'Cross-Architecture Comparison Matrix'}</h2>
          <p className="card-sub">
            {lang === 'zh'
              ? '切换标签查看 T0-v2 校准运行或目录成本审计的配置和数据。'
              : 'Compare calibrated T0-v2 runs or catalog cost audits at their recorded model widths.'}
          </p>
        </div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
          <button type="button" className="btn btn-sm" onClick={handleExportCsv}>
            {lang === 'zh' ? '导出 CSV' : 'Export CSV'}
          </button>
          <button type="button" className="btn btn-sm" onClick={handleExportJson}>
            {lang === 'zh' ? '导出 JSON' : 'Export JSON'}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            aria-label={t(lang, 'closeWord')}
            title={t(lang, 'closeWord')}
            onClick={onClose}
          >
            ×
          </button>
        </div>
      </div>

      <div className="sub-toolbar" style={{ marginBottom: 14 }}>
        <div className="chip-list">
          {rows.map((r) => (
            <span key={r.name} className="pill mono" style={{ borderLeft: `3px solid ${r.color}` }}>
              <strong>{r.name}</strong>
              <button
                type="button"
                className="dock-slot-remove"
                aria-label={lang === 'zh' ? `移除 ${r.name}` : `Remove ${r.name}`}
                onClick={() => onRemove(r.name)}
              >
                ×
              </button>
            </span>
          ))}
        </div>
        <TabList
          ariaLabel={lang === 'zh' ? '对比尺度范围' : 'Scale Comparison Scope'}
          value={scaleTab}
          onChange={setScaleTab}
          options={[
            { id: 'measured', label: lang === 'zh' ? 'T0-v2 实测' : 'Measured', count: measuredRows.length },
            { id: 'analytical', label: lang === 'zh' ? '解析审计' : 'Analytical', count: catalogRows.length },
          ]}
        />
      </div>

      {scaleTab === 'measured' ? (
        measuredRows.length < 1 ? (
          <div className="empty-state">
            {lang === 'zh'
              ? '当前选中预设暂无 T0-v2 实测数据；请切换至「解析审计」查看参数、FLOPs 与 KV 开销对比。'
              : 'Selected entries do not have T0-v2 runs; switch to Analytical to inspect audited costs.'}
          </div>
        ) : (
          <div className="compare-matrix-grid" style={{ marginBottom: 16 }}>
            <div className="surface-inset" style={{ minWidth: 0 }}>
              <div
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: 8,
                  marginBottom: 8,
                }}
              >
                <EpistemicBadge kind="measured" lang={lang} />
                <TabList
                  ariaLabel={lang === 'zh' ? '雷达图维度' : 'Radar Axes'}
                  value={radarMode}
                  onChange={setRadarMode}
                  options={[
                    { id: 'perf', label: lang === 'zh' ? '性能雷达' : 'Capability' },
                    { id: 'mds6', label: 'MDS-6' },
                  ]}
                />
              </div>
              <svg
                viewBox={`0 0 ${vw} ${vh}`}
                role="img"
                aria-label={lang === 'zh' ? '多维性能雷达图' : 'Multi-axis radar chart'}
                style={{ width: '100%', maxWidth: vw, display: 'block', margin: '0 auto' }}
              >
                {[0.25, 0.5, 0.75, 1].map((ring) => {
                  const pts = axisMeta
                    .map((_, i) => {
                      const a = angleFor(i);
                      return `${cx + radius * ring * Math.cos(a)},${cy + radius * ring * Math.sin(a)}`;
                    })
                    .join(' ');
                  return (
                    <g key={ring}>
                      <polygon
                        points={pts}
                        fill="none"
                        stroke="var(--line-strong)"
                        strokeDasharray={ring < 1 ? '3 3' : undefined}
                      />
                      {(ring === 0.5 || ring === 1) && (
                        <text
                          x={cx + 4}
                          y={cy - radius * ring + 3}
                          fontSize={9.5}
                          className="mono"
                          fill="var(--muted)"
                        >
                          {ring.toFixed(1)}
                        </text>
                      )}
                    </g>
                  );
                })}
                {axisMeta.map((ax, i) => {
                  const a = angleFor(i);
                  const lx = cx + (radius + 18) * Math.cos(a);
                  const ly = cy + (radius + 18) * Math.sin(a);
                  return (
                    <g key={ax.key}>
                      <line x1={cx} y1={cy} x2={cx + radius * Math.cos(a)} y2={cy + radius * Math.sin(a)} stroke="var(--line)" />
                      <text
                        x={lx}
                        y={ly}
                        fontSize={11.5}
                        fill="var(--ink)"
                        textAnchor={Math.cos(a) > 0.25 ? 'start' : Math.cos(a) < -0.25 ? 'end' : 'middle'}
                        dominantBaseline="middle"
                      >
                        {lang === 'zh' ? ax.zh : ax.en}
                      </text>
                    </g>
                  );
                })}
                {measuredRows.map((entry) => {
                  const vals =
                    radarMode === 'perf' ? normalizeRadar(entry.run!, runs) : normalizeMds6Radar(entry.run!);
                  if (vals.every((v) => v === null)) return null;
                  const hasMissing = vals.some((v) => v === null);
                  const pts = vals
                    .map((v, i) => {
                      const r = radius * (v ?? 0);
                      const a = angleFor(i);
                      return `${cx + r * Math.cos(a)},${cy + r * Math.sin(a)}`;
                    })
                    .join(' ');
                  return (
                    <g key={entry.name}>
                      <polygon
                        points={pts}
                        fill={entry.color}
                        fillOpacity={0.14}
                        stroke={entry.color}
                        strokeWidth={2}
                        strokeDasharray={hasMissing ? '4 3' : undefined}
                      />
                      {vals.map((v, i) => {
                        const a = angleFor(i);
                        const px = cx + radius * (v ?? 0) * Math.cos(a);
                        const py = cy + radius * (v ?? 0) * Math.sin(a);
                        return (
                          <circle
                            key={i}
                            cx={px}
                            cy={py}
                            r={v === null ? 3.5 : 3}
                            fill={v === null ? 'var(--surface)' : entry.color}
                            stroke={entry.color}
                            strokeWidth={1.5}
                          >
                            <title>
                              {entry.name} · {(lang === 'zh' ? axisMeta[i]!.zh : axisMeta[i]!.en)}: {v === null ? 'N/A' : v.toFixed(2)}
                            </title>
                          </circle>
                        );
                      })}
                    </g>
                  );
                })}
              </svg>
              {radarMode === 'mds6' && measuredRows.every((entry) => normalizeMds6Radar(entry.run!).every((v) => v === null)) && (
                <div className="empty-state" style={{ marginTop: 8 }}>
                  {lang === 'zh' ? '所选条目的 MDS-6 六维雷达数据暂不可用。' : 'MDS-6 axis diagnostics unavailable for these selected runs.'}
                </div>
              )}
              <div className="constellation-legend" style={{ marginTop: 8, justifyContent: 'center' }}>
                {measuredRows.map((entry) => (
                  <span key={entry.name} className="legend-dot mono">
                    <i style={{ background: entry.color }} />
                    <span>{entry.name}</span>
                  </span>
                ))}
              </div>
            </div>

            <div className="table-wrap compare-table-wrap" style={{ minWidth: 0, overflowX: 'auto' }}>
              <table className="ed-table compare-table">
                <thead>
                  <tr>
                    <th>{lang === 'zh' ? 'T0-v2 指标' : 'Measured Metric'}</th>
                    {measuredRows.map((r) => (
                      <th key={r.name} className="num mono" style={{ whiteSpace: 'normal', lineHeight: 1.25 }}>
                        <div>{r.name}</div>
                        <div style={{ fontSize: 11, fontWeight: 500, color: 'var(--muted)' }}>
                          d={r.run!.config_summary?.d_model ?? '—'}
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>{t(lang, 'valBpb')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtNum(r.run!.val_bpb, 4)}</td>)}
                  </tr>
                  <tr>
                    <td>{t(lang, 'mqarAcc')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtPct(r.run!.mqar_acc, 1)}</td>)}
                  </tr>
                  <tr>
                    <td>{t(lang, 'inductionAcc')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtPct(r.run!.induction_acc, 1)}</td>)}
                  </tr>
                  <tr>
                    <td>{t(lang, 'tokPerSec')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtCount(r.run!.tokens_per_sec)}</td>)}
                  </tr>
                  <tr>
                    <td>{t(lang, 'kvPerTok')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtBytes(r.run!.kv_or_state_bytes_per_token)}</td>)}
                  </tr>
                  <tr>
                    <td>{t(lang, 'relErrWord')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtPct(r.run!.rel_flops_err, 2)}</td>)}
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        )
      ) : (
        <div className="surface-inset" style={{ marginBottom: 16 }}>
          <div style={{ marginBottom: 10 }}>
            <EpistemicBadge kind="analytical" lang={lang} detail={lang === 'zh' ? '目录成本审计' : 'Catalog cost audit'} />
          </div>
          <div className="table-wrap compare-table-wrap" style={{ overflowX: 'auto' }}>
            <table className="ed-table compare-table">
              <thead>
                <tr>
                  <th>{lang === 'zh' ? '结构 / 成本指标' : 'Audited Field'}</th>
                  {catalogRows.map((r) => (
                    <th key={r.name} className="num mono" style={{ whiteSpace: 'normal', lineHeight: 1.25 }}>
                      <div>{r.name}</div>
                      <div style={{ fontSize: 11, fontWeight: 500, color: 'var(--muted)' }}>
                        d={r.preset!.config_summary.d_model ?? '—'}
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>{t(lang, 'familyWord')}</td>
                  {catalogRows.map((r) => (
                    <td key={r.name}>
                      <span className="legend-dot" style={{ background: toneForFamily(r.preset?.family ?? 'others', theme), marginRight: 6 }} />
                      {familyLabel(r.preset?.family ?? 'others', lang)}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td>{t(lang, 'paramsActive')}</td>
                  {catalogRows.map((r) => (
                    <td key={r.name} className="num mono">{fmtCount(r.preset?.cost_audit?.params_active)}</td>
                  ))}
                </tr>
                <tr>
                  <td>{t(lang, 'paramsTotal')}</td>
                  {catalogRows.map((r) => (
                    <td key={r.name} className="num mono">{fmtCount(r.preset?.cost_audit?.params_total)}</td>
                  ))}
                </tr>
                <tr>
                  <td>{t(lang, 'flopsPerTok')}</td>
                  {catalogRows.map((r) => (
                    <td key={r.name} className="num mono">{fmtFlops(r.preset?.cost_audit?.flops_per_token)}</td>
                  ))}
                </tr>
                <tr>
                  <td>{t(lang, 'kvPerTok')}</td>
                  {catalogRows.map((r) => (
                    <td key={r.name} className="num mono">{fmtBytes(r.preset?.cost_audit?.kv_or_state_bytes_per_token)}</td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div>
        <h3 style={{ margin: '0 0 8px', fontSize: 14, color: 'var(--ink-strong)' }}>
          {lang === 'zh' ? `配置差异字段 (${diffKeys.length})` : `Differing Configuration Fields (${diffKeys.length})`}
        </h3>
        {configRows.length < 2 ? (
          <div className="empty-state">{lang === 'zh' ? '需要两个具有此来源配置的预设才能比较字段。' : 'Select two presets with configurations in this tab to compare fields.'}</div>
        ) : diffKeys.length === 0 ? (
          <div className="empty-state">{lang === 'zh' ? '所选条目配置字段相同。' : 'No differing config keys.'}</div>
        ) : (
          <div className="table-wrap" style={{ maxHeight: 240 }}>
            <table className="ed-table">
              <thead>
                <tr>
                  <th>{lang === 'zh' ? '字段' : 'Field'}</th>
                  {configRows.map((r) => <th key={r.name} className="mono">{r.name}</th>)}
                </tr>
              </thead>
              <tbody>
                {diffKeys.map((key) => (
                  <tr key={String(key)}>
                    <td className="mono">{localizeTerm(String(key), lang)}</td>
                    {configRows.map((r) => {
                      const val = (r.cfg as Record<string, unknown>)[String(key)];
                      const str = typeof val === 'string' ? configLabel(val, lang) : JSON.stringify(val);
                      return <td key={r.name} className="mono">{str ?? '—'}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </DialogShell>
  );
};
