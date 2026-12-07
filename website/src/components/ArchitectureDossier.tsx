import React, { useEffect, useMemo, useState } from 'react';
import { DialogShell } from './DialogShell';
import type { IsoFlopRow, Lang, PresetRecord } from '../lib/types';
import { configLabel, familyLabel, localizeTerm, t } from '../lib/i18n';
import { fmtBytes, fmtCount, fmtFlops, fmtNum, fmtPct } from '../lib/math';
import {
  evalModeBadgeTone,
  extractMds6Scores,
  extractNoiseFloor,
  extractProbeScore,
  extractSeedStd,
  formatFairnessReason,
  MDS6_AXES,
  resolveFairnessDisplay,
} from '../lib/tracks';
import { ArchDiagram } from './ArchDiagram';
import { TabList } from './TabList';
import { EpistemicBadge } from './EpistemicBadge';
import { updateHashParams } from '../lib/routes';

interface ArchitectureDossierProps {
  open: boolean;
  loading?: boolean;
  presetName: string | null;
  preset: PresetRecord | null;
  run: IsoFlopRow | null;
  anchorPreset: PresetRecord | null;
  anchorRun?: IsoFlopRow | null;
  initialTab?: string | null;
  lang: Lang;
  pinned?: boolean;
  canCompare?: boolean;
  onClose: () => void;
  onCompare?: (name: string) => void;
  onOpenComposer?: (preset: PresetRecord) => void;
}

type DossierTab = 'overview' | 'diff' | 'fairness' | 'reproduce';

function resolveDossierTab(raw?: string | null): DossierTab {
  if (raw === 'diff' || raw === 'fairness' || raw === 'reproduce') return raw;
  return 'overview';
}

export const ArchitectureDossier: React.FC<ArchitectureDossierProps> = ({
  open,
  loading = false,
  presetName,
  preset,
  run,
  anchorPreset,
  anchorRun,
  initialTab,
  lang,
  pinned = false,
  canCompare = true,
  onClose,
  onCompare,
  onOpenComposer,
}) => {
  const [variant, setVariant] = useState<'measured' | 'catalog'>('measured');
  const [tab, setTab] = useState<DossierTab>(() => resolveDossierTab(initialTab));
  const [copiedRepro, setCopiedRepro] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [copiedPy, setCopiedPy] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [copiedLink, setCopiedLink] = useState<'idle' | 'copied' | 'failed'>('idle');

  useEffect(() => {
    setTab(resolveDossierTab(initialTab));
    setVariant('measured');
    setCopiedRepro('idle');
    setCopiedPy('idle');
    setCopiedLink('idle');
  }, [presetName]);

  useEffect(() => {
    setTab(resolveDossierTab(initialTab));
  }, [initialTab]);

  useEffect(() => {
    if (copiedLink === 'idle' && copiedPy === 'idle' && copiedRepro === 'idle') return;
    const timer = window.setTimeout(() => {
      setCopiedLink('idle');
      setCopiedPy('idle');
      setCopiedRepro('idle');
    }, 1800);
    return () => window.clearTimeout(timer);
  }, [copiedLink, copiedPy, copiedRepro]);
  const title = preset?.title ?? run?.preset ?? presetName ?? 'Architecture Dossier';

  const measuredVariant = Boolean(run && (variant === 'measured' || !preset));
  const cfg = measuredVariant ? run?.config_summary : preset?.config_summary;
  const anchorCfg = measuredVariant ? anchorRun?.config_summary : anchorPreset?.config_summary;
  const fingerprint = measuredVariant ? run?.config_fingerprint : preset?.config_fingerprint;

  const diffRows = useMemo(() => {
    if (!cfg || !anchorCfg) return [];
    const anchorRecord = (anchorCfg ?? {}) as unknown as Record<string, unknown>;
    const currentRecord = cfg as unknown as Record<string, unknown>;
    const keys = Array.from(new Set([...Object.keys(anchorRecord), ...Object.keys(currentRecord)]));
    return keys
      .filter((k) => JSON.stringify(anchorRecord[k]) !== JSON.stringify(currentRecord[k]))
      .map((k) => ({
        key: k,
        anchor: anchorRecord[k],
        current: currentRecord[k],
      }));
  }, [cfg, anchorCfg]);

  const fair = run ? resolveFairnessDisplay(run, lang) : null;
  const nf = run ? extractNoiseFloor(run) : null;
  const mds = run ? extractMds6Scores(run.mds6) : null;
  const bpbStd = run ? extractSeedStd(run, 'val_bpb') : null;
  const stateScore = run ? extractProbeScore(run.state_tracking, run.state_track_acc) : undefined;

  const targetPreset = preset?.name ?? run?.preset ?? presetName ?? 'dense_gqa';
  const pyReproCode =
    `import torch\n` +
    `from tinyarch_lab import (\n` +
    `    ModularLM,\n` +
    `    audit_model_cost,\n` +
    `    build_model,\n` +
    `    get_preset,\n` +
    `)\n\n` +
    `cfg = get_preset(\n` +
    `    "${targetPreset}",\n` +
    `    vocab_size=259,\n` +
    `    seq_len=32,\n` +
    `    d_model=64,\n` +
    `    n_layers=4,\n` +
    `)\n` +
    `model = build_model(cfg).eval()\n` +
    `audit = audit_model_cost(cfg)\n` +
    `print(\n` +
    `    cfg.fingerprint,\n` +
    `    audit["flops_per_token"],\n` +
    `    audit["unknown_ops"],\n` +
    `)\n` +
    (lang === 'zh'
      ? `# safe_serialization=True 需要 safetensors，\n# 或改用 safe_serialization=False\n`
      : `# safe_serialization=True requires safetensors\n# (pip install -e ".[interop]"), or pass False\n`) +
    `ckpt_dir = "./runs/${targetPreset}_ckpt"\n` +
    `model.save_pretrained(ckpt_dir, safe_serialization=True)\n` +
    `reloaded = ModularLM.from_pretrained(ckpt_dir)\n` +
    `prompt = torch.tensor([[1, 2, 3]])\n` +
    `tokens = reloaded.generate(\n` +
    `    prompt, max_new_tokens=8, temperature=0.0,\n` +
    `)`;
  const reproCmd =
    `python3 -m tinyarch_lab audit --preset ${targetPreset}\n` +
    `python3 -m tinyarch_lab calibrate --preset ${targetPreset}\n` +
    `python3 -m tinyarch_lab doctor --determinism --preset ${targetPreset}\n` +
    `python3 -m tinyarch_lab bench --fast`;

  const handleTabChange = (next: DossierTab) => {
    setTab(next);
    updateHashParams((q) => {
      if (next === 'overview') q.delete('dtab');
      else q.set('dtab', next);
    });
  };

  const handleCopyPermalink = () => {
    const nextHash = updateHashParams((q) => {
      q.set('preset', targetPreset);
      if (tab === 'overview') q.delete('dtab');
      else q.set('dtab', tab);
    });
    const permalink = `${window.location.origin}${window.location.pathname}${window.location.search}${nextHash}`;
    if (!navigator.clipboard?.writeText) {
      setCopiedLink('failed');
      return;
    }
    navigator.clipboard
      .writeText(permalink)
      .then(() => setCopiedLink('copied'))
      .catch(() => setCopiedLink('failed'));
  };

  return (
    <DialogShell
      open={open}
      onClose={onClose}
      ariaLabel={title}
      backdropClassName="dossier-backdrop"
      dialogClassName="dossier-drawer"
    >
      <div className="dossier-head">
        <div style={{ minWidth: 0 }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center', marginBottom: 4 }}>
            <span className="pill">{familyLabel(preset?.family ?? run?.family ?? 'others', lang)}</span>
            {run ? (
              <EpistemicBadge kind="measured" lang={lang} />
            ) : (
              <EpistemicBadge kind="analytical" lang={lang} detail={lang === 'zh' ? '目录' : 'Catalog'} />
            )}
          </div>
          <h2 style={{ margin: 0, fontSize: 19, color: 'var(--ink-strong)' }}>{title}</h2>
          <div className="mono card-sub" style={{ marginTop: 2 }}>
            {targetPreset} · d={cfg?.d_model ?? '—'}
            {preset?.fidelity_tier === 'proxy_stub' ? ` · ${lang === 'zh' ? '结构近似存根' : 'Proxy Stub'}` : ''}
          </div>
          {preset?.tagline && <p className="card-sub" style={{ marginTop: 4 }}>{preset.tagline}</p>}
        </div>
        <div style={{ display: 'flex', gap: 6, flexShrink: 0, alignItems: 'center' }}>
          <button
            type="button"
            className="btn btn-sm"
            style={copiedLink === 'failed' ? { color: 'var(--err)', borderColor: 'var(--err)' } : undefined}
            onClick={handleCopyPermalink}
          >
            {copiedLink === 'copied'
              ? t(lang, 'copiedWord')
              : copiedLink === 'failed'
                ? (lang === 'zh' ? '复制失败' : 'Copy failed')
                : (lang === 'zh' ? '复制链接' : 'Copy Permalink')}
          </button>
          {(preset?.name || run?.preset) && onCompare && (
            <button
              type="button"
              className={`btn btn-sm ${pinned ? 'btn-primary' : ''}`}
              disabled={!pinned && !canCompare}
              title={!pinned && !canCompare ? (lang === 'zh' ? '已达最大对比数量上限' : 'Max pinned presets reached') : undefined}
              onClick={() => onCompare(preset?.name ?? run!.preset)}
            >
              {pinned ? (lang === 'zh' ? '✓ 已固定' : '✓ Pinned') : (lang === 'zh' ? '+ 对比' : '+ Pin')}
            </button>
          )}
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

      <div className="dossier-tabs">
        <TabList
          ariaLabel={lang === 'zh' ? '档案详情分页' : 'Dossier Sections'}
          value={tab}
          onChange={handleTabChange}
          options={[
            { id: 'overview', label: t(lang, 'dossierOverview') },
            { id: 'diff', label: t(lang, 'dossierConfigDiff'), count: diffRows.length },
            { id: 'fairness', label: t(lang, 'dossierFairness') },
            { id: 'reproduce', label: t(lang, 'dossierReproduce') },
          ]}
        />
      </div>

      <div className="dossier-body">
        {loading && !preset && !run ? (
          <div className="empty-state">
            {lang === 'zh' ? '正在按需加载架构图谱档案...' : 'Loading Architecture Atlas dossier...'}
          </div>
        ) : !preset && !run ? (
          <div className="empty-state">
            {lang === 'zh'
              ? `未找到预设 "${presetName ?? ''}" 的图谱或实测记录。`
              : `No catalog entry or benchmark run found for "${presetName ?? ''}".`}
          </div>
        ) : (
          <>
            {(tab === 'overview' || tab === 'diff') && (
              <div className="sub-toolbar">
                {preset && run && (
                  <TabList
                    ariaLabel={lang === 'zh' ? '配置来源' : 'Configuration source'}
                    value={variant}
                    onChange={setVariant}
                    options={[
                      { id: 'measured', label: lang === 'zh' ? '实测配置' : 'Measured config' },
                      { id: 'catalog', label: lang === 'zh' ? '目录配置' : 'Catalog config' },
                    ]}
                  />
                )}
                <span className="mono">{measuredVariant ? 'T0-v2' : (lang === 'zh' ? '目录' : 'Catalog')} · d={cfg?.d_model ?? '—'}{fingerprint && ` · ${fingerprint}`}</span>
              </div>
            )}
            {tab === 'overview' && (
              <>
                {cfg && (
                  <div className="surface-inset">
                    <div className="kv-grid" style={{ marginBottom: 12 }}>
                      <div className="kv-item">
                        <span>{t(lang, 'mixerWord')}</span>
                        <strong className="mono">{configLabel(cfg.mixer ?? 'gqa', lang)}</strong>
                      </div>
                      <div className="kv-item">
                        <span>{t(lang, 'peWord')}</span>
                        <strong className="mono">{configLabel(cfg.pe ?? 'rope', lang)}</strong>
                      </div>
                      <div className="kv-item">
                        <span>{t(lang, 'residualWord')}</span>
                        <strong className="mono">{configLabel(cfg.residual ?? 'prenorm', lang)}</strong>
                      </div>
                      <div className="kv-item">
                        <span>{t(lang, 'ffnWord')}</span>
                        <strong className="mono">{configLabel(cfg.ffn ?? 'swiglu', lang)}</strong>
                      </div>
                      <div className="kv-item">
                        <span>{t(lang, 'loopWord')}</span>
                        <strong className="mono">{configLabel(cfg.loop_mode ?? 'none', lang)}</strong>
                      </div>
                      <div className="kv-item">
                        <span>{t(lang, 'memoryWord')}</span>
                        <strong className="mono">{configLabel(cfg.memory_aug ?? 'none', lang)}</strong>
                      </div>
                    </div>
                    <ArchDiagram config={cfg} family={preset?.family ?? run?.family} lang={lang} />
                  </div>
                )}

                {measuredVariant && run && (
                  <div className="kv-grid">
                    <div className="kv-item">
                      <span>{t(lang, 'valBpb')}</span>
                      <strong className="mono">{fmtNum(run.val_bpb, 4)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'mqarAcc')}</span>
                      <strong className="mono">{fmtPct(run.mqar_acc, 1)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'inductionAcc')}</span>
                      <strong className="mono">{fmtPct(run.induction_acc, 1)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'tokPerSec')}</span>
                      <strong className="mono">{fmtCount(run.tokens_per_sec)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'flopsPerTok')}</span>
                      <strong className="mono">{fmtFlops(run.flops_per_token)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'kvPerTok')}</span>
                      <strong className="mono">{fmtBytes(run.kv_or_state_bytes_per_token)}</strong>
                    </div>
                  </div>
                )}

                {preset?.key_mechanism && (
                  <div className="surface-inset">
                    <strong style={{ fontSize: 13, color: 'var(--ink-strong)' }}>
                      {lang === 'zh' ? '核心机制' : 'Key Mechanism'}
                    </strong>
                    <p style={{ margin: '6px 0 0', fontSize: 13 }}>{preset.key_mechanism}</p>
                    {preset.design_caveat && (
                      <p style={{ margin: '8px 0 0', fontSize: 12.5, color: 'var(--muted)' }}>
                        <strong>{t(lang, 'caveatWord')}:</strong> {preset.design_caveat}
                      </p>
                    )}
                    {preset.arxiv_id && (
                      <p style={{ margin: '8px 0 0', fontSize: 12.5 }}>
                        <a href={`https://arxiv.org/abs/${preset.arxiv_id}`} target="_blank" rel="noreferrer">
                          arXiv:{preset.arxiv_id} ↗
                        </a>
                      </p>
                    )}
                  </div>
                )}

                {preset && onOpenComposer && (
                  <div>
                    <button type="button" className="btn-primary" onClick={() => onOpenComposer(preset)}>
                      {t(lang, 'loadInComposer')}
                    </button>
                  </div>
                )}
              </>
            )}

            {tab === 'diff' && (
              <div className="table-wrap">
                {!cfg || !anchorCfg ? (
                  <div className="empty-state">{lang === 'zh' ? '此配置来源缺少可比较的锚点或候选配置。' : 'No matching anchor or candidate config is available for this source.'}</div>
                ) : diffRows.length === 0 ? (
                  <div className="empty-state">
                    {lang === 'zh' ? '配置与 Dense GQA 基线锚点完全一致。' : 'Configuration matches the Dense GQA anchor identically.'}
                  </div>
                ) : (
                  <table className="ed-table">
                    <thead>
                      <tr>
                        <th>{lang === 'zh' ? '超参数字段' : 'Config Key'}</th>
                        <th>Dense GQA</th>
                        <th>{preset?.name ?? run?.preset}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {diffRows.map((d) => (
                        <tr key={d.key}>
                          <td className="mono">{localizeTerm(d.key, lang)}</td>
                          <td className="mono" style={{ color: 'var(--muted)' }}>
                            {d.anchor === undefined ? '—' : typeof d.anchor === 'string' ? configLabel(d.anchor, lang) : JSON.stringify(d.anchor)}
                          </td>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            {d.current === undefined ? '—' : typeof d.current === 'string' ? configLabel(d.current, lang) : JSON.stringify(d.current)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}

            {tab === 'fairness' && (
              run ? (
                <div className="surface-inset" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center' }}>
                    {fair && (
                      <>
                        <span className={`status-badge ${fair.tone}`} title={fair.tooltip}>{fair.label}</span>
                        <span className={`status-badge ${fair.vsAnchorTone}`}>{fair.vsAnchorLabel}</span>
                      </>
                    )}
                    {fair?.evalMode && (
                      <span className={`status-badge ${evalModeBadgeTone(fair.evalMode)} mono`}>{localizeTerm(fair.evalMode, lang)}</span>
                    )}
                    {nf && nf.above !== null && (
                      <span className={`status-badge ${nf.above ? 'ok' : 'warn'}`}>
                        {nf.above ? t(lang, 'aboveNoiseLabel') : t(lang, 'withinNoiseLabel')}
                      </span>
                    )}
                  </div>

                  <div className="kv-grid">
                    <div className="kv-item">
                      <span>{lang === 'zh' ? '跨种子标准差' : 'Across-seed standard deviation'}</span>
                      <strong className="mono">{bpbStd !== null ? `±${fmtNum(bpbStd, 4)} bpb` : '—'}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'stateTrackWord')}</span>
                      <strong className="mono">{stateScore !== undefined ? fmtPct(stateScore, 1) : '—'}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'relErrWord')}</span>
                      <strong className="mono">{fmtPct(run.fairness?.rel_flops_err ?? run.rel_flops_err, 2)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{lang === 'zh' ? '参数相对差' : 'Param Rel Err'}</span>
                      <strong className="mono">
                        {run.fairness?.rel_params_err !== undefined ? fmtPct(run.fairness.rel_params_err, 1) : '—'}
                      </strong>
                    </div>
                  </div>

                  {fair && fair.reasons.length > 0 && (
                    <div className="scope-banner warn">
                      <strong>{lang === 'zh' ? '公平性审计标记：' : 'Audit Flags:'}</strong>{' '}
                      {fair.reasons.map((r) => formatFairnessReason(r, lang)).join(' · ')}
                    </div>
                  )}

                  {mds && (
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8, fontSize: 12.5 }}>
                        <span>
                          {lang === 'zh' ? 'MDS-6 六维复合得分' : 'MDS-6 Composite Score'} ({mds.aboveCount}/{mds.totalAxes}{' '}
                          {lang === 'zh' ? '维度高于噪声基线' : 'axes above noise'})
                        </span>
                        <strong className="mono">{mds.composite !== null ? fmtNum(mds.composite, 4) : '—'}</strong>
                      </div>
                      <div className="three-col" style={{ gap: 8 }}>
                        {MDS6_AXES.map((ax) => {
                          const v = mds.axes[ax.key];
                          const pct = v !== null ? Math.max(0, Math.min(100, v * 100)) : 0;
                          return (
                            <div key={ax.key} className="mds6-axis-mini">
                              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                                <span>{lang === 'zh' ? ax.zh : ax.en}</span>
                                <strong className="mono">{v !== null ? fmtNum(v, 3) : '—'}</strong>
                              </div>
                              <div className="mds6-bar-track">
                                <div className="mds6-bar-fill" style={{ width: `${pct}%` }} />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="empty-state">
                  {lang === 'zh'
                    ? '该预设目前收录于架构成本审计目录，暂无 T0-v2 多随机种子实测条目。'
                    : 'Catalog-audited preset (analytical cost verified); no T0-v2 multi-seed run attached.'}
                </div>
              )
            )}

            {tab === 'reproduce' && (
              <div className="surface-inset" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                  <strong style={{ fontSize: 13, color: 'var(--ink-strong)' }}>
                    {lang === 'zh' ? 'Python 快速复现（构建 · 审计 · Safetensors · 解码）' : 'Python API Quickstart (Build · Audit · Safetensors · Generate)'}
                  </strong>
                  <button
                    type="button"
                    className="btn btn-sm"
                    aria-label={lang === 'zh' ? '复制 Python 示例' : 'Copy Python snippet'}
                    onClick={() => {
                      if (!navigator.clipboard?.writeText) {
                        setCopiedPy('failed');
                        return;
                      }
                      navigator.clipboard
                        .writeText(pyReproCode)
                        .then(() => setCopiedPy('copied'))
                        .catch(() => setCopiedPy('failed'));
                    }}
                  >
                    {copiedPy === 'copied'
                      ? (lang === 'zh' ? '✓ 已复制' : '✓ Copied')
                      : copiedPy === 'failed'
                        ? (lang === 'zh' ? '复制失败' : 'Copy failed')
                        : (lang === 'zh' ? '复制 Python' : 'Copy Python')}
                  </button>
                </div>
                <pre className="code-block">{pyReproCode}</pre>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                  <strong style={{ fontSize: 13, color: 'var(--ink-strong)' }}>
                    {lang === 'zh' ? 'CLI 算力审计与复现命令' : 'CLI Cost, Determinism & Benchmark Commands'}
                  </strong>
                  <button
                    type="button"
                    className="btn btn-sm"
                    aria-label={lang === 'zh' ? '复制 CLI 命令' : 'Copy CLI commands'}
                    onClick={() => {
                      if (!navigator.clipboard?.writeText) {
                        setCopiedRepro('failed');
                        return;
                      }
                      navigator.clipboard
                        .writeText(reproCmd)
                        .then(() => setCopiedRepro('copied'))
                        .catch(() => setCopiedRepro('failed'));
                    }}
                  >
                    {copiedRepro === 'copied'
                      ? (lang === 'zh' ? '✓ 已复制' : '✓ Copied')
                      : copiedRepro === 'failed'
                        ? (lang === 'zh' ? '复制失败' : 'Copy failed')
                        : (lang === 'zh' ? '复制命令' : 'Copy CLI')}
                  </button>
                </div>
                <pre className="code-block">{reproCmd}</pre>
                {preset?.public_url && (
                  <a href={preset.public_url} target="_blank" rel="noreferrer" style={{ fontSize: 12.5 }}>
                    {lang === 'zh' ? '在 GitHub 源码中查看实现 ↗' : 'View Implementation in GitHub ↗'}
                  </a>
                )}
              </div>
            )}
          </>
        )}
      </div>
    </DialogShell>
  );
};
