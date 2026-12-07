import React, { useMemo, useState } from 'react';
import type { FixedTppLadderManifest, Lang, T1BridgeManifest, T2WeightsManifest, T3ScalingManifest } from '../lib/types';
import { localizeTerm, t } from '../lib/i18n';
import { fmtCount, fmtFlops } from '../lib/math';
import { fuzzyMatch } from '../lib/routes';
import { EpistemicBadge } from './EpistemicBadge';
import { TabList } from './TabList';
import { DialogShell } from './DialogShell';

interface OpenClusterRegistryProps {
  t1?: T1BridgeManifest | null;
  t2?: T2WeightsManifest | null;
  t3?: T3ScalingManifest | null;
  fixedTpp?: FixedTppLadderManifest | null;
  lang: Lang;
}

type RegistryTier = 'all' | 'T1' | 'T2' | 'T3' | 'Fixed-TPP';

interface UnifiedCell {
  id: string;
  tier: Exclude<RegistryTier, 'all'>;
  family: string;
  preset: string;
  scaleLabel: string;
  protocol: string;
  status: string;
  tokens?: number;
  flops?: number;
  evalLabel: string;
}

const PAGE_SIZE = 25;
const shQuote = (s: string) => `'${String(s).replace(/'/g, `'\\''`)}'`;

export const OpenClusterRegistry: React.FC<OpenClusterRegistryProps> = ({
  t1,
  t2,
  t3,
  fixedTpp,
  lang,
}) => {
  const [tierFilter, setTierFilter] = useState<RegistryTier>('all');
  const [query, setQuery] = useState('');
  const [page, setPage] = useState(0);
  const [claimCell, setClaimCell] = useState<UnifiedCell | null>(null);
  const [claimCopyState, setClaimCopyState] = useState<'idle' | 'copied' | 'failed'>('idle');

  const cells = useMemo<UnifiedCell[]>(() => {
    const out: UnifiedCell[] = [];
    if (t1) {
      for (const c of t1.cells) {
        out.push({
          id: c.id,
          tier: 'T1',
          family: c.family,
          preset: c.preset,
          scaleLabel: c.scale_label,
          protocol: t1.protocol,
          status: c.status,
          tokens: c.tokens,
          evalLabel: t1.evaluation.join(' / '),
        });
      }
    }
    for (const c of t2?.cells ?? []) {
      out.push({
        id: c.id,
        tier: 'T2',
        family: c.preset ?? c.id,
        preset: c.preset ?? c.id,
        scaleLabel: lang === 'zh' ? '50B 词元' : '50B tokens',
        protocol: t2?.protocol ?? 'tinyarch-reference-50b-v1',
        status: c.status || 'open',
        tokens: t2?.tokens,
        evalLabel: t2?.evaluation ?? 'CORE-22',
      });
    }
    for (const c of t3?.cells ?? []) {
      out.push({
        id: c.id,
        tier: 'T3',
        family: c.family,
        preset: c.arch_binding?.preset ?? c.family,
        scaleLabel: `${c.depth_label} · w${c.width}`,
        protocol: t3?.protocol ?? 't3-isoflop-1e20',
        status: c.status || 'open',
        flops: c.training_flops,
        evalLabel: 'IsoFLOP 10²⁰',
      });
    }
    for (const c of fixedTpp?.cells ?? []) {
      out.push({
        id: c.id,
        tier: 'Fixed-TPP',
        family: c.family,
        preset: c.preset,
        scaleLabel: `${c.scale_label} · ${c.tpp_active} TPP`,
        protocol: c.protocol,
        status: c.status || 'open',
        tokens: c.tokens,
        evalLabel: `${c.lr_schedule} / ${c.optimizer}`,
      });
    }
    return out;
  }, [t1, t2, t3, fixedTpp, lang]);

  const filtered = useMemo(
    () =>
      cells.filter((c) => {
        if (tierFilter !== 'all' && c.tier !== tierFilter) return false;
        if (query.trim() && !fuzzyMatch(query, `${c.id} ${c.tier} ${c.family} ${c.preset} ${c.scaleLabel}`)) {
          return false;
        }
        return true;
      }),
    [cells, tierFilter, query],
  );

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages - 1);
  const visibleCells = useMemo(
    () => filtered.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE),
    [filtered, safePage],
  );
  const openCount = cells.filter((c) => c.status === 'open').length;

  return (
    <div className="card epistemic-open">
      <div className="card-head">
        <div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap', marginBottom: 4 }}>
            <EpistemicBadge kind="open" lang={lang} detail={`${openCount}/${cells.length}`} />
          </div>
          <h2 className="card-title">
            {lang === 'zh'
              ? `开放集群认领注册表（${cells.length} 个零伪造单元）`
              : `Open Cluster Registry (${cells.length} Unfilled Scaling Cells)`}
          </h2>
          <p className="card-sub">
            {lang === 'zh'
              ? '按层级查看每个实验单元的预设、计算预算和运行状态。'
              : 'Browse presets, budgets and run status by tier.'}
          </p>
        </div>
        <TabList
          ariaLabel={lang === 'zh' ? '开放集群规模层级' : 'Open Registry Tiers'}
          value={tierFilter}
          onChange={(v) => {
            setTierFilter(v);
            setPage(0);
          }}
          options={[
            { id: 'all', label: t(lang, 'lensAll'), count: cells.length },
            ...(t1 ? [{ id: 'T1' as const, label: 'T1-Bridge', count: t1.cells.length }] : []),
            { id: 'T2', label: 'T2-50B', count: cells.filter((c) => c.tier === 'T2').length },
            { id: 'T3', label: 'T3 10²⁰', count: cells.filter((c) => c.tier === 'T3').length },
            { id: 'Fixed-TPP', label: 'Fixed-TPP', count: cells.filter((c) => c.tier === 'Fixed-TPP').length },
          ]}
        />
      </div>

      <div className="sub-toolbar" style={{ marginBottom: 12 }}>
        <input
          type="search"
          aria-label={lang === 'zh' ? '筛选开放集群单元' : 'Filter cluster cells'}
          placeholder={lang === 'zh' ? '筛选单元 ID、预设或缩放尺...' : 'Filter cell ID, preset, or scale rung...'}
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setPage(0);
          }}
          style={{ minWidth: 260, maxWidth: '100%' }}
        />
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <span className="mono" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
            {t(lang, 'showingCount')} {visibleCells.length} {t(lang, 'ofTotal')} {filtered.length}
          </span>
          {totalPages > 1 && (
            <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
              <button type="button" className="btn btn-sm" disabled={safePage <= 0} onClick={() => setPage((p) => Math.max(0, p - 1))}>
                {t(lang, 'prevPage')}
              </button>
              <span className="mono" style={{ fontSize: 12 }}>{safePage + 1} / {totalPages}</span>
              <button type="button" className="btn btn-sm" disabled={safePage >= totalPages - 1} onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}>
                {t(lang, 'nextPage')}
              </button>
            </div>
          )}
        </div>
      </div>

      <div className="table-wrap">
        <table className="ed-table">
          <thead>
            <tr>
              <th>{lang === 'zh' ? '单元编号' : 'Cell ID'}</th>
              <th>{lang === 'zh' ? '规模层级' : 'Tier'}</th>
              <th>{lang === 'zh' ? '绑定预设' : 'Preset'}</th>
              <th>{lang === 'zh' ? '规模 / 步尺' : 'Scale Rung'}</th>
              <th>{lang === 'zh' ? '协议 / 调度' : 'Contract'}</th>
              <th>{t(lang, 'statusWord')}</th>
              <th>{lang === 'zh' ? '认领' : 'Action'}</th>
            </tr>
          </thead>
          <tbody>
            {visibleCells.map((cell) => (
              <tr key={`${cell.tier}-${cell.id}`}>
                <td className="mono" style={{ fontWeight: 600 }}>{cell.id}</td>
                <td><span className="pill mono">{cell.tier}</span></td>
                <td className="mono">{cell.preset}</td>
                <td className="mono">{cell.scaleLabel}</td>
                <td className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
                  {cell.evalLabel}
                  {cell.tokens ? ` · ${fmtCount(cell.tokens)} ${lang === 'zh' ? '词元' : 'tok'}` : ''}
                  {cell.flops ? ` · ${fmtFlops(cell.flops)}` : ''}
                </td>
                <td>
                  <span className={`status-badge ${cell.status === 'completed' ? 'ok' : cell.status === 'claimed' ? 'info' : 'open'}`}>
                    {lang === 'zh' ? localizeTerm(cell.status.toLowerCase(), lang) : cell.status.toUpperCase()}
                  </span>
                </td>
                <td>
                  <button type="button" className="btn btn-sm" onClick={() => { setClaimCopyState('idle'); setClaimCell(cell); }}>
                    {lang === 'zh' ? '认领命令' : 'Claim'}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {visibleCells.length === 0 && <div className="empty-state">{t(lang, 'noResults')}</div>}
      </div>

      <DialogShell
        open={Boolean(claimCell)}
        onClose={() => setClaimCell(null)}
        ariaLabel={lang === 'zh' ? (claimCell ? `认领 ${claimCell.id}` : '认领集群单元') : (claimCell ? `Claim ${claimCell.id}` : 'Claim Cluster Cell')}
      >
        {claimCell && (
          <>
            <div className="card-head">
              <div>
                <h2 className="card-title">{lang === 'zh' ? `认领开放集群单元：${claimCell.id}` : `Claim Cluster Cell: ${claimCell.id}`}</h2>
                <p className="card-sub mono">{claimCell.tier} · {claimCell.protocol}</p>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                aria-label={t(lang, 'closeWord')}
                onClick={() => setClaimCell(null)}
              >
                ×
              </button>
            </div>
            <p style={{ fontSize: 13.5, marginTop: 0 }}>
              {lang === 'zh'
                ? '按该层级的硬件要求完成校准、训练与 CORE-22 / Loss 校验后，将签名清单随 PR 提交：'
                : 'Run cost calibration + signed training on the hardware specified for this tier, then submit a pull request binding this cell ID:'}
            </p>
            {(() => {
              const titleStr = `Claim ${claimCell.tier} cell: ${claimCell.id}`;
              const bodyStr = `Preset: ${claimCell.preset}\nProtocol: ${claimCell.protocol}\nScale: ${claimCell.scaleLabel}`;
              const cliText = [
                `python3 -m tinyarch_lab audit --preset ${shQuote(claimCell.preset)}`,
                `python3 -m tinyarch_lab calibrate --preset ${shQuote(claimCell.preset)}`,
                `python3 -m tinyarch_lab doctor --preset ${shQuote(claimCell.preset)}`,
                `gh issue create --repo ZaychikLiu/tinyarch-lab --title ${shQuote(titleStr)} --body ${shQuote(bodyStr)}`,
              ].join('\n');
              return (
                <>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                    <strong style={{ fontSize: 12.5 }}>{lang === 'zh' ? '认领命令清单' : 'CLI & Claim Commands'}</strong>
                    <button
                      type="button"
                      className="btn btn-sm"
                      style={claimCopyState === 'failed' ? { color: 'var(--err)', borderColor: 'var(--err)' } : undefined}
                      onClick={() => {
                        if (!navigator.clipboard?.writeText) {
                          setClaimCopyState('failed');
                          window.setTimeout(() => setClaimCopyState('idle'), 1800);
                          return;
                        }
                        navigator.clipboard
                          .writeText(cliText)
                          .then(() => {
                            setClaimCopyState('copied');
                            window.setTimeout(() => setClaimCopyState('idle'), 1800);
                          })
                          .catch(() => {
                            setClaimCopyState('failed');
                            window.setTimeout(() => setClaimCopyState('idle'), 1800);
                          });
                      }}
                    >
                      {claimCopyState === 'copied'
                        ? t(lang, 'copiedWord')
                        : claimCopyState === 'failed'
                          ? (lang === 'zh' ? '复制受限' : 'Copy failed')
                          : (lang === 'zh' ? '复制命令' : 'Copy')}
                    </button>
                  </div>
                  <pre className="code-block" style={{ marginBottom: 14 }}>{cliText}</pre>
                </>
              );
            })()}
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
              <a
                className="btn btn-secondary"
                href={`https://github.com/ZaychikLiu/tinyarch-lab/issues/new?title=${encodeURIComponent(`Claim ${claimCell.tier} cell: ${claimCell.id}`)}`}
                target="_blank"
                rel="noreferrer"
              >
                {lang === 'zh' ? '在 GitHub 提交认领 Issue ↗' : 'Open Claim Issue on GitHub ↗'}
              </a>
              <button type="button" className="btn-primary" onClick={() => setClaimCell(null)}>
                {t(lang, 'closeWord')}
              </button>
            </div>
          </>
        )}
      </DialogShell>
    </div>
  );
};
