import React, { useEffect, useMemo, useState } from 'react';
import type { IsoFlopRow, Lang } from '../lib/types';
import { t } from '../lib/i18n';
import { fmtNum, fmtSigned } from '../lib/math';
import { MAX_COMPARE } from '../lib/compare';

interface CompareTrayProps {
  pinned: string[];
  runs: IsoFlopRow[];
  lang: Lang;
  onAddAnchor: () => void;
  onRemove: (name: string) => void;
  onClear: () => void;
  onOpen: () => void;
}

export const CompareTray: React.FC<CompareTrayProps> = ({
  pinned,
  runs,
  lang,
  onAddAnchor,
  onRemove,
  onClear,
  onOpen,
}) => {
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'failed'>('idle');

  useEffect(() => {
    if (copyState === 'idle') return;
    const timer = window.setTimeout(() => setCopyState('idle'), 1800);
    return () => window.clearTimeout(timer);
  }, [copyState]);

  const runMap = useMemo(() => new Map(runs.map((r) => [r.preset, r])), [runs]);
  const firstBpb = pinned[0] ? runMap.get(pinned[0])?.val_bpb : undefined;

  if (!pinned.length) return null;

  const canAddAnchor = !pinned.includes('dense_gqa') && pinned.length < MAX_COMPARE;

  const handleCopy = () => {
    const hash = window.location.hash.split('?')[0] || '#benchmarks';
    const nextUrl = `${window.location.origin}${window.location.pathname}${window.location.search}${hash}?compare=${encodeURIComponent(pinned.join(','))}`;
    if (!navigator.clipboard?.writeText) {
      setCopyState('failed');
      return;
    }
    navigator.clipboard
      .writeText(nextUrl)
      .then(() => setCopyState('copied'))
      .catch(() => setCopyState('failed'));
  };

  return (
    <aside className="compare-dock" aria-label={t(lang, 'compareDockLabel')}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <strong style={{ fontSize: 12.5, color: 'var(--ink-strong)' }}>
          {t(lang, 'compareDockLabel')} ({pinned.length}/{MAX_COMPARE})
        </strong>
        {pinned.map((name, idx) => {
          const bpb = runMap.get(name)?.val_bpb;
          const delta = idx > 0 && bpb !== undefined && firstBpb !== undefined ? bpb - firstBpb : undefined;
          return (
            <span key={name} className="dock-slot mono">
              {idx === 0 && (
                <span className="status-badge info" style={{ fontSize: 10, padding: '1px 5px' }}>
                  {lang === 'zh' ? '基准' : 'Base'}
                </span>
              )}
              <span>{name}</span>
              {bpb !== undefined && (
                <span style={{ color: 'var(--muted)' }}>{fmtNum(bpb, 3)}</span>
              )}
              {delta !== undefined && (
                <span style={{ color: delta <= 0 ? 'var(--ok)' : 'var(--err)', fontWeight: 600 }}>
                  ({fmtSigned(delta, 3)})
                </span>
              )}
              <button
                type="button"
                className="dock-slot-remove"
                aria-label={lang === 'zh' ? `移除 ${name}` : `Remove ${name}`}
                onClick={() => onRemove(name)}
              >
                ×
              </button>
            </span>
          );
        })}
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
        {canAddAnchor && (
          <button type="button" className="btn btn-sm" onClick={onAddAnchor}>
            {t(lang, 'addAnchorBtn')}
          </button>
        )}
        <button
          type="button"
          className="btn btn-sm"
          style={copyState === 'failed' ? { color: 'var(--err)', borderColor: 'var(--err)' } : undefined}
          onClick={handleCopy}
        >
          {copyState === 'copied'
            ? t(lang, 'copiedWord')
            : copyState === 'failed'
              ? (lang === 'zh' ? '复制受限' : 'Copy failed')
              : t(lang, 'copyCompareLink')}
        </button>
        <button type="button" className="btn-primary btn-sm" disabled={pinned.length < 2} onClick={onOpen}>
          {t(lang, 'compareOpenBtn')}
        </button>
        <button
          type="button"
          className="btn btn-sm"
          aria-label={lang === 'zh' ? '清空对比清单' : 'Clear comparison tray'}
          title={lang === 'zh' ? '清空对比清单' : 'Clear comparison tray'}
          onClick={onClear}
        >
          ×
        </button>
      </div>
    </aside>
  );
};
