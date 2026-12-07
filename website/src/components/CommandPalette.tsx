import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import { fuzzyMatch } from '../lib/routes';
import type { Lang, SearchIndex } from '../lib/types';
import { configLabel, familyLabel, t } from '../lib/i18n';
import { DialogShell } from './DialogShell';

export type PaletteHit =
  | { kind: 'preset'; id: string; label: string; sub: string; searchText: string }
  | { kind: 'suite'; id: string; label: string; sub: string; searchText: string }
  | { kind: 'lab'; id: string; label: string; sub: string; searchText: string }
  | { kind: 'rule'; id: string; label: string; sub: string; searchText: string }
  | { kind: 'optimizer'; id: string; label: string; sub: string; searchText: string };

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  index: SearchIndex | null;
  lang: Lang;
  onPick: (hit: PaletteHit) => void;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  open,
  onClose,
  index,
  lang,
  onPick,
}) => {
  const [query, setQuery] = useState('');
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listboxId = useId();

  const items = useMemo<PaletteHit[]>(() => {
    if (!index) return [];
    const list: PaletteHit[] = [];
    for (const p of index.presets) {
      list.push({
        kind: 'preset',
        id: p.name,
        label: p.title || p.name,
        sub: `${p.name} · ${familyLabel(p.family, lang)}`,
        searchText: `${p.name} ${p.title} ${p.family} ${p.track}`,
      });
    }
    for (const s of index.suites) {
      list.push({
        kind: 'suite',
        id: s.suite,
        label: s.title || s.suite,
        sub: `${lang === 'zh' ? '消融套件' : 'Suite'} · ${s.axis} (${s.anchor_arm})`,
        searchText: `${s.suite} ${s.title} ${s.axis} ${s.anchor_arm}`,
      });
    }
    for (const l of index.labs) {
      const title = lang === 'zh' && l.zh_title ? l.zh_title : l.title;
      list.push({
        kind: 'lab',
        id: l.id,
        label: title,
        sub: `${lang === 'zh' ? '验证实验' : 'Lab'} · ${configLabel(l.category, lang)} · ${configLabel(l.verdict, lang)}`,
        searchText: `${l.id} ${l.title} ${l.zh_title} ${l.category}`,
      });
    }
    for (const o of index.optimizers) {
      list.push({
        kind: 'optimizer',
        id: o,
        label: o,
        sub: lang === 'zh' ? '优化器几何对比' : 'Optimizer shootout',
        searchText: `optimizer ${o}`,
      });
    }
    for (const r of index.rules) {
      const zhRule = (r as { zh_rule?: string }).zh_rule;
      list.push({
        kind: 'rule',
        id: String(r.rank ?? r.domain),
        label: `#${r.rank ?? '—'} · ${lang === 'zh' && r.zh_domain ? r.zh_domain : r.domain}`,
        sub: (lang === 'zh' && zhRule ? zhRule : r.rule).slice(0, 76),
        searchText: `${r.domain} ${r.zh_domain} ${r.rule} ${zhRule ?? ''}`,
      });
    }
    return list;
  }, [index, lang]);

  const kindLabel = (kind: PaletteHit['kind']): string => {
    if (lang !== 'zh') return kind;
    switch (kind) {
      case 'preset': return '预设';
      case 'suite': return '消融';
      case 'lab': return '实验';
      case 'optimizer': return '优化器';
      case 'rule': return '规则';
    }
  };

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items.slice(0, 20);
    const scored: Array<{ score: number; item: PaletteHit }> = [];
    for (const item of items) {
      if (!fuzzyMatch(q, item.searchText)) continue;
      const idLow = item.id.toLowerCase();
      const lblLow = item.label.toLowerCase();
      const txtLow = item.searchText.toLowerCase();
      let score = 10;
      if (idLow === q || lblLow === q) score = 0;
      else if (idLow.startsWith(q) || lblLow.startsWith(q)) score = 1;
      else if (idLow.includes(q) || lblLow.includes(q)) score = 2;
      else if (txtLow.includes(q)) score = 3;
      scored.push({ score, item });
    }
    scored.sort((a, b) => a.score - b.score || a.item.label.length - b.item.label.length);
    return scored.slice(0, 24).map((s) => s.item);
  }, [items, query]);

  useEffect(() => {
    if (open) {
      setQuery('');
      setCursor(0);
      window.setTimeout(() => inputRef.current?.focus(), 0);
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const activeEl = document.getElementById(`${listboxId}-${cursor}`);
    activeEl?.scrollIntoView({ block: 'nearest' });
  }, [cursor, listboxId, open]);

  const activeItem = filtered[cursor];

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setCursor((c) => (filtered.length ? (c + 1) % filtered.length : 0));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setCursor((c) => (filtered.length ? (c - 1 + filtered.length) % filtered.length : 0));
    } else if (e.key === 'Enter' && activeItem) {
      e.preventDefault();
      onPick(activeItem);
      onClose();
    }
  };

  return (
    <DialogShell
      open={open}
      onClose={onClose}
      ariaLabel={lang === 'zh' ? '快速搜索实验台' : 'Search Workbench'}
      backdropClassName="dialog-backdrop palette-backdrop"
      dialogClassName="palette-card"
    >
      <div className="palette-input-row">
        <svg
          width={14}
          height={14}
          viewBox="0 0 16 16"
          fill="none"
          aria-hidden="true"
          style={{ flexShrink: 0, color: 'var(--muted)' }}
        >
          <circle cx="7" cy="7" r="4.8" stroke="currentColor" strokeWidth="1.5" />
          <path d="M10.7 10.7L14 14" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
        <input
          ref={inputRef}
          type="search"
          role="combobox"
          aria-label={t(lang, 'searchShortcutHint')}
          aria-expanded={open}
          aria-controls={listboxId}
          aria-activedescendant={activeItem ? `${listboxId}-${cursor}` : undefined}
          placeholder={t(lang, 'searchShortcutHint')}
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setCursor(0);
          }}
          onKeyDown={handleKeyDown}
          className="palette-search-input"
          style={{ flex: 1, border: 0, background: 'transparent', fontSize: 14, color: 'var(--ink-strong)' }}
        />
        <span className="kbd-hint">Esc</span>
      </div>
      <div id={listboxId} role="listbox" className="palette-results">
        {!index && (
          <div className="empty-state">
            {lang === 'zh' ? '索引加载中...' : 'Loading search index...'}
          </div>
        )}
        {index && filtered.length === 0 && (
          <div className="empty-state">{t(lang, 'noResults')}</div>
        )}
        {filtered.map((item, idx) => (
          <div
            key={`${item.kind}-${item.id}-${idx}`}
            id={`${listboxId}-${idx}`}
            role="option"
            tabIndex={-1}
            aria-selected={idx === cursor}
            className={`palette-item ${idx === cursor ? 'selected' : ''}`}
            onMouseEnter={() => setCursor(idx)}
            onClick={() => {
              onPick(item);
              onClose();
            }}
          >
            <div style={{ minWidth: 0 }}>
              <div style={{ fontWeight: 600, fontSize: 13.5, color: 'var(--ink-strong)' }}>{item.label}</div>
              <div style={{ fontSize: 12, color: 'var(--muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {item.sub}
              </div>
            </div>
            <span className="pill mono">{kindLabel(item.kind)}</span>
          </div>
        ))}
      </div>
      <div
        className="mono"
        style={{
          padding: '7px 12px',
          borderTop: '1px solid var(--line)',
          background: 'var(--surface-tint)',
          fontSize: 11.5,
          color: 'var(--muted)',
          display: 'flex',
          justifyContent: 'space-between',
          gap: 8,
        }}
      >
        <span>{lang === 'zh' ? '↑↓ 导航 · ↵ 打开 · Esc 关闭' : '↑↓ Navigate · ↵ Open · Esc Close'}</span>
        <span>{filtered.length} {lang === 'zh' ? '项结果' : 'matches'}</span>
      </div>
    </DialogShell>
  );
};
