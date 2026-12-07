import React from 'react';
import type { Lang } from '../lib/types';
import { t } from '../lib/i18n';

export type EpistemicKind = 'measured' | 'analytical' | 'synthetic' | 'open';

interface EpistemicBadgeProps {
  kind: EpistemicKind;
  lang: Lang;
  detail?: string;
}

export const EpistemicBadge: React.FC<EpistemicBadgeProps> = ({ kind, lang, detail }) => {
  const toneClass =
    kind === 'measured'
      ? 'ok'
      : kind === 'analytical'
        ? 'info'
        : kind === 'synthetic'
          ? 'warn'
          : 'open';

  const label =
    kind === 'measured'
      ? t(lang, 'epistemicMeasured')
      : kind === 'analytical'
        ? t(lang, 'epistemicAnalytical')
        : kind === 'synthetic'
          ? t(lang, 'epistemicSynthetic')
          : t(lang, 'epistemicOpen');

  return (
    <span className={`status-badge ${toneClass}`} title={detail ?? label}>
      {detail ? `${label} · ${detail}` : label}
    </span>
  );
};

export const EpistemicLegend: React.FC<{ lang: Lang }> = ({ lang }) => {
  const items: Array<{ kind: EpistemicKind; cls: string; en: string; zh: string }> = [
    {
      kind: 'measured',
      cls: 'epistemic-measured',
      en: 'Measured (T0-v2 CPU runs)',
      zh: '实测（T0-v2 CPU 基准）',
    },
    {
      kind: 'analytical',
      cls: 'epistemic-analytical',
      en: 'Analytical (FakeTensor / Roofline)',
      zh: '解析审计（FakeTensor / Roofline）',
    },
    {
      kind: 'synthetic',
      cls: 'epistemic-synthetic',
      en: 'Synthetic Reference (No extrapolation)',
      zh: '合成参考（禁止跨尺度外推）',
    },
    {
      kind: 'open',
      cls: 'epistemic-open',
      en: 'Open Cluster Cell (Unclaimed / Awaiting GPU)',
      zh: '开放集群单元（未跑 / 待实测）',
    },
  ];
  return (
    <div className="epistemic-legend" role="note" aria-label={lang === 'zh' ? '四级证据图例' : 'Four-tier epistemic legend'}>
      {items.map((item) => (
        <span key={item.kind} className={`epistemic-chip ${item.cls}`}>
          <span>{lang === 'zh' ? item.zh : item.en}</span>
        </span>
      ))}
    </div>
  );
};
