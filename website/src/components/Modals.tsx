import React from 'react';
import { DialogShell } from './DialogShell';
import { docsUrl } from '../lib/routes';
import type { ArenaCard, Lang } from '../lib/types';
import { t, localizeTerm } from '../lib/i18n';
import { fmtCount, fmtFlops } from '../lib/math';

interface ProtocolModalProps {
  open: boolean;
  fingerprint?: string;
  preset?: string;
  scope: string;
  lang: Lang;
  onClose: () => void;
}

export const ProtocolModal: React.FC<ProtocolModalProps> = ({
  open,
  fingerprint,
  preset,
  scope,
  lang,
  onClose,
}) => {
  const title = lang === 'zh' ? 'TinyArch Lab 等算力公平评测协议' : 'TinyArch Lab Fair Compute-Matched Protocol';

  return (
    <DialogShell open={open} ariaLabel={title} onClose={onClose}>
      <div className="card-head">
        <div>
          <h2 className="card-title">{title}</h2>
          {fingerprint && <div className="mono card-sub" title={fingerprint}>{preset} · #{fingerprint.slice(0, 16)}</div>}
        </div>
        <button type="button" className="btn btn-sm" onClick={onClose} aria-label={t(lang, 'closeWord')}>
          ×
        </button>
      </div>

      <ul className="prose-list" style={{ marginBottom: 14, fontSize: 13.5 }}>
        <li>
          {lang === 'zh'
            ? '等算力准入门槛：所有主干架构校准后需满足 1% 预检（受控消融套件为 1.5%）与 2% 累计 FLOPs 偏差约束。'
            : 'Compute admission: IsoFLOP runs calibrate width dimensions within 1% preflight (1.5% for ablation arms) and 2% cumulative FLOPs bounds.'}
        </li>
        <li>
          {lang === 'zh'
            ? '协议合规性 vs 相对性能分离：每条运行分别标注「协议合规状态」与「相对锚点检验结论（ANCHOR / SUPERIOR / WITHIN_NOISE / INFERIOR）」。'
            : 'Protocol validity decoupled from vs-anchor effect: every run reports protocol admission independently from ANCHOR / SUPERIOR / WITHIN_NOISE / INFERIOR.'}
        </li>
        <li>
          {lang === 'zh'
            ? '三维度对照汇报与种子聚簇标准误：同步展示总参数、激活参数与每 Token KV 开销，并在 seed 级别计算配对自助 95% 置信区间。'
            : 'Triple alignment & seed-clustered SE: total/active params and KV/state bytes are reported beside paired bootstrap 95% CIs over CRN seeds.'}
        </li>
        <li>
          {lang === 'zh'
            ? '训练-推理一致性检查：线性与分块递归算子要求 FP32 前向最大绝对误差 < 1e-4，并同步检验批不变性与角色权重范数。'
            : 'Train-infer parity & per-role telemetry: chunkwise vs recurrent checks enforce FP32 max_abs_diff < 1e-4 plus role-grouped Frobenius tracking.'}
        </li>
      </ul>

      <div className="surface-inset" style={{ fontSize: 12.5, color: 'var(--muted)', marginBottom: 14 }}>
        {scope}
      </div>

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
        <a className="btn btn-secondary" href={docsUrl(lang, 'protocol/overview/')}>
          {lang === 'zh' ? '完整协议文档 ↗' : 'Full Protocol Docs ↗'}
        </a>
        <button type="button" className="btn-primary" onClick={onClose}>
          {t(lang, 'closeWord')}
        </button>
      </div>
    </DialogShell>
  );
};

interface DisclosureModalProps {
  card: ArenaCard | null;
  lang: Lang;
  onClose: () => void;
  onOpenDrawer: (presetName: string) => void;
}

export const DisclosureModal: React.FC<DisclosureModalProps> = ({
  card,
  lang,
  onClose,
  onOpenDrawer,
}) => {
  const title = card?.title ?? (lang === 'zh' ? '参评披露卡' : 'Disclosure Card');

  return (
    <DialogShell open={Boolean(card)} ariaLabel={title} onClose={onClose}>
      {card && (
        <>
          <div className="card-head">
            <div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 6 }}>
                <span className="status-badge info">{card.tier}</span>
                <span className="status-badge ok">{localizeTerm(card.status, lang)}</span>
                <span className="status-badge info">{card.humanInvolvement}</span>
              </div>
              <h2 className="card-title">{card.title}</h2>
              <div className="mono card-sub">
                {card.methodId} · #{card.modelHash.slice(0, 12)} · {lang === 'zh' ? '协议' : 'protocol'} #{card.protocolHash.slice(0, 12)}
              </div>
            </div>
            <button type="button" className="btn btn-sm" onClick={onClose} aria-label={t(lang, 'closeWord')}>
              ×
            </button>
          </div>

          <p style={{ margin: '0 0 12px', fontSize: 13.5 }}>{card.noveltySummary}</p>

          <div className="kv-grid" style={{ marginBottom: 14 }}>
            <div className="kv-item">
              <span>{t(lang, 'flopsPerTok')}</span>
              <strong className="mono">{fmtFlops(card.verificationMetrics.flops_per_token)}</strong>
            </div>
            <div className="kv-item">
              <span>{t(lang, 'paramsTotal')}</span>
              <strong className="mono">{fmtCount(card.verificationMetrics.params_total)}</strong>
            </div>
            <div className="kv-item">
              <span>{lang === 'zh' ? '筛选信号' : 'Selection Signal'}</span>
              <strong className="mono">{card.selectionSignal}</strong>
            </div>
            <div className="kv-item">
              <span>{lang === 'zh' ? '候选 / 正式尝试' : 'Candidates / Formal'}</span>
              <strong className="mono">{card.candidatesTrained} / {card.formalAttempts}</strong>
            </div>
          </div>

          <div className="scope-banner warn" style={{ marginBottom: 14 }}>
            <strong>{lang === 'zh' ? '边界提示：' : 'Caveat:'}</strong> {card.designCaveat}
          </div>

          <div className="kv-grid" style={{ marginBottom: 16 }}>
            {Object.entries(card.artifacts ?? {}).map(([k, v]) => (
              <div key={k} className="kv-item">
                <span>{lang === 'zh' ? `产物:${k}` : `artifact:${k}`}</span>
                <strong className="mono" style={{ fontSize: 12 }}>{v ?? (lang === 'zh' ? '无' : 'none')}</strong>
              </div>
            ))}
          </div>

          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => {
                onClose();
                onOpenDrawer(card.methodId);
              }}
            >
              {lang === 'zh' ? '打开架构档案' : 'Open Dossier'}
            </button>
            <button type="button" className="btn-primary" onClick={onClose}>
              {t(lang, 'closeWord')}
            </button>
          </div>
        </>
      )}
    </DialogShell>
  );
};
