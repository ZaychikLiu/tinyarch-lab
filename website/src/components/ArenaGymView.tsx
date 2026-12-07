import React, { useState } from 'react';
import { docsUrl } from '../lib/routes';
import type { ArenaCard, Lang, VerticalTracks } from '../lib/types';
import { t, localizeTerm } from '../lib/i18n';
import { fmtCount, fmtFlops, fmtNum, fmtPct } from '../lib/math';

interface ArenaGymViewProps {
  cards: ArenaCard[];
  verticalTracks: VerticalTracks;
  lang: Lang;
  embedded?: boolean;
  onSelectCard: (card: ArenaCard) => void;
  onOpenDrawer: (presetName: string) => void;
}

const GYM_TOOLS = [
  {
    name: 'list_methods',
    summaryEn: 'Enumerate canonical presets + discovered external TINYARCH_LAB_METHOD_PATHS plugins without importing plugin code.',
    summaryZh: '列出全部规范预设与外部 TINYARCH_LAB_METHOD_PATHS 插件，且发现阶段不执行任何插件代码。',
    sample: '{"command":"list_methods"}',
  },
  {
    name: 'audit_candidate',
    summaryEn: 'Verify unknown_ops == {}, causal suffix invariance (tol <= 1e-5), gradient finiteness, and exact FLOPs/tok.',
    summaryZh: '审计 unknown_ops == {}、因果后缀无关性（<= 1e-5）、梯度有限性与精确每 token FLOPs。',
    sample: '{"command":"audit_candidate","preset":"attnres_canon_abcd"}',
  },
  {
    name: 'calibrate_candidate',
    summaryEn: 'Adjust width / d_ff to match the protocol anchor within 1% preflight FLOPs error across supported optimizers.',
    summaryZh: '在支持的优化器核算下校准模型宽度/d_ff，使预检 FLOPs 偏差控制在 1% 以内。',
    sample: '{"command":"calibrate_candidate","preset":"kda","optimizer":"muon_hybrid"}',
  },
  {
    name: 'submit_candidate_run',
    summaryEn: 'Run 1–8 bounded AdamW steps inside ExecutionSandbox (isolated TINYARCH_LAB_METHOD_PATHS), score dev_bpb, debit BudgetLedger, sign HMAC receipt.',
    summaryZh: '在隔离子进程沙箱内执行 1–8 步有界训练，计算 dev_bpb，扣减 BudgetLedger 预算并生成 HMAC 凭据。',
    sample: '{"command":"submit_candidate_run","preset":"dense_gqa","steps":2,"validate_gates":true}',
  },
  {
    name: 'verify_evidence',
    summaryEn: 'Cryptographically verify tinyarch-lab-gym-evidence-v1 HMAC-SHA256 signature and canonical payload digest.',
    summaryZh: '密码学校验 tinyarch-lab-gym-evidence-v1 的 HMAC-SHA256 签名与规范化载荷摘要。',
    sample: '{"command":"verify_evidence","signed_bundle":{"schema":"tinyarch-lab-gym-evidence-v1"}}',
  },
  {
    name: 'get_budget',
    summaryEn: 'Inspect remaining compute FLOPs and run slots reserved in BudgetLedger.',
    summaryZh: '查询当前 BudgetLedger 剩余可用算力 FLOPs 与最大运行次数配额。',
    sample: '{"command":"get_budget"}',
  },
  {
    name: 'list_runs',
    summaryEn: 'List recorded candidate runs from the SQLite campaign ledger with optional status filter.',
    summaryZh: '从 SQLite 实验账本查询已记录候选运行列表，支持按状态与数量筛选。',
    sample: '{"command":"list_runs","status":"completed","limit":10}',
  },
  {
    name: 'compare_against_noise_floor',
    summaryEn: 'Test whether candidate scores clear the baseline run noise floor at a configured z-threshold.',
    summaryZh: '按给定 z 阈值检验候选分数是否显著高于（或低于）基线噪声基底。',
    sample: '{"command":"compare_against_noise_floor","candidate_scores":[3.02],"baseline_scores":[3.12,3.14],"z_threshold":2.0}',
  },
] as const;

const PRINCIPLES = [
  ['01', 'One training contract', '一视同仁的训练契约', 'Identical dataset revision, tokenizer, seed, and ±1%/±2% compute admission for humans and agents.', '人类研究者与 Coding Agent 共用同一数据版本、词表、种子与 ±1%/±2% 算力准入红线。'],
  ['02', 'Free search, disclosed', '自由探索，完整披露', 'Any search budget and LLM tooling allowed on training/dev splits, fully disclosed on the entry card.', '允许使用任意搜索工具与大模型迭代架构，但必须在披露卡中完整说明过程与信号。'],
  ['03', 'Validation reserved', '验证集与基准隔离', 'Candidates must be selected strictly on train loss or dev BPB; final benchmarks stay reserved.', '搜索过程仅允许参考 train loss 或 dev BPB，禁止在候选迭代期直接刷验证集/基准。'],
  ['04', 'Signed & auditable', '密码学签名可审计', 'Submissions include config/source fingerprints, cost proofs, and HMAC receipts from ExecutionSandbox.', '提交记录附带配置与源码指纹、成本凭证及 ExecutionSandbox 出具的 HMAC 签章。'],
] as const;

const LEVELS = [
  ['L0', 'No intervention', 'Fully autonomous exploration, implementation & self-verification after prompt', '仅给任务后零人工干预，全自主探索与校验'],
  ['L1', 'Task specification', 'Human sets task scope & constraints; architecture proposed by autonomous agent', '人类仅撰写任务与约束说明，模型结构由 Agent 独立提出'],
  ['L2', 'Guided iteration', 'Human-agent collaboration on hypotheses, hyperparameters, or debugging', '人机协同多轮审查思路、修改超参或调试错误'],
  ['L3', 'Direct implementation', 'Human authored code directly or historical run without full agent trace', '人工直接编写代码，或历史工作未能完整记录过程'],
] as const;

const ISOLATION_TIERS = [
  ['subprocess_rlimit', 'Cross-platform limits', '跨平台资源限额', 'CPU, FSIZE, NOFILE & RLIMIT_AS (Linux) bounds for trusted local code.', '面向可信本地代码的 CPU、FSIZE、NOFILE 与 Linux RLIMIT_AS 资源限额。'],
  ['bwrap', 'Linux namespace', 'Linux 命名空间隔离', 'Unprivileged Bubblewrap read-only runtime binds + private workspace.', '非特权 Bubblewrap 只读运行绑定与隔离工作区。'],
  ['Landlock ABI', 'Probe only (not enforced)', '仅内核探针（未强制实施）', 'Capability probe in tinyarch_lab/gym/isolation.py only; bwrap/Docker provide real FS isolation.', '仅探测内核 ABI 支持，不作隔离器兜底；文件隔离依赖 bwrap / Docker。'],
  ['Docker', 'Non-root container', '非 root 容器沙箱', 'Hardened UID 65532, --network=none, --read-only & tinyarch_lab/gym/Dockerfile.', '硬化非 root 容器（UID 65532、禁网、只读文件系统）。'],
] as const;

export const ArenaGymView: React.FC<ArenaGymViewProps> = ({
  cards,
  verticalTracks,
  lang,
  embedded = false,
  onSelectCard,
  onOpenDrawer,
}) => {
  const [selectedTool, setSelectedTool] = useState<string>(GYM_TOOLS[3].name);
  const activeTool = GYM_TOOLS.find((g) => g.name === selectedTool) ?? GYM_TOOLS[0];
  const gymDemo = verticalTracks.gym_demo;
  const beforeObj = (gymDemo.budget_before ?? {}) as Record<string, unknown>;
  const afterObj = (gymDemo.budget_after ?? {}) as Record<string, unknown>;
  const beforeFlops = Number(beforeObj.total_flops ?? 1e12);
  const spentFlops = Number(afterObj.spent_flops ?? NaN);
  const rawAvail = afterObj.available_flops ?? afterObj.remaining_flops;
  const remainingFlops = Number.isFinite(Number(rawAvail))
    ? Number(rawAvail)
    : Number.isFinite(spentFlops)
      ? Math.max(0, beforeFlops - spentFlops)
      : beforeFlops;
  const usedPct = beforeFlops > 0 ? Math.min(100, Math.max(0, ((beforeFlops - remainingFlops) / beforeFlops) * 100)) : 0;

  const content = (
    <>
      {!embedded && (
        <div className="section-head">
          <div>
            <div className="section-eyebrow">{t(lang, 'arenaEyebrow')}</div>
            <h1>
              {t(lang, 'arenaTitlePrefix')}
              <em>{t(lang, 'arenaTitleEm')}</em>
            </h1>
            <p className="section-desc">{t(lang, 'arenaDesc')}</p>
          </div>
          <a
            className="btn-secondary"
            href={docsUrl(lang, "arena/overview/")}
          >
            {t(lang, 'ctaDocs')}
          </a>
        </div>
      )}

      {/* 4 Governance Principles */}
      <div className="four-col" style={{ marginBottom: 18 }}>
        {PRINCIPLES.map(([num, enTitle, zhTitle, enText, zhText]) => (
          <div key={num} className="card" style={{ padding: 15 }}>
            <div className="mono" style={{ fontSize: 12, fontWeight: 700, color: 'var(--purple)', marginBottom: 4 }}>
              {num}
            </div>
            <strong style={{ fontSize: 14.5, color: 'var(--ink-strong)', display: 'block', marginBottom: 5 }}>
              {lang === 'zh' ? zhTitle : enTitle}
            </strong>
            <p style={{ margin: 0, fontSize: 12.5, color: 'var(--ink-soft)' }}>
              {lang === 'zh' ? zhText : enText}
            </p>
          </div>
        ))}
      </div>

      {/* Live Arena Disclosure Cards */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
          <div>
            <h2 className="card-title">
              {lang === 'zh' ? '公开竞技场披露条目' : 'Arena Entries & Disclosure Ledger'} ({cards.length})
            </h2>
            <div style={{ fontSize: 12.5, color: 'var(--muted)' }}>
              {lang === 'zh'
                ? '所有条目来自 results/arena/*.json；当前展示 T0 成本审计基准与介入等级。'
                : 'Backed by immutable files under results/arena/*.json with config/protocol hashes & honest verification tier.'}
            </div>
          </div>
          <span className="status-badge info">
            {lang === 'zh' ? '数据结构' : 'schema'}: {cards[0]?.schema ?? 'tinyarch-lab-arena-card-v2'}
          </span>
        </div>

        <div className="two-col">
          {cards.map((card) => {
            const vm = card.verificationMetrics as Record<string, unknown>;
            const devBpb = typeof vm.dev_bpb === 'number' ? vm.dev_bpb : null;
            const mqar = typeof vm.mqar_acc === 'number' ? vm.mqar_acc : null;
            return (
              <article key={card.id} className="surface-inset" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ flex: 1 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10, marginBottom: 8 }}>
                    <div>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 6 }}>
                        <span className="status-badge open">{card.tier}</span>
                        <span className="status-badge ok">{localizeTerm(card.status, lang)}</span>
                        <span className="status-badge info">{card.humanInvolvement}</span>
                      </div>
                      <h3 style={{ margin: 0, fontSize: 16, color: 'var(--ink-strong)' }}>{card.title}</h3>
                      <div className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
                        {card.methodId} · #{card.modelHash.slice(0, 10)}
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => onSelectCard(card)}
                    >
                      {t(lang, 'arenaOpenDisclosure')} ↗
                    </button>
                  </div>

                  <p style={{ margin: '6px 0 10px', fontSize: 13, color: 'var(--ink-soft)' }}>
                    {card.noveltySummary}
                  </p>

                  <div className="kv-grid">
                    <div className="kv-item">
                      <span>{t(lang, 'flopsPerTok')}</span>
                      <strong>{fmtFlops(card.verificationMetrics.flops_per_token)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'paramsTotal')}</span>
                      <strong>{fmtCount(card.verificationMetrics.params_total)}</strong>
                    </div>
                    {devBpb !== null && (
                      <div className="kv-item">
                        <span>{lang === 'zh' ? '开发集 BPB' : 'Dev BPB'}</span>
                        <strong className="mono">{fmtNum(devBpb, 4)}</strong>
                      </div>
                    )}
                    {mqar !== null && (
                      <div className="kv-item">
                        <span>{t(lang, 'mqarAcc')}</span>
                        <strong className="mono">{fmtPct(mqar, 1)}</strong>
                      </div>
                    )}
                  </div>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap', paddingTop: 4, borderTop: '1px solid var(--line)' }}>
                  <span style={{ fontSize: 12, color: 'var(--muted)' }}>
                    {lang === 'zh' ? '验证：' : 'verification:'} <span className="mono">{localizeTerm(card.verification, lang)}</span>
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => onOpenDrawer(card.methodId)}
                  >
                    {t(lang, 'detailsWord')}
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      </div>

      {/* L0-L3 Human Involvement + Signed Gym Explorer */}
      <div className="two-col">
        <div className="card">
          <h2 className="card-title" style={{ marginBottom: 10 }}>
            {lang === 'zh' ? '人工介入等级（L0–L3）' : 'Human Involvement Taxonomy (L0–L3)'}
          </h2>
          <div style={{ display: 'grid', gap: 8 }}>
            {LEVELS.map(([code, en, enDesc, zhDesc]) => (
              <div key={code} className="kv-item" style={{ flexDirection: 'row', gap: 10, alignItems: 'flex-start' }}>
                <span className="status-badge info" style={{ minWidth: 36, justifyContent: 'center' }}>{code}</span>
                <div>
                  <strong style={{ marginTop: 0, fontSize: 13 }}>{lang === 'zh' ? ({ L0: '无人工介入', L1: '任务设定', L2: '引导迭代', L3: '直接实现' }[code]) : en}</strong>
                  <div style={{ fontSize: 12, color: 'var(--muted)' }}>
                    {lang === 'zh' ? zhDesc : cards[0]?.humanInvolvementLevels?.[code] ?? enDesc}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 10 }}>
            <h2 className="card-title">
              {t(lang, 'arenaGymHeading')}
            </h2>
            <span className={`status-badge ${gymDemo.evidence_verified ? 'ok' : 'warn'}`}>
              {gymDemo.evidence_verified
                ? (lang === 'zh' ? 'HMAC 验签已通过' : 'HMAC Verified')
                : (lang === 'zh' ? 'HMAC 待验签' : 'HMAC Unverified')}
            </span>
          </div>

          <div className="chip-list" style={{ marginBottom: 10 }}>
            {GYM_TOOLS.map((g) => (
              <button
                key={g.name}
                type="button"
                className={`suite-chip mono ${selectedTool === g.name ? 'active' : ''}`}
                onClick={() => setSelectedTool(g.name)}
              >
                {g.name}()
              </button>
            ))}
          </div>

          <p style={{ margin: '0 0 10px', fontSize: 13, color: 'var(--ink-soft)' }}>
            {lang === 'zh' ? activeTool.summaryZh : activeTool.summaryEn}
          </p>

          <pre className="code-block">{activeTool.sample}</pre>

          <div style={{ marginTop: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: 'var(--muted)', marginBottom: 4 }}>
              <span>{lang === 'zh' ? 'BudgetLedger 冒烟记录' : 'BudgetLedger smoke trace'}</span>
              <span className="mono">{usedPct.toFixed(4)}% {lang === 'zh' ? '已消耗' : 'consumed'} ({localizeTerm(gymDemo.status, lang)})</span>
            </div>
            <div style={{ width: '100%', height: 8, borderRadius: 999, background: 'var(--surface-subtle)', overflow: 'hidden' }}>
              <div style={{ width: `${Math.max(3, usedPct)}%`, height: '100%', background: 'var(--sage)' }} />
            </div>
          </div>

          <div className="two-col" style={{ marginTop: 14, gap: 8 }}>
            {ISOLATION_TIERS.map(([tier, enTitle, zhTitle, enDesc, zhDesc]) => (
              <div key={tier} className="kv-item" style={{ padding: '8px 10px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                  <span className="mono" style={{ fontSize: 12, fontWeight: 700, color: 'var(--purple)' }}>{tier}</span>
                  <span style={{ fontSize: 11, color: 'var(--muted)' }}>{lang === 'zh' ? zhTitle : enTitle}</span>
                </div>
                <div style={{ fontSize: 11.5, color: 'var(--ink-soft)', marginTop: 3 }}>
                  {lang === 'zh' ? zhDesc : enDesc}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </>
  );

  return embedded ? <div>{content}</div> : <section className="section-block">{content}</section>;
};
