import { useStepReplay } from '../lib/useStepReplay';
import React, { useId, useState } from 'react';
import type { Lang } from '../lib/types';

export type StudioMode =
  | 'linear_vs_attn'
  | 'deltanet'
  | 'mla'
  | 'looped'
  | 'hybrid_stack'
  | 'sparse_mask'
  | 'moe_routing'
  | 'residual_streams';

type SparseKind = 'dense' | 'swa' | 'nsa' | 'dsa' | 'chunked';
type HybridPattern = '3_1_gdn' | '3_1_kda_mla' | '5_1_swa';
type MoeRouteKind = 'aux_free' | 'expert_choice';
type ResidualKind = 'prenorm' | 'mhc' | 'block_attnres';

interface MechanismStudioProps {
  lang: Lang;
}

function isSparseCellActive(kind: SparseKind, q: number, k: number): boolean {
  if (k > q) return false;
  if (kind === 'dense') return true;
  if (kind === 'swa') return q - k <= 2;
  if (kind === 'chunked') return Math.floor(q / 2) === Math.floor(k / 2) || k % 2 === 0;
  if (kind === 'nsa') return q - k <= 1 || k === 0 || k % 3 === 0;
  // dsa top-k (anchor + recent + deterministic content-proxy key)
  if (q - k <= 1 || k === 0) return true;
  return (q * 3 + k * 5) % 4 === 0;
}

export const MechanismStudio: React.FC<MechanismStudioProps> = ({ lang }) => {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const [sim, setSim] = useState<StudioMode>('linear_vs_attn');
  const [hybridPattern, setHybridPattern] = useState<HybridPattern>('3_1_gdn');
  const [sparseKind, setSparseKind] = useState<SparseKind>('dsa');
  const [moeKind, setMoeKind] = useState<MoeRouteKind>('aux_free');
  const [residualKind, setResidualKind] = useState<ResidualKind>('mhc');
  const { activeStepIdx: step, setStepIdx: setStep, playing, setPlaying } = useStepReplay(8, 680, true, true, 3);

  const T = step + 1;
  const haltMass = Array.from({ length: 8 }, (_, i) => Math.min(1, (i + 1) * 0.16));

  // Hybrid stack 8 layers (layer 1..8)
  const hybridLayers = Array.from({ length: 8 }, (_, idx) => {
    const l = idx + 1;
    if (hybridPattern === '5_1_swa') {
      const isGlobal = l === 6;
      return { layer: l, isGlobal, label: isGlobal ? 'Full GQA' : 'SWA', kvPct: isGlobal ? 92 : 24, statePct: isGlobal ? 0 : 12 };
    }
    const isGlobal = l % 4 === 0;
    if (hybridPattern === '3_1_kda_mla') {
      return { layer: l, isGlobal, label: isGlobal ? 'MLA (NoPE)' : 'KDA O(1)', kvPct: isGlobal ? 28 : 0, statePct: isGlobal ? 0 : 68 };
    }
    return { layer: l, isGlobal, label: isGlobal ? 'Full GQA' : 'GDN O(1)', kvPct: isGlobal ? 92 : 0, statePct: isGlobal ? 0 : 62 };
  });

  // Sparse mask active cell stats across lower triangle (36 causal pairs)
  const causalPairs = 36;
  let activePairs = 0;
  for (let q = 0; q < 8; q++) {
    for (let k = 0; k <= q; k++) {
      if (isSparseCellActive(sparseKind, q, k)) activePairs++;
    }
  }
  const sparsityPct = ((1 - activePairs / causalPairs) * 100).toFixed(1);

  // MoE deterministic routing history over steps 0..7
  const moeSelectedFor = (tIdx: number): [number, number] => {
    if (moeKind === 'aux_free') {
      const a = (tIdx * 3 + 1) % 8;
      const b = (tIdx * 3 + 5) % 8;
      return [a, b === a ? (a + 1) % 8 : b];
    }
    // Expert choice balances load evenly across 8 experts
    return [tIdx % 8, (tIdx + 4) % 8];
  };
  const currentExperts = moeSelectedFor(step);
  const expertLoad = Array.from({ length: 8 }, (_, e) => {
    let hits = 0;
    for (let s = 0; s <= step; s++) {
      const [e1, e2] = moeSelectedFor(s);
      if (e1 === e || e2 === e) hits++;
    }
    return hits;
  });

  const tabs: Array<[StudioMode, string]> = [
    ['linear_vs_attn', lang === 'zh' ? 'KV 缓存 vs 状态' : 'KV Cache vs State'],
    ['deltanet', lang === 'zh' ? 'Householder 增量' : 'Householder Delta'],
    ['mla', lang === 'zh' ? 'MLA 潜变量吸收' : 'MLA Latent Absorb'],
    ['looped', lang === 'zh' ? '循环停止质量' : 'Looped Halting'],
    ['hybrid_stack', lang === 'zh' ? '混合 8 层堆叠' : 'Hybrid 8-Layer Stack'],
    ['sparse_mask', lang === 'zh' ? '8×8 稀疏掩码' : '8×8 Sparse Mask'],
    ['moe_routing', lang === 'zh' ? 'MoE 路由负载' : 'MoE Routing'],
    ['residual_streams', lang === 'zh' ? '残差流编织' : 'Residual Streams'],
  ];

  const tabIndex = tabs.findIndex(([id]) => id === sim);
  const handleTabKeyDown = (e: React.KeyboardEvent) => {
    if (tabs.length < 2) return;
    let next = -1;
    if (e.key === 'ArrowRight') next = (tabIndex + 1) % tabs.length;
    else if (e.key === 'ArrowLeft') next = (tabIndex - 1 + tabs.length) % tabs.length;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = tabs.length - 1;
    if (next >= 0) {
      e.preventDefault();
      const target = tabs[next]!;
      setSim(target[0]);
      document.getElementById(`${uid}-tab-${target[0]}`)?.focus();
    }
  };

  return (
    <div>
      <div className="sub-toolbar" style={{ marginTop: 12 }}>
        <div
          className="seg-group"
          role="tablist"
          aria-label={lang === 'zh' ? '机制模拟' : 'Mechanism simulation'}
          onKeyDown={handleTabKeyDown}
        >
          {tabs.map(([id, label]) => (
            <button
              key={id}
              id={`${uid}-tab-${id}`}
              type="button"
              role="tab"
              aria-selected={sim === id}
              aria-controls={`${uid}-panel`}
              tabIndex={sim === id ? 0 : -1}
              className={`seg-btn ${sim === id ? 'active' : ''}`}
              onClick={() => setSim(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <button type="button" className="btn-secondary" onClick={() => setPlaying((v) => !v)}>
            {playing ? (lang === 'zh' ? '暂停' : 'Pause') : (lang === 'zh' ? '播放' : 'Play')}
          </button>
          <input
            type="range"
            min={0}
            max={7}
            value={step}
            onChange={(e) => {
              setPlaying(false);
              setStep(Number(e.target.value));
            }}
            style={{ width: 130, accentColor: 'var(--blue)' }}
            aria-label={lang === 'zh' ? '机制模拟步骤' : 'Mechanism simulation step'}
          />
          <span className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
            {sim === 'hybrid_stack' ? `L=${T}` : `t=${T}`}
          </span>
        </div>
      </div>

      {sim === 'hybrid_stack' && (
        <div className="chip-list" style={{ marginBottom: 10 }}>
          {([
            ['3_1_gdn', '3:1 GDN + GQA'],
            ['3_1_kda_mla', '3:1 KDA + MLA'],
            ['5_1_swa', '5:1 SWA + Full'],
          ] as Array<[HybridPattern, string]>).map(([id, label]) => (
            <button
              key={id}
              type="button"
              aria-pressed={hybridPattern === id}
              className={`suite-chip mono ${hybridPattern === id ? 'active' : ''}`}
              onClick={() => setHybridPattern(id)}
            >
              {label}
            </button>
          ))}
        </div>
      )}

      {sim === 'sparse_mask' && (
        <div className="chip-list" style={{ marginBottom: 10, alignItems: 'center' }}>
          {([
            ['dense', 'Dense'],
            ['swa', 'SWA (w=3)'],
            ['nsa', 'NSA'],
            ['dsa', 'DSA Top-K'],
            ['chunked', 'Chunked'],
          ] as Array<[SparseKind, string]>).map(([id, label]) => (
            <button
              key={id}
              type="button"
              aria-pressed={sparseKind === id}
              className={`suite-chip mono ${sparseKind === id ? 'active' : ''}`}
              onClick={() => setSparseKind(id)}
            >
              {label}
            </button>
          ))}
          <span className="status-badge info mono">
            {activePairs}/{causalPairs} {lang === 'zh' ? '有效' : 'active'} · {sparsityPct}% {lang === 'zh' ? '稀疏节省' : 'pruned'}
          </span>
        </div>
      )}

      {sim === 'moe_routing' && (
        <div className="chip-list" style={{ marginBottom: 10, alignItems: 'center' }}>
          {([
            ['aux_free', lang === 'zh' ? 'Aux-Free 偏置平衡' : 'Aux-Free Bias'],
            ['expert_choice', lang === 'zh' ? 'Expert Choice（双向容量）' : 'Expert Choice'],
          ] as Array<[MoeRouteKind, string]>).map(([id, label]) => (
            <button
              key={id}
              type="button"
              aria-pressed={moeKind === id}
              className={`suite-chip ${moeKind === id ? 'active' : ''}`}
              onClick={() => setMoeKind(id)}
            >
              {label}
            </button>
          ))}
          <span className={`status-badge ${moeKind === 'aux_free' ? 'ok' : 'warn'}`}>
            {moeKind === 'aux_free'
              ? (lang === 'zh' ? '因果自回归安全' : 'Causal AR safe')
              : (lang === 'zh' ? '注意：标准 Expert Choice 会跨未来词元竞争容量' : 'Caveat: leaks suffix capacity in AR')}
          </span>
        </div>
      )}

      {sim === 'residual_streams' && (
        <div className="chip-list" style={{ marginBottom: 10, alignItems: 'center' }}>
          {([
            ['prenorm', 'PreNorm 1-Stream'],
            ['mhc', 'mHC 4-Stream (Birkhoff)'],
            ['block_attnres', 'Block-AttnRes (Depth Attn)'],
          ] as Array<[ResidualKind, string]>).map(([id, label]) => (
            <button
              key={id}
              type="button"
              aria-pressed={residualKind === id}
              className={`suite-chip ${residualKind === id ? 'active' : ''}`}
              onClick={() => setResidualKind(id)}
            >
              {label}
            </button>
          ))}
          <span className="status-badge ok mono">
            {residualKind === 'mhc' ? 'σ_max = 1.00 (doubly-stochastic)' : residualKind === 'block_attnres' ? 'softmax(Q_l · K_blocks)' : 'x_{l+1} = x_l + f(LN(x_l))'}
          </span>
        </div>
      )}

      <div
        id={`${uid}-panel`}
        role="tabpanel"
        aria-labelledby={`${uid}-tab-${sim}`}
        className="surface-inset"
        style={{ padding: 14 }}
      >
        <svg viewBox="0 0 680 192" style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label={`${lang === 'zh' ? '机制示意图' : 'Mechanism studio diagram'}: ${sim}`}>
          <defs>
            <marker id={`${uid}-arr`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--muted)" />
            </marker>
          </defs>

          {sim === 'linear_vs_attn' && (
            <g>
              {Array.from({ length: 8 }, (_, i) => {
                const active = i <= step;
                const isCur = i === step;
                return (
                  <g key={i} opacity={active ? 1 : 0.28}>
                    <rect
                      x={24 + i * 38}
                      y={20}
                      width={30}
                      height={26}
                      rx={6}
                      fill={isCur ? 'var(--purple-soft)' : 'var(--blue-soft)'}
                      stroke={isCur ? 'var(--purple)' : 'var(--blue)'}
                      strokeWidth={isCur ? 2 : 1.2}
                    />
                    <text x={39 + i * 38} y={37} textAnchor="middle" fontSize={11} className="mono" fill="var(--ink-strong)">t{i + 1}</text>
                  </g>
                );
              })}

              <path
                d={`M ${39 + step * 38} 48 L ${39 + step * 32} 84`}
                fill="none"
                stroke="var(--rose)"
                strokeWidth={1.6}
                strokeDasharray="3 3"
                className="arch-flow"
              />
              <circle cx={39 + step * 38} cy={52} r={3.5} fill="var(--rose)" className="pulse-dot" />

              <text x={24} y={76} fontSize={12} fontWeight={650} fill="var(--rose)">
                {lang === 'zh' ? `完整注意力 KV 缓存（O(T)）：${T} 个槽` : `Full Attention KV Cache (O(T)): ${T} slots`}
              </text>
              {Array.from({ length: T }, (_, i) => (
                <rect
                  key={i}
                  x={24 + i * 32}
                  y={88}
                  width={26}
                  height={24}
                  rx={4}
                  fill="var(--rose-soft)"
                  stroke="var(--rose)"
                  strokeWidth={i === step ? 2 : 1.1}
                />
              ))}

              <text x={390} y={76} fontSize={12} fontWeight={650} fill="var(--sage)">
                {lang === 'zh' ? '线性混合器固定状态 S_t（O(d²)）' : 'Linear Mixer Fixed State S_t (O(d²))'}
              </text>
              {Array.from({ length: 16 }, (_, idx) => (
                <rect
                  key={idx}
                  x={390 + (idx % 4) * 22}
                  y={88 + Math.floor(idx / 4) * 19}
                  width={18}
                  height={15}
                  rx={3}
                  fill="var(--sage)"
                  opacity={Math.min(1, 0.25 + ((idx + T) % 5) * 0.16)}
                />
              ))}
              <line x1={322} y1={122} x2={384} y2={122} stroke="var(--sage)" strokeWidth={1.6} strokeDasharray="4 3" className="arch-flow" markerEnd={`url(#${uid}-arr)`} />
              <circle cx={354} cy={122} r={4} fill="var(--sage)" className="pulse-dot" />
            </g>
          )}

          {sim === 'deltanet' && (
            <g>
              <rect x={24} y={32} width={110} height={68} rx={12} fill="var(--blue-soft)" stroke="var(--blue)" />
              <text x={79} y={60} textAnchor="middle" fontSize={13} fontWeight={650} fill="var(--ink-strong)" className="mono">S_{step}</text>
              <text x={79} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '先前记忆' : 'Prior memory'}</text>

              <line x1={138} y1={66} x2={178} y2={66} stroke="var(--blue)" strokeWidth={1.6} strokeDasharray="4 3" className="arch-flow" markerEnd={`url(#${uid}-arr)`} />
              <circle cx={158} cy={66} r={3.5} fill="var(--blue)" className="pulse-dot" />

              <rect x={182} y={32} width={164} height={68} rx={12} fill="var(--rose-soft)" stroke="var(--rose)" />
              <text x={264} y={60} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="var(--rose)" className="mono">I − β k_t k_t^T</text>
              <text x={264} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '擦除' : 'Erase'} (β={Math.min(1.95, 1.1 + step * 0.11).toFixed(2)} &lt; 2)</text>

              <line x1={350} y1={66} x2={390} y2={66} stroke="var(--rose)" strokeWidth={1.6} strokeDasharray="4 3" className="arch-flow" markerEnd={`url(#${uid}-arr)`} />
              <circle cx={370} cy={66} r={3.5} fill="var(--rose)" className="pulse-dot" />

              <rect x={394} y={32} width={128} height={68} rx={12} fill="var(--sage-soft)" stroke="var(--sage)" />
              <text x={458} y={60} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="var(--sage)" className="mono">+ β k_t v_t^T</text>
              <text x={458} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '写入归一化值' : 'Write normalized val'}</text>

              <line x1={526} y1={66} x2={560} y2={66} stroke="var(--sage)" strokeWidth={1.6} strokeDasharray="4 3" className="arch-flow" markerEnd={`url(#${uid}-arr)`} />
              <circle cx={543} cy={66} r={3.5} fill="var(--sage)" className="pulse-dot" />

              <rect x={564} y={32} width={92} height={68} rx={12} fill="var(--purple-soft)" stroke="var(--purple)" strokeWidth={1.8} />
              <text x={610} y={60} textAnchor="middle" fontSize={13} fontWeight={650} fill="var(--ink-strong)" className="mono">S_{T}</text>
              <text x={610} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '更新后' : 'Updated'}</text>

              {/* Contraction envelope bar */}
              <rect x={182} y={122} width={340} height={18} rx={9} fill="var(--surface-subtle)" stroke="var(--line)" />
              <rect x={184} y={124} width={Math.round(336 * (Math.abs(1 - Math.min(1.95, 1.1 + step * 0.11))))} height={14} rx={7} fill="var(--sage)" opacity={0.85} />
              <text x={352} y={156} textAnchor="middle" fontSize={11} className="mono" fill="var(--muted)">
                {`||I − βkk^T||_2 = |1 − β| = ${Math.abs(1 - Math.min(1.95, 1.1 + step * 0.11)).toFixed(2)} <= 1.00`}
              </text>
            </g>
          )}

          {sim === 'mla' && (
            <g>
              <rect x={16} y={30} width={112} height={74} rx={12} fill="var(--blue-soft)" stroke="var(--blue)" />
              <text x={72} y={60} textAnchor="middle" fontSize={13} fontWeight={650} fill="var(--ink-strong)" className="mono">h_{T} ∈ R^d</text>
              <text x={72} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '词元隐藏状态' : 'Token hidden'}</text>

              <line x1={132} y1={67} x2={182} y2={67} stroke="var(--blue)" strokeWidth={1.6} strokeDasharray="4 3" className="arch-flow" markerEnd={`url(#${uid}-arr)`} />
              <circle cx={157} cy={67} r={3.5} fill="var(--blue)" className="pulse-dot" />

              <polygon points="186,28 298,44 298,90 186,106" fill="var(--sage-soft)" stroke="var(--sage)" strokeWidth={1.6} />
              <text x={242} y={66} textAnchor="middle" fontSize={13} fontWeight={650} fill="var(--sage)" className="mono">c_{T} ∈ R^r</text>
              <text x={242} y={84} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '缓存 KV 潜变量' : 'Cached KV latent'}</text>

              <line x1={302} y1={67} x2={352} y2={67} stroke="var(--sage)" strokeWidth={1.6} strokeDasharray="4 3" className="arch-flow" markerEnd={`url(#${uid}-arr)`} />
              <circle cx={327} cy={67} r={3.5} fill="var(--sage)" className="pulse-dot" />

              <rect x={356} y={30} width={144} height={74} rx={12} fill="var(--purple-soft)" stroke="var(--purple)" />
              <text x={428} y={60} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="var(--purple)" className="mono">Q · (W_UK)^T</text>
              <text x={428} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '将 W_UK 吸收到 Q' : 'Absorb W_UK into Q'}</text>

              <line x1={504} y1={67} x2={544} y2={67} stroke="var(--purple)" strokeWidth={1.6} strokeDasharray="4 3" className="arch-flow" markerEnd={`url(#${uid}-arr)`} />
              <circle cx={524} cy={67} r={3.5} fill="var(--purple)" className="pulse-dot" />

              <rect x={548} y={30} width={116} height={74} rx={12} fill="var(--surface-tint)" stroke="var(--line-cool)" />
              <text x={606} y={62} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="var(--ink-strong)">{lang === 'zh' ? '无需上投影' : 'Zero Up-Proj'}</text>
              <text x={606} y={80} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '无需完整 K/V 缓存' : 'No full K/V cache'}</text>
            </g>
          )}

          {sim === 'looped' && (
            <g>
              {haltMass.map((hm, i) => {
                const x = 34 + i * 78;
                const active = i <= step;
                const barH = Math.round(hm * 78);
                return (
                  <g key={i} opacity={active ? 1 : 0.3}>
                    <rect x={x} y={34} width={54} height={28} rx={8} fill={i === step ? 'var(--purple-soft)' : 'var(--surface-tint)'} stroke={i === step ? 'var(--purple)' : 'var(--line)'} strokeWidth={i === step ? 1.8 : 1.1} />
                    <text x={x + 27} y={52} textAnchor="middle" fontSize={11.5} className="mono" fontWeight={650} fill="var(--ink-strong)">L({i + 1})</text>
                    <rect x={x + 12} y={148 - barH} width={30} height={barH} rx={4} fill="var(--purple)" opacity={i === step ? 0.95 : 0.55} />
                    <text x={x + 27} y={164} textAnchor="middle" fontSize={10.5} className="mono" fill="var(--muted)">{(hm * 100).toFixed(0)}%</text>
                  </g>
                );
              })}
              <path
                d={`M ${61 + step * 78} 34 C ${61 + step * 78} 8, 61 8, 61 34`}
                fill="none"
                stroke="var(--purple)"
                strokeWidth={1.6}
                strokeDasharray="4 3"
                className="arch-flow"
                markerEnd={`url(#${uid}-arr)`}
              />
              <circle cx={61 + step * 78} cy={34} r={4} fill="var(--purple)" className="pulse-dot" />
            </g>
          )}

          {sim === 'hybrid_stack' && (
            <g>
              {/* Left: 8-layer vertical stack (bottom L1 -> top L8) */}
              <text x={150} y={18} textAnchor="middle" fontSize={11.5} fontWeight={650} fill="var(--ink-strong)">
                {lang === 'zh' ? '8 层堆叠（信号自下而上）' : '8-Layer Stack (Bottom → Top)'}
              </text>
              {hybridLayers.map((row, idx) => {
                const y = 166 - idx * 20;
                const isActive = idx === step;
                const isVisited = idx <= step;
                return (
                  <g key={row.layer} opacity={isVisited ? 1 : 0.45}>
                    <rect
                      x={46}
                      y={y}
                      width={206}
                      height={17}
                      rx={5}
                      fill={row.isGlobal ? 'var(--purple-soft)' : 'var(--blue-soft)'}
                      stroke={isActive ? (row.isGlobal ? 'var(--purple)' : 'var(--blue)') : 'var(--line)'}
                      strokeWidth={isActive ? 2 : 1}
                    />
                    <text x={58} y={y + 12} fontSize={10} className="mono" fontWeight={650} fill="var(--ink-strong)">
                      L{row.layer} · {row.label}
                    </text>
                    <text x={242} y={y + 12} textAnchor="end" fontSize={9.5} className="mono" fill={row.isGlobal ? 'var(--purple)' : 'var(--blue)'}>
                      {row.isGlobal ? 'O(L)' : 'O(1)'}
                    </text>
                  </g>
                );
              })}
              {/* Ascending signal packet */}
              <line x1={32} y1={174} x2={32} y2={28} stroke="var(--purple)" strokeWidth={1.6} strokeDasharray="3 3" className="arch-flow" markerEnd={`url(#${uid}-arr)`} />
              <circle cx={32} cy={174 - step * 20} r={5} fill="var(--purple)" className="pulse-dot" />

              {/* Right: Live KV vs State bar chart */}
              <text x={470} y={18} textAnchor="middle" fontSize={11.5} fontWeight={650} fill="var(--ink-strong)">
                {lang === 'zh' ? '每层 KV 缓存 vs 固定状态占比' : 'Per-Layer KV Cache vs Fixed State'}
              </text>
              {hybridLayers.map((row, idx) => {
                const y = 166 - idx * 20;
                const kvW = Math.round(row.kvPct * 1.9);
                const stW = Math.round(row.statePct * 1.9);
                return (
                  <g key={row.layer} opacity={idx <= step ? 1 : 0.4}>
                    <text x={310} y={y + 12} fontSize={10} className="mono" fill="var(--muted)">L{row.layer}</text>
                    <rect x={336} y={y + 2} width={196} height={13} rx={3} fill="var(--surface-subtle)" />
                    {kvW > 0 && <rect x={336} y={y + 2} width={kvW} height={13} rx={3} fill="var(--rose)" opacity={0.82} />}
                    {stW > 0 && <rect x={336 + kvW} y={y + 2} width={stW} height={13} rx={3} fill="var(--sage)" opacity={0.85} />}
                    <text x={542} y={y + 12} fontSize={9.5} className="mono" fill="var(--ink-soft)">
                      {row.kvPct > 0 ? `KV ${row.kvPct}%` : `${lang === 'zh' ? '状态' : 'State'} ${row.statePct}%`}
                    </text>
                  </g>
                );
              })}
            </g>
          )}

          {sim === 'sparse_mask' && (
            <g>
              {/* 8x8 Causal Mask Grid */}
              {Array.from({ length: 8 }, (_, q) =>
                Array.from({ length: 8 }, (_, k) => {
                  const causal = k <= q;
                  const active = isSparseCellActive(sparseKind, q, k);
                  const isCurrentRow = q === step;
                  const cx = 100 + k * 22;
                  const cy = 14 + q * 20;
                  return (
                    <rect
                      key={`${q}-${k}`}
                      x={cx}
                      y={cy}
                      width={19}
                      height={17}
                      rx={3}
                      fill={!causal ? 'transparent' : active ? (isCurrentRow ? 'var(--sage)' : 'var(--blue)') : 'var(--surface-subtle)'}
                      fillOpacity={!causal ? 0 : active ? (isCurrentRow ? 0.95 : 0.55) : 0.65}
                      stroke={!causal ? 'var(--line)' : isCurrentRow && active ? 'var(--ink-strong)' : 'var(--line)'}
                      strokeOpacity={!causal ? 0.25 : 1}
                      strokeWidth={isCurrentRow ? 1.5 : 0.8}
                    />
                  );
                }),
              )}
              {Array.from({ length: 8 }, (_, i) => (
                <g key={`ax-${i}`}>
                  <text x={88} y={26 + i * 20} textAnchor="end" fontSize={10} className="mono" fill={i === step ? 'var(--sage)' : 'var(--muted)'}>
                    q{i + 1}
                  </text>
                  <text x={109 + i * 22} y={184} textAnchor="middle" fontSize={10} className="mono" fill="var(--muted)">
                    k{i + 1}
                  </text>
                </g>
              ))}

              {/* Right summary card inside SVG */}
              <rect x={320} y={24} width={330} height={138} rx={12} fill="var(--surface-tint)" stroke="var(--line-cool)" />
              <text x={340} y={50} fontSize={13} fontWeight={650} fill="var(--ink-strong)">
                {lang === 'zh' ? `当前查询行 q${T}（模式：${sparseKind.toUpperCase()}）` : `Active Query Row q${T} · ${sparseKind.toUpperCase()}`}
              </text>
              <text x={340} y={76} fontSize={12} className="mono" fill="var(--blue)">
                {lang === 'zh' ? `全局有效块：${activePairs} / ${causalPairs}` : `Causal active blocks: ${activePairs} / ${causalPairs}`}
              </text>
              <text x={340} y={100} fontSize={12} className="mono" fill="var(--sage)">
                {lang === 'zh' ? `稀疏跳过比例：${sparsityPct}%` : `Attention sparsity: ${sparsityPct}% pruned`}
              </text>
              <text x={340} y={126} fontSize={11} fill="var(--muted)">
                {sparseKind === 'dense'
                  ? (lang === 'zh' ? '稠密因果注意力：保留全部下三角。' : 'Full causal lower triangle retained.')
                  : (lang === 'zh' ? '索引器/窗口过滤非关键块，保留锚点与近邻。' : 'Keeps anchor + local window + selected top-k keys.')}
              </text>
            </g>
          )}

          {sim === 'moe_routing' && (
            <g>
              {/* Token router */}
              <rect x={24} y={64} width={104} height={62} rx={12} fill="var(--blue-soft)" stroke="var(--blue)" strokeWidth={1.6} />
              <text x={76} y={90} textAnchor="middle" fontSize={13} fontWeight={650} fill="var(--ink-strong)" className="mono">
                {lang === 'zh' ? `词元 t${T}` : `token t${T}`}
              </text>
              <text x={76} y={108} textAnchor="middle" fontSize={10.5} fill="var(--muted)">
                {moeKind === 'aux_free'
                  ? (lang === 'zh' ? '路由 + 偏置' : 'Router + Bias')
                  : (lang === 'zh' ? '容量路由' : 'Top-Cap Router')}
              </text>

              {/* 8 Experts + 1 Shared Expert */}
              <rect x={170} y={14} width={196} height={24} rx={7} fill="var(--sage-soft)" stroke="var(--sage)" strokeWidth={1.4} />
              <text x={268} y={30} textAnchor="middle" fontSize={11} fontWeight={650} fill="var(--sage)" className="mono">
                {lang === 'zh' ? '共享专家（常驻）' : 'Shared Expert (1×)'}
              </text>
              <path d="M 128 84 L 168 26" fill="none" stroke="var(--sage)" strokeWidth={1.5} strokeDasharray="3 3" className="arch-flow" />

              {Array.from({ length: 8 }, (_, e) => {
                const ey = 46 + e * 17;
                const active = currentExperts[0] === e || currentExperts[1] === e;
                return (
                  <g key={e}>
                    <path
                      d={`M 128 95 C 148 95, 152 ${ey + 7}, 170 ${ey + 7}`}
                      fill="none"
                      stroke={active ? 'var(--purple)' : 'var(--line)'}
                      strokeWidth={active ? 2 : 0.8}
                      strokeDasharray={active ? '4 2' : undefined}
                      className={active ? 'arch-flow' : undefined}
                      opacity={active ? 1 : 0.35}
                    />
                    <rect
                      x={170}
                      y={ey}
                      width={196}
                      height={14}
                      rx={4}
                      fill={active ? 'var(--purple-soft)' : 'var(--surface-tint)'}
                      stroke={active ? 'var(--purple)' : 'var(--line)'}
                      strokeWidth={active ? 1.5 : 0.9}
                    />
                    <text x={180} y={ey + 11} fontSize={10} className="mono" fontWeight={active ? 700 : 500} fill="var(--ink-strong)">
                      {lang === 'zh' ? `专家 E${e + 1}` : `Expert E${e + 1}`} {active ? '★' : ''}
                    </text>

                    {/* Load histogram */}
                    <rect x={390} y={ey} width={220} height={14} rx={4} fill="var(--surface-subtle)" />
                    <rect
                      x={390}
                      y={ey}
                      width={Math.round((expertLoad[e]! / Math.max(1, ...expertLoad)) * 218)}
                      height={14}
                      rx={4}
                      fill={active ? 'var(--purple)' : 'var(--blue)'}
                      opacity={active ? 0.9 : 0.6}
                    />
                    <text x={620} y={ey + 11} fontSize={10} className="mono" fill="var(--muted)">
                      {expertLoad[e]}×
                    </text>
                  </g>
                );
              })}
              <text x={500} y={28} textAnchor="middle" fontSize={11.5} fontWeight={650} fill="var(--ink-strong)">
                {lang === 'zh' ? '累计专家负载分布（top-k=2/8）' : 'Cumulative Expert Load (top-k=2/8)'}
              </text>
            </g>
          )}

          {sim === 'residual_streams' && (
            <g>
              {residualKind === 'prenorm' && (
                <g>
                  <line x1={50} y1={95} x2={620} y2={95} stroke="var(--blue)" strokeWidth={3} />
                  {Array.from({ length: 4 }, (_, i) => {
                    const bx = 110 + i * 130;
                    const active = i === step % 4;
                    return (
                      <g key={i}>
                        <rect x={bx} y={42} width={86} height={34} rx={8} fill={active ? 'var(--blue-soft)' : 'var(--surface-tint)'} stroke={active ? 'var(--blue)' : 'var(--line)'} strokeWidth={active ? 1.8 : 1.1} />
                        <text x={bx + 43} y={63} textAnchor="middle" fontSize={11} className="mono" fill="var(--ink-strong)">{lang === 'zh' ? `块 ${i + 1}` : `Block ${i + 1}`}</text>
                        <path d={`M ${bx - 16} 95 Q ${bx + 43} 122 ${bx + 102} 95`} fill="none" stroke="var(--muted)" strokeDasharray="3 3" />
                      </g>
                    );
                  })}
                  <circle cx={90 + ((step % 4) * 130)} cy={95} r={5} fill="var(--blue)" className="pulse-dot" />
                </g>
              )}

              {residualKind === 'mhc' && (
                <g>
                  {[0, 1, 2, 3].map((s) => (
                    <g key={s}>
                      <line x1={48} y1={34 + s * 34} x2={630} y2={34 + s * 34} stroke={['var(--blue)', 'var(--purple)', 'var(--sage)', 'var(--rose)'][s]} strokeWidth={2} opacity={0.65} />
                      <text x={38} y={38 + s * 34} textAnchor="end" fontSize={10} className="mono" fill="var(--muted)">s{s + 1}</text>
                    </g>
                  ))}
                  {[0, 1, 2].map((b) => {
                    const bx = 120 + b * 170;
                    const isActive = b === step % 3;
                    return (
                      <g key={b}>
                        <rect x={bx} y={20} width={76} height={130} rx={10} fill={isActive ? 'var(--purple-soft)' : 'var(--surface-tint)'} stroke={isActive ? 'var(--purple)' : 'var(--line-cool)'} strokeWidth={isActive ? 1.8 : 1.1} />
                        <text x={bx + 38} y={42} textAnchor="middle" fontSize={11} fontWeight={650} className="mono" fill="var(--ink-strong)">Birkhoff</text>
                        <text x={bx + 38} y={58} textAnchor="middle" fontSize={10} className="mono" fill="var(--purple)">M_{b + 1} (4×4)</text>
                        {[0, 1, 2, 3].map((r) => (
                          <path
                            key={r}
                            d={`M ${bx + 8} ${34 + r * 34} C ${bx + 38} ${34 + ((r + 1) % 4) * 34}, ${bx + 42} ${34 + ((r + 2) % 4) * 34}, ${bx + 68} ${34 + ((r + 1) % 4) * 34}`}
                            fill="none"
                            stroke="var(--purple)"
                            strokeWidth={1.3}
                            strokeDasharray="3 2"
                            className={isActive ? 'arch-flow' : undefined}
                            opacity={0.75}
                          />
                        ))}
                      </g>
                    );
                  })}
                </g>
              )}

              {residualKind === 'block_attnres' && (
                <g>
                  {[0, 1, 2, 3].map((b) => {
                    const bx = 64 + b * 150;
                    const active = b === step % 4;
                    return (
                      <g key={b}>
                        <rect x={bx} y={78} width={96} height={44} rx={10} fill={active ? 'var(--sage-soft)' : 'var(--surface-tint)'} stroke={active ? 'var(--sage)' : 'var(--line-cool)'} strokeWidth={active ? 1.8 : 1.1} />
                        <text x={bx + 48} y={104} textAnchor="middle" fontSize={11.5} className="mono" fill="var(--ink-strong)">{lang === 'zh' ? `块 ${b + 1}` : `Block ${b + 1}`}</text>
                        {b < 3 && (
                          <path
                            d={`M ${bx + 48} 78 C ${bx + 120} 18, ${514 + 48 - 10} 18, ${64 + (step % 4) * 150 + 48} 78`}
                            fill="none"
                            stroke="var(--sage)"
                            strokeWidth={b < step % 4 ? 1.6 : 0.8}
                            strokeDasharray="4 3"
                            className={b < step % 4 ? 'arch-flow' : undefined}
                            opacity={b < step % 4 ? 0.9 : 0.25}
                          />
                        )}
                      </g>
                    );
                  })}
                  <text x={340} y={24} textAnchor="middle" fontSize={11} className="mono" fill="var(--sage)">
                    w_l = softmax(q_l · RMSNorm([b_0, …, b_{Math.max(1, step % 4)}]))
                  </text>
                </g>
              )}
            </g>
          )}
        </svg>
        <p className="card-sub" style={{ marginTop: 8 }}>
          {sim === 'linear_vs_attn' &&
            (lang === 'zh' ? `词元 t=${T}：因果 softmax 存储 ${T} 个 KV 槽；线性状态将历史压入固定 O(d²) 矩阵。` : `Token t=${T}: Causal softmax stores ${T} KV slots; linear state folds all history into one fixed O(d²) matrix.`)}
          {sim === 'deltanet' &&
            (lang === 'zh' ? `步骤 t=${T}：归一化键下，Householder 擦除（I − βkkᵀ，β < 2）限制更新前的谱范数。` : `Step t=${T}: Symmetric Householder erase (I − βkkᵀ, β < 2) prevents spectral norm blow-up before value update.`)}
          {sim === 'mla' &&
            (lang === 'zh' ? `步骤 t=${T}：将 KV 压缩到秩 r 的 c_t，并将 W_UK 吸收到 W_Q，解码无需展开 KV 缓存。` : `Step t=${T}: Compressing KV into rank-r c_t and absorbing W_UK into W_Q eliminates KV cache expansion during decode.`)}
          {sim === 'looped' &&
            (lang === 'zh' ? `迭代 L(${T})：共享权重细化状态，累计停止质量 ${Math.round((haltMass[step] ?? 0) * 100)}%，残差按 1/√r 缩放。` : `Iteration L(${T}): Tied weights refine the latent state with cumulative halting mass ${Math.round((haltMass[step] ?? 0) * 100)}% and 1/√r residual scaling.`)}
          {sim === 'hybrid_stack' &&
            (lang === 'zh' ? `第 ${T} 层：局部 O(1) 状态层与周期性全局层交替，限制长上下文 KV 膨胀。` : `Layer ${T}: Alternating O(1) state/window layers with periodic global layers bounds long-context KV growth.`)}
          {sim === 'sparse_mask' &&
            (lang === 'zh' ? `查询行 q${T}：${sparseKind.toUpperCase()} 保留 ${activePairs}/${causalPairs} 个因果块，稀疏跳过 ${sparsityPct}%。` : `Query row q${T}: ${sparseKind.toUpperCase()} activates ${activePairs}/${causalPairs} causal blocks (${sparsityPct}% pruned).`)}
          {sim === 'moe_routing' &&
            (lang === 'zh' ? `词元 t=${T}：路由激活专家 E${currentExperts[0] + 1} 与 E${currentExperts[1] + 1}（加 1 个常驻共享专家）。` : `Token t=${T}: Router dispatches to experts E${currentExperts[0] + 1} & E${currentExperts[1] + 1} plus shared expert.`)}
          {sim === 'residual_streams' &&
            (lang === 'zh' ? `残差架构 ${residualKind}：控制深层跨层信息流的谱放大与梯度传播。` : `Residual mode ${residualKind}: Regulates cross-layer signal mixing and spectral norm stability across depth.`)}
        </p>
      </div>
    </div>
  );
};
