import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import type { Lang } from '../lib/types';
import type { ComposerConfig } from '../lib/composerConfig';
import {
  LINEAR_MIXERS,
  SPARSE_MIXERS,
  estimateArchitectureCost,
  fmtBytes,
  fmtPct,
  type ComposerEstimate,
} from '../lib/math';

interface LiveCompositionSimulatorProps {
  cfg: ComposerConfig;
  estimate: ComposerEstimate;
  lang: Lang;
}

const CONTEXT_LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072] as const;

export const LiveCompositionSimulator: React.FC<LiveCompositionSimulatorProps> = ({
  cfg,
  estimate,
  lang,
}) => {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const rootRef = useRef<HTMLDivElement>(null);
  const [pulseIdx, setPulseIdx] = useState(0);
  const [inView, setInView] = useState(true);
  const [pageVisible, setPageVisible] = useState(
    () => typeof document === 'undefined' || !document.hidden,
  );
  const [playing, setPlaying] = useState(() => {
    if (typeof window === 'undefined') return false;
    return !(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false);
  });

  useEffect(() => {
    const onVis = () => setPageVisible(!document.hidden);
    document.addEventListener('visibilitychange', onVis);
    return () => document.removeEventListener('visibilitychange', onVis);
  }, []);

  useEffect(() => {
    const el = rootRef.current;
    if (!el || typeof IntersectionObserver === 'undefined') return;
    const io = new IntersectionObserver(
      (entries) => {
        setInView(Boolean(entries[0]?.isIntersecting));
      },
      { threshold: 0.05 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    if (!playing || !pageVisible || !inView) return;
    const timer = window.setInterval(() => {
      setPulseIdx((s) => (s + 1) % 5);
    }, 680);
    return () => window.clearInterval(timer);
  }, [playing, pageVisible, inView]);
  const mixer = cfg.mixer ?? 'gqa';
  const pe = cfg.pe ?? 'rope';
  const residual = cfg.residual ?? 'prenorm';
  const ffn = cfg.ffn ?? 'swiglu';
  const loopMode = cfg.loop_mode ?? 'none';
  const memoryAug = cfg.memory_aug ?? 'none';
  const kvShareMode = cfg.kv_share_mode ?? 'none';
  const isMoe = ffn === 'moe' || ffn === 'latent_moe';
  const isHybrid = (cfg.hybrid_global_every ?? 0) > 0 || (cfg.layer_mixers?.length ?? 0) > 0 || mixer.startsWith('hybrid');
  const isLinearOnly = !isHybrid && LINEAR_MIXERS.has(mixer);
  const isSparse = SPARSE_MIXERS.has(mixer);
  const isMla = mixer === 'mla' || ((cfg.hybrid_global_every ?? 0) > 0 && cfg.hybrid_global_mixer === 'mla');

  const denseBaseline = useMemo(
    () =>
      estimateArchitectureCost({
        d_model: cfg.d_model,
        n_layers: cfg.n_layers,
        n_heads: cfg.n_heads,
        n_kv_heads: cfg.n_kv_heads,
        head_dim: cfg.head_dim,
        d_ff: cfg.d_ff,
        vocab_size: cfg.vocab_size,
        seq_len: cfg.seq_len,
        mixer: 'gqa',
        pe: 'rope',
        residual: 'prenorm',
        norm: 'rmsnorm',
        ffn: 'swiglu',
        loop_mode: 'none',
        memory_aug: 'none',
      }),
    [cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_ff, cfg.vocab_size, cfg.seq_len],
  );

  const flopsDeltaPct =
    denseBaseline.flopsPerToken > 0
      ? ((estimate.flopsPerToken - denseBaseline.flopsPerToken) / denseBaseline.flopsPerToken) * 100
      : 0;

  const { seq_len: _ignoredSeqLen, ...cfgWithoutSeqLen } = cfg;
  // Context memory curve 1k -> 128k (independent of the seq_len slider)
  const memCurve = useMemo(
    () =>
      CONTEXT_LENGTHS.map((seq) => {
        const est = estimateArchitectureCost({ ...cfgWithoutSeqLen, seq_len: seq });
        const base = estimateArchitectureCost({
          d_model: cfgWithoutSeqLen.d_model,
          n_layers: cfgWithoutSeqLen.n_layers,
          n_heads: cfgWithoutSeqLen.n_heads,
          n_kv_heads: cfgWithoutSeqLen.n_kv_heads,
          head_dim: cfgWithoutSeqLen.head_dim,
          d_ff: cfgWithoutSeqLen.d_ff,
          vocab_size: cfgWithoutSeqLen.vocab_size,
          seq_len: seq,
          mixer: 'gqa',
          pe: 'rope',
          residual: 'prenorm',
          norm: 'rmsnorm',
          ffn: 'swiglu',
          loop_mode: 'none',
          memory_aug: 'none',
        });
        return {
          seq,
          composedBytes: est.kvOrStateBytesPerToken * seq + est.fixedStateBytes,
          baselineBytes: base.kvOrStateBytesPerToken * seq + base.fixedStateBytes,
        };
      }),
    [JSON.stringify(cfgWithoutSeqLen)],
  );

  const maxMemBytes = Math.max(
    1024,
    ...memCurve.flatMap((pt) => [pt.composedBytes, pt.baselineBytes]),
  );

  // Synergy & Caveat badges
  const badges = useMemo(() => {
    const list: Array<{ tone: 'ok' | 'info' | 'warn'; label: string }> = [];
    if (isLinearOnly) {
      list.push({ tone: 'ok', label: lang === 'zh' ? 'O(1) 固定递归状态' : 'O(1) Recurrent State' });
    } else if (isHybrid) {
      list.push({
        tone: 'info',
        label: lang === 'zh' ? `混合周期 ${(cfg.hybrid_global_every ?? 4) - 1}:1` : `Hybrid ${(cfg.hybrid_global_every ?? 4) - 1}:1 Layout`,
      });
    }
    if (isMla) {
      list.push({ tone: 'ok', label: lang === 'zh' ? 'MLA 低秩潜变量压缩' : 'MLA Latent Compression' });
    }
    if (isSparse) {
      list.push({ tone: 'info', label: lang === 'zh' ? '稀疏 Top-K 注意力' : 'Sparse Top-K Attention' });
    }
    if (kvShareMode !== 'none') {
      list.push({ tone: 'ok', label: `${lang === 'zh' ? '跨层 KV 共享' : 'KV Share'}: ${kvShareMode.toUpperCase()}` });
    }
    if (isMoe) {
      list.push({
        tone: 'info',
        label: `Top-${cfg.moe_top_k ?? 2}/${cfg.moe_num_experts ?? 8} ${lang === 'zh' ? '稀疏 FFN' : 'Sparse FFN'}`,
      });
    }
    if (loopMode !== 'none') {
      list.push({
        tone: 'info',
        label: `${cfg.loop_repeats ?? 2}× ${lang === 'zh' ? '有效深度' : 'Effective Depth'} (L=${estimate.effectiveDepth})`,
      });
    }
    if (cfg.bitnet_ternary) {
      list.push({ tone: 'ok', label: lang === 'zh' ? 'BitNet 1.58-bit 权重量化' : '1.58-bit Ternary Weights' });
    }
    if (cfg.talking_heads) {
      list.push({ tone: 'info', label: 'Talking-Heads' });
    }
    if (memoryAug !== 'none') {
      list.push({ tone: 'info', label: `+${memoryAug}` });
    }
    // Live diagnostic warnings
    if (isMla && cfg.qk_norm) {
      list.push({
        tone: 'warn',
        label: lang === 'zh' ? '注意：MLA + QK-Norm 可能破坏解码吸收等价性' : 'Caveat: MLA + QK-Norm can break absorbed decode',
      });
    }
    if ((mixer === 'kda' || mixer === 'precond_kda') && (cfg.chunk_size ?? 16) > 32) {
      list.push({
        tone: 'warn',
        label: lang === 'zh' ? '警告：KDA 分块 > 32 存在 FP32 衰减下溢风险' : 'Caveat: KDA chunk_size > 32 risks FP32 underflow',
      });
    }
    if (pe === 'pope' && (cfg.head_dim ?? 64) % 2 !== 0) {
      list.push({
        tone: 'warn',
        label: lang === 'zh' ? '警告：PoPE 要求 head_dim 为偶数' : 'Caveat: PoPE requires even head_dim',
      });
    }
    return list;
  }, [cfg, estimate.effectiveDepth, isHybrid, isLinearOnly, isMla, isMoe, isSparse, kvShareMode, lang, loopMode, memoryAug, mixer, pe]);

  const activeStage = pulseIdx;
  const stages = [
    { key: 'pe', title: lang === 'zh' ? '1. 位置/嵌入' : '1. Embed + PE', sub: pe, extra: cfg.attn_temp_mode && cfg.attn_temp_mode !== 'none' ? cfg.attn_temp_mode : (cfg.norm ?? 'rmsnorm') },
    { key: 'mixer', title: lang === 'zh' ? '2. 序列混合器' : '2. Mixer', sub: mixer, extra: kvShareMode !== 'none' ? `kv:${kvShareMode}` : isLinearOnly ? `C=${cfg.chunk_size ?? 16}` : `H=${cfg.n_heads ?? 12}` },
    { key: 'residual', title: lang === 'zh' ? '3. 残差通路' : '3. Residual', sub: residual, extra: cfg.talking_heads ? (lang === 'zh' ? '头间混合' : 'talking') : (lang === 'zh' ? '单流/多流' : 'stream') },
    { key: 'ffn', title: lang === 'zh' ? '4. 通道/MoE' : '4. FFN / MoE', sub: isMoe ? `MoE ${cfg.moe_top_k ?? 2}/${cfg.moe_num_experts ?? 8}` : ffn, extra: cfg.bitnet_ternary ? '1.58-bit' : `d_ff=${cfg.d_ff ?? 2048}` },
    { key: 'loop', title: lang === 'zh' ? '5. 循环/记忆' : '5. Loop / Mem', sub: loopMode !== 'none' ? `${cfg.loop_repeats ?? 2}× ${loopMode}` : (lang === 'zh' ? '单次前向' : '1× pass'), extra: memoryAug !== 'none' ? `+${memoryAug}` : (lang === 'zh' ? '直通' : 'direct') },
  ];

  const mixerW = Math.max(2, estimate.mixerSharePct * 100);
  const ffnW = Math.max(2, estimate.ffnSharePct * 100);
  const embedW = Math.max(1, 100 - mixerW - ffnW);

  // Memory curve SVG coords
  const mw = 560;
  const mh = 148;
  const mpad = { l: 58, r: 22, t: 18, b: 30 };
  const logMin = Math.log10(CONTEXT_LENGTHS[0] ?? 1024);
  const logMax = Math.log10(CONTEXT_LENGTHS[CONTEXT_LENGTHS.length - 1] ?? 131072);
  const mx = (s: number) =>
    mpad.l + ((Math.log10(s) - logMin) / (logMax - logMin)) * (mw - mpad.l - mpad.r);
  const my = (bytes: number) =>
    mh - mpad.b - (bytes / maxMemBytes) * (mh - mpad.t - mpad.b);

  return (
    <div ref={rootRef} className="surface-inset" style={{ marginTop: 12, padding: 14 }}>
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
        <div>
          <h2 className="card-title">
            {lang === 'zh' ? '五轴实时组合模拟器' : 'Live 5-Axis Composition Simulator'}
          </h2>
          <p className="card-sub">
            {lang === 'zh'
              ? '实时响应五轴切换：动态数据流、FLOPs 拆解、1k–128k 显存扩展曲线与协同警告'
              : 'Reactively updates dataflow, FLOPs breakdown, 1k–128k context memory scaling, and synergy checks'}
          </p>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span className="pill mono" style={{ fontSize: 11 }}>
            {lang === 'zh' ? `阶段 ${activeStage + 1}/5` : `Stage ${activeStage + 1}/5`}
          </span>
          <button
            type="button"
            className="btn-secondary"
            aria-pressed={playing}
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? (lang === 'zh' ? '暂停脉冲' : 'Pause Pulse') : (lang === 'zh' ? '播放脉冲' : 'Play Pulse')}
          </button>
        </div>
      </div>

      {/* Live Synergy & Caveat Badges */}
      <div className="chip-list" style={{ marginBottom: 12 }}>
        {badges.map((b) => (
          <span key={b.label} className={`status-badge ${b.tone}`}>
            {b.label}
          </span>
        ))}
      </div>

      {/* 1. Animated Multi-Stage Dataflow SVG */}
      <div className="surface-sunk plot-shell" style={{ padding: 12, marginBottom: 14 }}>
        <svg viewBox="0 0 680 124" style={{ width: '100%', maxWidth: '100%', height: 'auto', display: 'block' }} role="group" aria-label={lang === 'zh' ? '五轴组合数据流图' : 'Live 5-axis composition dataflow'}>
          <defs>
            <marker id={`${uid}-arr`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--muted)" />
            </marker>
          </defs>

          {stages.map((st, idx) => {
            const x = 14 + idx * 134;
            const bw = 114;
            const isLit = activeStage === idx;
            return (
              <g
                key={st.key}
                role="button"
                tabIndex={0}
                aria-label={`${st.title}: ${st.sub}`}
                style={{ cursor: 'pointer' }}
                onClick={() => {
                  setPlaying(false);
                  setPulseIdx(idx);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    setPlaying(false);
                    setPulseIdx(idx);
                  }
                }}
              >
                <rect
                  x={x}
                  y={28}
                  width={bw}
                  height={56}
                  rx={12}
                  fill={isLit ? 'var(--purple-soft)' : idx === 1 ? 'var(--blue-soft)' : 'var(--surface-tint)'}
                  stroke={isLit ? 'var(--purple)' : idx === 1 ? 'var(--blue)' : 'var(--line-cool)'}
                  strokeWidth={isLit ? 2 : 1.3}
                />
                <text x={x + bw / 2} y={47} textAnchor="middle" fontSize={11} fontWeight={650} fill="var(--ink-strong)">
                  {st.title}
                </text>
                <text x={x + bw / 2} y={64} textAnchor="middle" fontSize={10.5} className="mono" fill="var(--blue)">
                  {st.sub.length > 14 ? `${st.sub.slice(0, 13)}…` : st.sub}
                </text>
                <text x={x + bw / 2} y={78} textAnchor="middle" fontSize={10.5} className="mono" fill="var(--muted)">
                  {st.extra}
                </text>
                {idx < stages.length - 1 && (
                  <g>
                    <line
                      x1={x + bw + 2}
                      y1={56}
                      x2={x + bw + 18}
                      y2={56}
                      stroke={playing ? 'var(--purple)' : 'var(--muted)'}
                      strokeWidth={1.5}
                      strokeDasharray={playing ? '3 2' : undefined}
                      className={playing ? 'arch-flow' : undefined}
                      markerEnd={`url(#${uid}-arr)`}
                    />
                    {playing && activeStage === idx && (
                      <circle cx={x + bw + 10} cy={56} r={3.5} fill="var(--purple)" className="pulse-dot" />
                    )}
                  </g>
                )}
              </g>
            );
          })}

          {loopMode !== 'none' && (
            <path
              d="M 606 28 C 606 4, 205 4, 205 28"
              fill="none"
              stroke="var(--purple)"
              strokeWidth={1.5}
              strokeDasharray="4 3"
              className={playing ? 'arch-flow' : undefined}
              markerEnd={`url(#${uid}-arr)`}
            />
          )}
          {memoryAug !== 'none' && (
            <g>
              <rect x={252} y={96} width={176} height={22} rx={8} fill="var(--amber-soft)" stroke="var(--amber)" />
              <text x={340} y={111} textAnchor="middle" fontSize={10.5} className="mono" fill="var(--amber)">
                {lang === 'zh' ? `记忆增强: ${memoryAug}` : `Memory Aug: ${memoryAug}`}
              </text>
            </g>
          )}
        </svg>
      </div>

      {/* 2. FLOPs Breakdown Stacked Bar + Context Memory Scaling Curve */}
      <div className="two-col" style={{ alignItems: 'start' }}>
        <div className="surface-sunk" style={{ padding: 14 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 8, marginBottom: 8 }}>
            <strong style={{ fontSize: 13.5, color: 'var(--ink-strong)' }}>
              {lang === 'zh' ? 'FLOPs 构成拆解' : 'FLOPs Breakdown'}
            </strong>
            <span className={`mono ${flopsDeltaPct <= 0 ? 'delta-good' : 'delta-bad'}`} style={{ fontSize: 12, fontWeight: 650 }}>
              {flopsDeltaPct >= 0 ? '+' : ''}{flopsDeltaPct.toFixed(1)}% {lang === 'zh' ? '相对 Dense GQA' : 'vs Dense GQA'}
            </span>
          </div>

          <div
            style={{
              display: 'flex',
              width: '100%',
              height: 18,
              borderRadius: 999,
              overflow: 'hidden',
              border: '1px solid var(--line)',
              marginBottom: 10,
            }}
            aria-label={lang === 'zh' ? 'FLOPs 堆叠比例条' : 'FLOPs breakdown bar'}
          >
            <div style={{ width: `${mixerW}%`, background: 'var(--blue)' }} title={`${lang === 'zh' ? '混合器' : 'Mixer'} ${fmtPct(estimate.mixerSharePct, 1)}`} />
            <div style={{ width: `${ffnW}%`, background: 'var(--purple)' }} title={`FFN/MoE ${fmtPct(estimate.ffnSharePct, 1)}`} />
            <div style={{ width: `${embedW}%`, background: 'var(--sage)' }} title={`${lang === 'zh' ? '嵌入/输出' : 'Embed/Head'} ${fmtPct(estimate.embedSharePct, 1)}`} />
          </div>

          <div style={{ display: 'grid', gap: 6, fontSize: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span className="legend-dot"><i style={{ background: 'var(--blue)' }} /> {lang === 'zh' ? '混合器 (注意力/递归 + 投影)' : 'Mixer (Attn/Recurrence + Proj)'}</span>
              <strong className="mono">{fmtPct(estimate.mixerSharePct, 1)}</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span className="legend-dot"><i style={{ background: 'var(--purple)' }} /> {lang === 'zh' ? 'FFN / MoE 通道混合' : 'FFN / MoE Channel Mixer'}</span>
              <strong className="mono">{fmtPct(estimate.ffnSharePct, 1)}</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span className="legend-dot"><i style={{ background: 'var(--sage)' }} /> {lang === 'zh' ? '词嵌入 / 输出头' : 'Embed / Head'}</span>
              <strong className="mono">{fmtPct(estimate.embedSharePct, 1)}</strong>
            </div>
          </div>
        </div>

        <div className="surface-sunk" style={{ padding: 14 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 8, marginBottom: 6 }}>
            <strong style={{ fontSize: 13.5, color: 'var(--ink-strong)' }}>
              {lang === 'zh' ? '上下文状态显存曲线 (1k → 128k)' : 'Context Memory Scaling (1k → 128k)'}
            </strong>
            <span className="mono" style={{ fontSize: 11.5, color: 'var(--muted)' }}>
              @128k: {fmtBytes(memCurve[memCurve.length - 1]!.composedBytes)}
            </span>
          </div>

          <svg viewBox={`0 0 ${mw} ${mh}`} style={{ width: '100%', maxWidth: '100%', height: 'auto', display: 'block' }} role="img" aria-label={lang === 'zh' ? '1k 到 128k 上下文内存对比曲线' : 'Context memory scaling from 1k to 128k'}>
            <line x1={mpad.l} y1={mh - mpad.b} x2={mw - mpad.r} y2={mh - mpad.b} stroke="var(--line)" />
            <line x1={mpad.l} y1={mpad.t} x2={mpad.l} y2={mh - mpad.b} stroke="var(--line)" />
            {/* Dense GQA dashed baseline */}
            <path
              d={memCurve.map((p, i) => `${i === 0 ? 'M' : 'L'} ${mx(p.seq).toFixed(1)} ${my(p.baselineBytes).toFixed(1)}`).join(' ')}
              fill="none"
              stroke="var(--muted)"
              strokeDasharray="4 4"
              strokeWidth={1.6}
            />
            {/* Composed architecture */}
            <path
              d={memCurve.map((p, i) => `${i === 0 ? 'M' : 'L'} ${mx(p.seq).toFixed(1)} ${my(p.composedBytes).toFixed(1)}`).join(' ')}
              fill="none"
              stroke="var(--sage)"
              strokeWidth={2.4}
            />
            {memCurve.map((p) => (
              <circle key={p.seq} cx={mx(p.seq)} cy={my(p.composedBytes)} r={3.2} fill="var(--sage)">
                <title>{`${(p.seq / 1024).toFixed(0)}k: ${fmtBytes(p.composedBytes)} (Dense GQA: ${fmtBytes(p.baselineBytes)})`}</title>
              </circle>
            ))}
            <text x={mpad.l - 6} y={mpad.t + 8} textAnchor="end" fontSize={10.5} fill="var(--muted)" className="mono">
              {fmtBytes(maxMemBytes)}
            </text>
            <text x={mpad.l - 6} y={mh - mpad.b} textAnchor="end" fontSize={10.5} fill="var(--muted)" className="mono">0</text>
            {[1024, 8192, 32768, 131072].map((s) => (
              <text key={s} x={mx(s)} y={mh - 10} textAnchor="middle" fontSize={10.5} fill="var(--muted)" className="mono">
                {s / 1024}k
              </text>
            ))}
          </svg>
          <div className="constellation-legend" style={{ marginTop: 2 }}>
            <span className="legend-dot"><i style={{ background: 'var(--sage)' }} /> {lang === 'zh' ? '当前组合 (KV + 固定状态)' : 'Composed (KV + State)'}</span>
            <span className="legend-dot"><i style={{ background: 'var(--muted)' }} /> Dense GQA</span>
          </div>
        </div>
      </div>
    </div>
  );
};
