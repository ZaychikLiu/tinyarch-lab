import React, { useEffect, useMemo, useState } from 'react';
import type {
  AblationArm,
  AblationSuite,
  ConjectureLab,
  Lang,
  Theme,
  VerticalTracks,
} from '../lib/types';
import { configLabel, localizeTerm, t } from '../lib/i18n';
import {
  extractNoiseFloor,
  extractSeedStd,
  resolveFairnessDisplay,
} from '../lib/tracks';
import { fmtCount, fmtFlops, fmtNum, fmtPct, fmtSigned, niceTicks } from '../lib/math';
import { fuzzyMatch } from '../lib/routes';
import { useElementWidth } from '../lib/useElementWidth';
import { TabList } from './TabList';
import { EpistemicBadge } from './EpistemicBadge';
import { TermTooltip } from './TermTooltip';

interface AblationsViewProps {
  suitesInput: Record<string, AblationSuite> | AblationSuite[];
  labs?: ConjectureLab[];
  verticalTracks?: VerticalTracks | null;
  labsLoading?: boolean;
  initialSub?: string;
  initialSuiteId?: string | null;
  initialLabId?: string | null;
  lang: Lang;
  theme: Theme;
  onSelectLab?: (lab: ConjectureLab) => void;
  onRequestLabs?: () => void;
  onSubChange?: (sub: string) => void;
}

type AblationsSub = 'suites' | 'labs' | 'tracks';

const SUITE_ZH_TITLES: Record<string, string> = {
  short_conv_placement: 'GDN 短卷积位置与门控',
  hybrid_ratio: 'GDN / GQA 混合层比例',
  attention_modifiers: '注意力修饰包对比',
  residual_highways: '残差通道机制对比',
  attnres_2x2x2_factorial: 'AttnRes 2 × 2 × 2 析因',
  moe_balancing: 'MoE 负载均衡与共享专家',
  loop_depth_triple_aligned: '循环深度与 SMELT 间隙',
  optimizer_comparison: '优化器几何对比',
  linear_families_isoflop: '线性混合器家族对比',
  sparse_and_kv_families: '稀疏与 KV 压缩家族',
  loop_moe_2x2_factorial: '稀疏专家 × 循环深度析因',
  looped_moe_design_space: '循环 MoE 设计空间',
  residual_highways_x_looped_moe: '循环专家上的残差通道',
  cross_axis_hybrid_and_memory_loop_moe: '混合算子与记忆增强 × 循环 MoE',
  moe_residual_240tpp: 'MoE 残差路由（T0-v2 微代理；集群 240-TPP）',
  canon_shortconv_ablation: 'Canon 深度与短卷积消融',
  pe_longctx_ablation: '位置编码与长度外推',
  norm_ffn_ablation: '归一化与前馈激活函数',
  precision_kv_quant_ablation: '精度与 KV Cache 量化',
  optimizer_pion_horizon_ablation: '保谱优化器与训练时程调度',
  looped_r4_and_looptitan_ablation: 'r=4 循环缩放 vs 非循环基线',
  molt_alf_and_loop_branching_ablation: 'MoLT、LoopRes、ALF 与终局分支',
  loom_olmicro_and_sparse_frontier_ablation: '深度路由、连续 ODE 与稀疏前沿',
  air_muonc_and_relu2_geometry_ablation: 'Cautious / 几何优化器与时程调度',
};

const SUITE_ZH_DESCRIPTIONS: Record<string, string> = {
  short_conv_placement: '在同一 GDN 骨架上仅改变短卷积位置或算子（Q/K/V/输出投影与动态门控）。',
  hybrid_ratio: '固定 8 层全使用 NoPE，使 7:1 混合比例精确落地。',
  attention_modifiers: '每次仅加入单一注意力修饰包；Smear+Backout 作为联合包测试。',
  residual_highways: '固定稠密骨架与归一化，对比不同深度残差通道机制。',
  attnres_2x2x2_factorial: '8 个析因单元与 12 条单因子边；相对锚点差值不等同于主效应因果。',
  moe_balancing: '固定专家容量；在 Aux-Loss 基线上切换无辅助损失与共享专家池。',
  loop_depth_triple_aligned: '固定 4 物理层参数预算，沿等效深度 R 与三重对齐维度扫描循环策略。',
  moe_routing_policy: '固定专家容量与路由策略对照。',
  optimizer_comparison: '固定 Dense GQA 骨架，在等预算下对照核心矩阵与一阶优化器。',
  linear_families_isoflop: '在等 FLOPs 约束下横向比较主要线性注意力与状态空间家族。',
  sparse_and_kv_families: '在等算力约束下横向比较稀疏注意力、MLA（统一 NoPE 与关闭 QK-Norm 骨架）与跨层 KV 共享机制。',
  looped_moe_design_space: '探索循环深度与混合专家正交组合的设计空间及三重对齐边界。',
  loop_moe_2x2_factorial: '循环步数、MoE 路由共享与激活参数的 2x2 析因对照。',
  residual_highways_x_looped_moe: '在循环 MoE 骨架上交叉测试残差通道机制。',
  cross_axis_hybrid_and_memory_loop_moe: '跨轴测试混合层比例、外部记忆与循环 MoE 的协同与干扰效应。',
  moe_residual_240tpp: '在 T0-v2 微尺度与等 MoE 算力下对比 Grug MoE 骨架上的 PreNorm、HC、mHC、SimpleHC 与 iHC 残差通道（高 Token 比例 240 TPP 目标位于 T2/T3 集群）。',
  canon_shortconv_ablation: '对照位置化 Canon ABCD 卷积与短卷积（包括输出投影卷积及动态门控）对线性/注意力的收益。',
  pe_longctx_ablation: '在共享 GQA + QK-Norm 骨架下对比 RoPE、NoPE、Partial-RoPE、YaRN、FoPE、ALiBi、DRoPE、Half-Trunc-RoPE 与 PoPE 的 2 倍上下文长度外推表现。',
  norm_ffn_ablation: '在等 FLOPs 约束下对比 RMSNorm、LayerNorm、Zero-Centered RMSNorm、DyT、Derf、Param-Free RMSNorm 与 SwiGLU、ReLU²、SiTU-GLU、PowLU、ConvSwiGLU 等归一化与前馈组合。',
  precision_kv_quant_ablation: '对照 FP32、FP8、MXFP8、MXFP4+RHT、NVFP4 与因果 KV 量化对输出失真、饱和率及困惑度的影响。',
  optimizer_pion_horizon_ablation: '在等步数与不同训练时程下对比 Pion 保谱正交优化器与 MuonH、Muon 及 AdamW 的收敛与权重范数轨迹。',
  looped_r4_and_looptitan_ablation: '对比 4 步循环深度缩放（r=4）与等算力非循环 MoE 基线及 LoopTitan 记忆混合体的效率边界。',
  molt_alf_and_loop_branching_ablation: '隔离测试 MoLT 隐层融合、LoopRes 跨步汇聚、ALF 邻层反馈与终局多分支混合增益。',
  loom_olmicro_and_sparse_frontier_ablation: '在同一微缩预算下对比 Loom 深度路由、连续 ODE 与多种稀疏注意力前沿门控变体。',
  air_muonc_and_relu2_geometry_ablation: '在统一骨架上验证谨慎更新（Cautious）、保谱约束优化器与 ReLU² / 归一化几何的耦合收益。',
};

function extractDeltaCi(arm: AblationArm, shiftDelta: number): { low: number; high: number } | null {
  const dc = arm.delta_ci_95;
  if (dc && typeof dc.ci_low === 'number' && typeof dc.ci_high === 'number') {
    return { low: dc.ci_low + shiftDelta, high: dc.ci_high + shiftDelta };
  }
  const pb = arm.paired_bootstrap;
  if (pb && typeof pb.ci_low === 'number' && typeof pb.ci_high === 'number') {
    return { low: pb.ci_low + shiftDelta, high: pb.ci_high + shiftDelta };
  }
  const se = dc?.std_error ?? pb?.std_error ?? extractSeedStd(arm, 'val_bpb');
  if (se !== null && se > 0) {
    const half = 1.96 * se;
    return { low: arm.delta_val_bpb + shiftDelta - half, high: arm.delta_val_bpb + shiftDelta + half };
  }
  return null;
}

function formatTelemetryScalar(v: unknown, lang: Lang): string {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return String(v);
    if (v !== 0 && Math.abs(v) < 1e-4) return v.toExponential(2);
    return fmtNum(v, Math.abs(v) >= 100 ? 2 : 4);
  }
  if (typeof v === 'boolean') return lang === 'zh' ? (v ? '通过' : '未通过') : (v ? 'pass' : 'fail');
  if (typeof v === 'string') return localizeTerm(v, lang);
  return String(v);
}

function formatTelemetryValue(v: unknown, lang: Lang): string {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'number' || typeof v === 'boolean' || typeof v === 'string') {
    const s = formatTelemetryScalar(v, lang);
    return s.length > 64 ? `${s.slice(0, 62)}…` : s;
  }
  if (Array.isArray(v)) {
    if (v.length === 0) return '[]';
    if (v.every((item) => typeof item !== 'object' || item === null)) {
      return v.slice(0, 4).map((x) => formatTelemetryScalar(x, lang)).join(', ') + (v.length > 4 ? ` (+${v.length - 4})` : '');
    }
    return lang === 'zh' ? `${v.length} 项记录` : `${v.length} entries`;
  }
  if (typeof v === 'object') {
    const entries = Object.entries(v as Record<string, unknown>);
    if (entries.length === 0) return '—';
    if (entries.every(([, val]) => typeof val === 'boolean')) {
      const passed = entries.filter(([, val]) => Boolean(val)).length;
      const failedKeys = entries.filter(([, val]) => !val).map(([k]) => k);
      if (failedKeys.length === 0) {
        return lang === 'zh' ? `${passed}/${entries.length} 项全部通过` : `${passed}/${entries.length} checks passed`;
      }
      return `${passed}/${entries.length} (${failedKeys.slice(0, 2).join(', ')})`;
    }
    return entries
      .slice(0, 3)
      .map(([subK, subV]) => {
        if (subV && typeof subV === 'object' && !Array.isArray(subV)) {
          const inner = Object.entries(subV as Record<string, unknown>)
            .slice(0, 2)
            .map(([ik, iv]) => `${ik}=${formatTelemetryScalar(iv, lang)}`)
            .join(', ');
          return `${subK}: ${inner}`;
        }
        if (Array.isArray(subV)) {
          return `${subK}(${subV.length})`;
        }
        return `${subK}=${formatTelemetryScalar(subV, lang)}`;
      })
      .join(' · ') + (entries.length > 3 ? ` (+${entries.length - 3})` : '');
  }
  return String(v);
}

function renderArmTokens(arm: string): React.ReactNode {
  if (arm.includes('=') && arm.includes(',')) {
    const parts = arm.split(',').map((s) => s.trim()).filter(Boolean);
    return (
      <span className="factor-chip-list">
        {parts.map((part) => (
          <span key={part} className="factor-chip mono">{part}</span>
        ))}
      </span>
    );
  }
  return <span style={{ overflowWrap: 'anywhere' }}>{arm}</span>;
}

export const AblationsView: React.FC<AblationsViewProps> = ({
  suitesInput,
  labs = [],
  verticalTracks,
  labsLoading = false,
  initialSub,
  initialSuiteId,
  initialLabId,
  lang,
  theme,
  onRequestLabs,
  onSubChange,
}) => {
  const suites = useMemo(
    () => (Array.isArray(suitesInput) ? suitesInput : Object.values(suitesInput ?? {})),
    [suitesInput],
  );

  const [sub, setSub] = useState<AblationsSub>(() => {
    if (initialLabId || initialSub === 'labs') return 'labs';
    if (initialSub === 'tracks') return 'tracks';
    return 'suites';
  });
  const [suiteQuery, setSuiteQuery] = useState('');
  const [selectedSuiteId, setSelectedSuiteId] = useState<string>(() =>
    initialSuiteId && suites.some((s) => s.suite === initialSuiteId)
      ? initialSuiteId
      : suites[0]?.suite ?? '',
  );
  const [customAnchorArm, setCustomAnchorArm] = useState<string | null>(null);
  const [hoveredArm, setHoveredArm] = useState<string | null>(null);

  const [labCategory, setLabCategory] = useState<string>('all');
  const [labQuery, setLabQuery] = useState('');
  const [selectedLabId, setSelectedLabId] = useState<string>(initialLabId ?? '');

  useEffect(() => {
    if (initialSuiteId && suites.some((s) => s.suite === initialSuiteId)) {
      setSelectedSuiteId(initialSuiteId);
      setCustomAnchorArm(null);
      setSub('suites');
    }
  }, [initialSuiteId, suites]);

  useEffect(() => {
    if (initialLabId) {
      setSelectedLabId(initialLabId);
      setSub('labs');
      onRequestLabs?.();
    }
  }, [initialLabId, onRequestLabs]);

  useEffect(() => {
    if ((sub === 'labs' || sub === 'tracks') && !labs.length) {
      onRequestLabs?.();
    }
  }, [sub, labs.length, onRequestLabs]);

  const suiteTitle = (s: AblationSuite): string => {
    if (lang === 'zh') {
      return (s as { zh_title?: string }).zh_title ?? SUITE_ZH_TITLES[s.suite] ?? s.title ?? s.suite;
    }
    return s.title || s.suite;
  };

  const filteredSuites = useMemo(() => {
    const q = suiteQuery.trim();
    if (!q) return suites;
    return suites.filter((s) => fuzzyMatch(q, `${s.suite} ${s.title} ${s.axis} ${s.anchor_arm}`));
  }, [suites, suiteQuery]);

  const activeSuite = useMemo(
    () => filteredSuites.find((s) => s.suite === selectedSuiteId) ?? filteredSuites[0] ?? null,
    [filteredSuites, selectedSuiteId],
  );

  const effectiveAnchorName = useMemo(() => {
    if (!activeSuite) return '';
    if (customAnchorArm && activeSuite.results.some((r) => r.arm === customAnchorArm)) {
      return customAnchorArm;
    }
    return activeSuite.anchor_arm;
  }, [activeSuite, customAnchorArm]);

  const activeAnchorArm = useMemo(() => {
    if (!activeSuite) return undefined;
    return activeSuite.results.find((r) => r.arm === effectiveAnchorName) ?? activeSuite.results[0];
  }, [activeSuite, effectiveAnchorName]);

  const isOriginalAnchor = Boolean(activeSuite && effectiveAnchorName === activeSuite.anchor_arm);

  const deltaRows = useMemo(() => {
    if (!activeSuite) return [];

    return activeSuite.results.map((arm) => {
      const deltaBpb = activeAnchorArm ? arm.val_bpb - activeAnchorArm.val_bpb : arm.delta_val_bpb;
      const ci = arm.arm === effectiveAnchorName
        ? { low: 0, high: 0 }
        : isOriginalAnchor
          ? extractDeltaCi(arm, 0)
          : null;
      const nf = extractNoiseFloor(arm);
      const suiteNf = extractNoiseFloor({ noise_floor: activeSuite.noise_floor });
      const deltaBand = nf.deltaBand ?? suiteNf.deltaBand ?? null;
      return {
        arm,
        deltaBpb,
        ci,
        deltaBand,
        isAnchor: arm.arm === effectiveAnchorName,
      };
    });
  }, [activeSuite, activeAnchorArm, effectiveAnchorName, isOriginalAnchor]);

  const hasExtrap = useMemo(
    () => Boolean(activeSuite?.results.some((r) => typeof r.extrap_val_bpb === 'number')),
    [activeSuite],
  );

  const forestGeometry = useMemo(() => {
    if (!deltaRows.length) return { minX: -0.05, maxX: 0.05, band: 0 };
    const xs: number[] = [0];
    let maxBand = 0;
    for (const row of deltaRows) {
      xs.push(row.deltaBpb);
      if (row.ci) {
        xs.push(row.ci.low, row.ci.high);
      }
      if (row.deltaBand && row.deltaBand > maxBand) {
        maxBand = row.deltaBand;
      }
    }
    if (maxBand > 0) xs.push(-maxBand, maxBand);
    const lo = Math.min(...xs);
    const hi = Math.max(...xs);
    const span = Math.max(0.02, hi - lo);
    return { minX: lo - span * 0.14, maxX: hi + span * 0.14, band: maxBand };
  }, [deltaRows]);

  const labCategories = useMemo(() => {
    const set = new Set<string>();
    for (const l of labs) set.add(l.category || 'numerics');
    return ['all', ...Array.from(set)];
  }, [labs]);

  const filteredLabs = useMemo(() => {
    return labs.filter((l) => {
      if (labCategory !== 'all' && l.category !== labCategory) return false;
      if (labQuery.trim()) {
        const title = lang === 'zh' && l.zh_title ? l.zh_title : l.title;
        return fuzzyMatch(labQuery, `${l.id} ${title} ${l.hypothesis} ${l.category}`);
      }
      return true;
    });
  }, [labs, labCategory, labQuery, lang]);

  const activeLab = useMemo(
    () => filteredLabs.find((l) => l.id === selectedLabId) ?? filteredLabs[0] ?? null,
    [filteredLabs, selectedLabId],
  );

  const [forestWrapRef, forestWidth] = useElementWidth<HTMLDivElement>(720);
  const fW = Math.max(320, Math.round(forestWidth));
  const narrowForest = fW < 540;
  const fRowH = 32;
  const fPad = {
    l: narrowForest ? Math.round(fW * 0.42) : Math.min(256, Math.round(fW * 0.36)),
    r: narrowForest ? 68 : 92,
    t: 24,
    b: 46,
  };
  const maxArmChars = Math.max(14, Math.floor((fPad.l - 18) / (narrowForest ? 6.6 : 7.0)));
  const fH = Math.max(168, fPad.t + fPad.b + deltaRows.length * fRowH);
  const fMapX = (v: number) =>
    fPad.l + ((v - forestGeometry.minX) / Math.max(1e-6, forestGeometry.maxX - forestGeometry.minX)) * (fW - fPad.l - fPad.r);
  const forestTicks = useMemo(() => {
    const raw = niceTicks(forestGeometry.minX, forestGeometry.maxX, narrowForest ? 4 : 5);
    if (!raw.includes(0) && forestGeometry.minX <= 0 && forestGeometry.maxX >= 0) {
      raw.push(0);
      raw.sort((a, b) => a - b);
    }
    const filtered: number[] = [];
    for (const v of raw) {
      if (filtered.every((prev) => Math.abs(fMapX(v) - fMapX(prev)) > 48)) {
        filtered.push(v);
      }
    }
    return filtered;
  }, [forestGeometry, fW, fPad.l, fPad.r, narrowForest]);

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">02 / {t(lang, 'ablEyebrow')}</div>
          <h1>{lang === 'zh' ? '单变量受控消融与确定性实验室' : 'Controlled Ablations & Deterministic Labs'}</h1>
          <p className="section-desc">
            {lang === 'zh'
              ? '每套消融严格锁定除单因子外的全部超参数与种子；支持点击任意实验臂重设 ΔBPB 对照锚点。'
              : 'Every ablation locks seeds, data order, and matched FLOPs except the manipulated factor. Click any arm to dynamically re-anchor ΔBPB.'}
          </p>
        </div>
        <EpistemicBadge kind="measured" lang={lang} detail={`${suites.length} ${lang === 'zh' ? '套消融' : 'suites'}`} />
      </div>

      <div className="sub-toolbar">
        <TabList
          ariaLabel={lang === 'zh' ? '消融工作区视图' : 'Ablations Workspace Views'}
          value={sub}
          onChange={(next) => {
            setSub(next);
            onSubChange?.(next);
            if (next !== 'suites') onRequestLabs?.();
          }}
          options={[
            { id: 'suites', label: t(lang, 'suitesHeading'), count: suites.length },
            { id: 'labs', label: t(lang, 'labsHeading'), count: labs.length || 45 },
            { id: 'tracks', label: t(lang, 'tracksHeading') },
          ]}
        />
      </div>

      {sub === 'suites' && suites.length > 0 && (
        <div className="ablation-shell">
          <aside className="ablation-sidebar" aria-label={t(lang, 'suitesHeading')}>
            <input
              type="search"
              aria-label={lang === 'zh' ? '筛选消融套件' : 'Filter ablation suites'}
              placeholder={lang === 'zh' ? '筛选消融套件...' : `Filter ${suites.length} suites...`}
              value={suiteQuery}
              onChange={(e) => setSuiteQuery(e.target.value)}
            />
            {filteredSuites.map((s) => {
              const active = activeSuite?.suite === s.suite;
              return (
                <button
                  key={s.suite}
                  type="button"
                  className={`suite-nav-btn ${active ? 'active' : ''}`}
                  onClick={() => {
                    setSelectedSuiteId(s.suite);
                    setCustomAnchorArm(null);
                  }}
                >
                  <span className="suite-nav-title">{suiteTitle(s)}</span>
                  <span className="suite-nav-meta mono">
                    <span>{s.results.length} {lang === 'zh' ? '臂' : 'arms'}</span>
                    <span>·</span>
                    <span style={{ overflowWrap: 'anywhere' }}>{s.anchor_arm}</span>
                  </span>
                </button>
              );
            })}
          </aside>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 16, minWidth: 0 }}>
            <div className="ablation-mobile-filters">
              <input
                type="search"
                aria-label={lang === 'zh' ? '筛选消融套件' : 'Filter ablation suites'}
                placeholder={lang === 'zh' ? '筛选消融套件...' : `Filter ${suites.length} suites...`}
                value={suiteQuery}
                onChange={(e) => setSuiteQuery(e.target.value)}
              />
              {filteredSuites.length > 0 && (
                <select
                  className="ablation-mobile-select"
                  aria-label={t(lang, 'suitesHeading')}
                  value={activeSuite?.suite ?? ''}
                  onChange={(e) => {
                    setSelectedSuiteId(e.target.value);
                    setCustomAnchorArm(null);
                  }}
                >
                  {filteredSuites.map((s) => (
                    <option key={s.suite} value={s.suite}>
                      {suiteTitle(s)} ({s.results.length} {lang === 'zh' ? '臂' : 'arms'})
                    </option>
                  ))}
                </select>
              )}
            </div>

            {activeSuite ? (
              <div className="card">
                <div className="card-head">
                  <div>
                    <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap', marginBottom: 4 }}>
                      <span className="pill mono">{activeSuite.suite}</span>
                      <span className="pill">{localizeTerm(activeSuite.axis, lang)}</span>
                      {!isOriginalAnchor && (
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => setCustomAnchorArm(null)}
                        >
                          {lang === 'zh' ? `恢复默认锚点 (${activeSuite.anchor_arm})` : `Reset Anchor (${activeSuite.anchor_arm})`}
                        </button>
                      )}
                    </div>
                    <h2 className="card-title">{suiteTitle(activeSuite)}</h2>
                    <p className="card-sub">
                      {lang === 'zh'
                        ? activeSuite.zh_description ?? SUITE_ZH_DESCRIPTIONS[activeSuite.suite] ?? activeSuite.description
                        : activeSuite.description}
                    </p>
                    {!isOriginalAnchor && (
                      <p style={{ margin: '6px 0 0', fontSize: 12, color: 'var(--warn)' }}>
                        {lang === 'zh'
                          ? `当前已重设为自定义锚点；95% 配对置信区间仅针对默认锚点 (${activeSuite.anchor_arm}) 计算。`
                          : `Re-anchored to ${effectiveAnchorName}; paired 95% CIs are defined only against the default suite anchor (${activeSuite.anchor_arm}).`}
                      </p>
                    )}
                  </div>
                  <div className="factor-anchor-pill mono">
                    <span style={{ color: 'var(--muted)' }}>{t(lang, 'anchorWord')}:</span>
                    {renderArmTokens(effectiveAnchorName)}
                  </div>
                </div>

              {/* Cochrane Forest / Lollipop ΔBPB Plot */}
              <div className="surface-inset" style={{ marginBottom: 14 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 6 }}>
                  <strong style={{ fontSize: 13, color: 'var(--ink-strong)' }}>
                    <TermTooltip term="crn" lang={lang}>
                      {lang === 'zh' ? 'ΔBPB 森林误差图（相对当前锚点）' : 'ΔBPB Forest Plot vs Selected Anchor'}
                    </TermTooltip>
                  </strong>
                  <span style={{ fontSize: 12, color: 'var(--muted)' }}>{t(lang, 'forestReanchorHint')}</span>
                </div>

                <div className="plot-shell" ref={forestWrapRef}>
                  <svg
                    viewBox={`0 0 ${fW} ${fH}`}
                    style={{ width: '100%', maxWidth: '100%', height: 'auto', display: 'block' }}
                    role="group"
                    aria-label={suiteTitle(activeSuite)}
                  >
                    {/* Shaded random-chance delta noise band centered at 0 */}
                    {forestGeometry.band > 0 && (
                      <rect
                        x={fMapX(-forestGeometry.band)}
                        y={fPad.t}
                        width={Math.max(2, fMapX(forestGeometry.band) - fMapX(-forestGeometry.band))}
                        height={fH - fPad.t - fPad.b}
                        fill="var(--warn-tint)"
                      />
                    )}
                    {/* Zero reference vertical line */}
                    <line
                      x1={fMapX(0)}
                      y1={fPad.t - 4}
                      x2={fMapX(0)}
                      y2={fH - fPad.b}
                      stroke="var(--ink-soft)"
                      strokeDasharray="4 3"
                      strokeWidth={1.5}
                    />
                    <text
                      x={Math.max(fPad.l + 44, Math.min(fW - fPad.r - 44, fMapX(0)))}
                      y={14}
                      textAnchor="middle"
                      fontSize={11}
                      fill="var(--muted)"
                    >
                      {t(lang, 'forestZeroDelta')}
                    </text>

                    {deltaRows.map((row, idx) => {
                      const cy = fPad.t + idx * fRowH + fRowH / 2;
                      const x = fMapX(row.deltaBpb);
                      const fair = resolveFairnessDisplay(row.arm, lang);
                      const col = row.isAnchor
                        ? 'var(--cta)'
                        : !row.ci
                          ? 'var(--ink-soft)'
                          : row.deltaBpb < 0 && row.ci.high < 0
                            ? 'var(--ok)'
                            : row.deltaBpb > 0 && row.ci.low > 0
                              ? 'var(--err)'
                              : 'var(--info)';
                      const isHov = hoveredArm === row.arm.arm;
                      return (
                        <g
                          key={row.arm.arm}
                          style={{ cursor: 'pointer' }}
                          tabIndex={0}
                          role="button"
                          aria-label={`${row.arm.arm}: ${row.isAnchor ? (lang === 'zh' ? '锚点 0.0000' : 'anchor 0.0000') : fmtSigned(row.deltaBpb, 4)}`}
                          onMouseEnter={() => setHoveredArm(row.arm.arm)}
                          onMouseLeave={() => setHoveredArm(null)}
                          onClick={() => setCustomAnchorArm(row.arm.arm)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              setCustomAnchorArm(row.arm.arm);
                            }
                          }}
                        >
                          <rect
                            x={4}
                            y={cy - fRowH / 2 + 2}
                            width={fW - 8}
                            height={fRowH - 4}
                            rx={4}
                            fill={row.isAnchor ? 'var(--cta-tint)' : isHov ? 'var(--surface)' : 'transparent'}
                          />
                          <text
                            x={fPad.l - 10}
                            y={cy}
                            textAnchor="end"
                            dominantBaseline="middle"
                            fontSize={narrowForest ? 11 : 12}
                            fontWeight={row.isAnchor ? 700 : 500}
                            fill={fair.protocolValid ? 'var(--ink-strong)' : 'var(--muted)'}
                          >
                            <title>{row.arm.arm}</title>
                            {row.arm.arm.length > maxArmChars
                              ? `${row.arm.arm.slice(0, Math.max(6, Math.floor(maxArmChars * 0.48)))}…${row.arm.arm.slice(-Math.max(5, Math.floor(maxArmChars * 0.44)))}`
                              : row.arm.arm}
                          </text>
                          <line x1={fMapX(0)} y1={cy} x2={x} y2={cy} stroke={col} strokeWidth={1.6} opacity={0.45} />
                          {row.ci && !row.isAnchor && (
                            <>
                              <line
                                x1={fMapX(row.ci.low)}
                                y1={cy}
                                x2={fMapX(row.ci.high)}
                                y2={cy}
                                stroke={col}
                                strokeWidth={2.2}
                              />
                              <line x1={fMapX(row.ci.low)} y1={cy - 4} x2={fMapX(row.ci.low)} y2={cy + 4} stroke={col} strokeWidth={1.6} />
                              <line x1={fMapX(row.ci.high)} y1={cy - 4} x2={fMapX(row.ci.high)} y2={cy + 4} stroke={col} strokeWidth={1.6} />
                            </>
                          )}
                          <circle
                            cx={x}
                            cy={cy}
                            r={row.isAnchor ? 5.5 : 4.5}
                            fill={col}
                            stroke="var(--surface)"
                            strokeWidth={1.5}
                          />
                          <text
                            x={fW - fPad.r + 10}
                            y={cy}
                            dominantBaseline="middle"
                            fontSize={11.5}
                            fontFamily="var(--font-mono)"
                            fill={col}
                            fontWeight={600}
                          >
                            {row.isAnchor ? '0.0000' : fmtSigned(row.deltaBpb, 4)}
                          </text>
                        </g>
                      );
                    })}

                    {forestTicks.map((tv) => {
                      const tx = fMapX(tv);
                      return (
                        <g key={`tick-${tv.toFixed(5)}`}>
                          <line x1={tx} y1={fH - fPad.b} x2={tx} y2={fH - fPad.b + 4} stroke="var(--line-strong)" />
                          <text x={tx} y={fH - fPad.b + 14} textAnchor="middle" fontSize={10} fontFamily="var(--font-mono)" fill="var(--muted)">
                            {tv === 0 ? '0' : fmtSigned(tv, 3)}
                          </text>
                        </g>
                      );
                    })}
                    <text x={fPad.l} y={fH - 6} fontSize={11} fill="var(--ok)">{t(lang, 'betterBpb')}</text>
                    <text x={fW - fPad.r} y={fH - 6} textAnchor="end" fontSize={11} fill="var(--err)">{t(lang, 'worseBpb')}</text>
                  </svg>
                </div>
                <div className="constellation-legend" style={{ marginTop: 8 }}>
                  <span className="legend-dot"><i style={{ background: 'var(--cta)' }} />{lang === 'zh' ? '对照锚点' : 'Anchor'}</span>
                  <span className="legend-dot"><i style={{ background: 'var(--ok)' }} />{lang === 'zh' ? 'CI < 0 (显著优于)' : 'CI < 0 (Superior)'}</span>
                  <span className="legend-dot"><i style={{ background: 'var(--err)' }} />{lang === 'zh' ? 'CI > 0 (显著弱于)' : 'CI > 0 (Inferior)'}</span>
                  <span className="legend-dot"><i style={{ background: 'var(--info)' }} />{lang === 'zh' ? '跨越 0 线' : 'Crosses 0'}</span>
                  {forestGeometry.band > 0 && (
                    <span className="legend-dot">
                      <i style={{ background: 'var(--warn-tint)', border: '1px solid var(--warn)', borderRadius: 2 }} />
                      {lang === 'zh' ? '±噪声带' : '±Noise Band'}
                    </span>
                  )}
                </div>
              </div>

              <div className="table-wrap">
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th>{t(lang, 'armWord')}</th>
                      <th>{lang === 'zh' ? '公平性 / 相对锚点' : 'Protocol / vs Anchor'}</th>
                      <th className="num">{t(lang, 'valBpb')}</th>
                      <th className="num">ΔBPB</th>
                      <th className="num">{lang === 'zh' ? '95% 配对 CI' : '95% Paired CI'}</th>
                      {hasExtrap && <th className="num">{lang === 'zh' ? '2× 外推 BPB' : '2× Extrap BPB'}</th>}
                      <th className="num">{t(lang, 'mqarAcc')}</th>
                      <th className="num">{t(lang, 'paramsActive')}</th>
                      <th className="num">{t(lang, 'flopsPerTok')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {deltaRows.map(({ arm, deltaBpb, ci, isAnchor }) => {
                      const fair = resolveFairnessDisplay(arm, lang);
                      return (
                        <tr
                          key={arm.arm}
                          className={isAnchor ? 'row-selected' : undefined}
                        >
                          <td className="mono" style={{ fontWeight: isAnchor ? 700 : 500 }}>
                            <button
                              type="button"
                              className="row-anchor-btn mono"
                              style={{ fontWeight: isAnchor ? 700 : 500 }}
                              onClick={() => setCustomAnchorArm(arm.arm)}
                            >
                              {renderArmTokens(arm.arm)}
                            </button>
                          </td>
                          <td>
                            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                              <span className={`status-badge ${fair.tone}`} title={fair.tooltip}>{fair.label}</span>
                              {isAnchor ? (
                                <span className="status-badge anchor">{lang === 'zh' ? '当前锚点' : 'ANCHOR'}</span>
                              ) : isOriginalAnchor ? (
                                <span className={`status-badge ${fair.vsAnchorTone}`}>{fair.vsAnchorLabel}</span>
                              ) : (
                                <span className="status-badge info">
                                  {lang === 'zh' ? '重锚定（无配对CI）' : 'Re-anchored (no CI)'}
                                </span>
                              )}
                            </div>
                          </td>
                          <td className="num mono">{fmtNum(arm.val_bpb, 4)}</td>
                          <td
                            className="num mono"
                            style={{
                              fontWeight: 600,
                              color: isAnchor
                                ? 'var(--muted)'
                                : !ci
                                  ? 'var(--ink-strong)'
                                  : deltaBpb < 0 && ci.high < 0
                                    ? 'var(--ok)'
                                    : deltaBpb > 0 && ci.low > 0
                                      ? 'var(--err)'
                                      : 'var(--ink-strong)',
                            }}
                          >
                            {isAnchor ? '0.0000' : fmtSigned(deltaBpb, 4)}
                          </td>
                          <td className="num mono">
                            {isAnchor
                              ? '—'
                              : ci
                                ? `[${fmtNum(ci.low, 3)}, ${fmtNum(ci.high, 3)}]`
                                : '—'}
                          </td>
                          {hasExtrap && (
                            <td className="num mono">
                              {typeof arm.extrap_val_bpb === 'number' ? fmtNum(arm.extrap_val_bpb, 4) : '—'}
                            </td>
                          )}
                          <td className="num mono">{fmtPct(arm.mqar_acc, 1)}</td>
                          <td className="num mono">{fmtCount(arm.params_active)}</td>
                          <td className="num mono">{fmtFlops(arm.flops_per_token)}</td>
                        </tr>
                      );
                    })}
                </tbody>
                </table>
              </div>
            </div>
            ) : (
              <div className="empty-state">{t(lang, 'noResults')}</div>
            )}
          </div>
        </div>
      )}

      {sub === 'labs' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="card" style={{ padding: '12px 14px', display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
              <input
                type="search"
                aria-label={lang === 'zh' ? '筛选实验室' : 'Filter hypothesis labs'}
                placeholder={lang === 'zh' ? `筛选 ${labs.length || 45} 项实验室...` : `Filter ${labs.length || 45} labs...`}
                value={labQuery}
                onChange={(e) => setLabQuery(e.target.value)}
                style={{ flex: '1 1 220px' }}
              />
              <select
                className="mobile-only-select"
                aria-label={lang === 'zh' ? '按类别筛选实验室' : 'Filter lab category'}
                value={labCategory}
                onChange={(e) => setLabCategory(e.target.value)}
              >
                {labCategories.map((cat) => (
                  <option key={cat} value={cat}>
                    {cat === 'all' ? t(lang, 'categoryAll') : localizeTerm(cat, lang)}
                  </option>
                ))}
              </select>
              {filteredLabs.length > 0 && (
                <select
                  className="ablation-mobile-select"
                  aria-label={t(lang, 'labsHeading')}
                  value={activeLab?.id ?? ''}
                  onChange={(e) => setSelectedLabId(e.target.value)}
                >
                  {filteredLabs.map((l) => (
                    <option key={l.id} value={l.id}>
                      {lang === 'zh' && l.zh_title ? l.zh_title : l.title}
                    </option>
                  ))}
                </select>
              )}
            </div>
            <div className="chip-list hide-mobile">
              {labCategories.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  aria-pressed={labCategory === cat}
                  className={`family-chip ${labCategory === cat ? 'active' : ''}`}
                  onClick={() => setLabCategory(cat)}
                >
                  {cat === 'all' ? t(lang, 'categoryAll') : localizeTerm(cat, lang)}
                </button>
              ))}
            </div>
          </div>

          <div className="ablation-shell">
            <aside className="ablation-sidebar" aria-label={t(lang, 'labsHeading')}>
              {labsLoading && !labs.length ? (
                <div className="empty-state">{lang === 'zh' ? '加载实验数据...' : 'Loading labs...'}</div>
              ) : filteredLabs.length === 0 ? (
                <div className="empty-state">{t(lang, 'noResults')}</div>
              ) : (
                filteredLabs.map((l) => {
                  const title = lang === 'zh' && l.zh_title ? l.zh_title : l.title;
                  return (
                    <button
                      key={l.id}
                      type="button"
                      aria-pressed={activeLab?.id === l.id}
                      className={`suite-nav-btn ${activeLab?.id === l.id ? 'active' : ''}`}
                      onClick={() => setSelectedLabId(l.id)}
                    >
                      <span className="suite-nav-title">{title}</span>
                      <span className="suite-nav-meta mono">
                        <span>{localizeTerm(l.category, lang)}</span>
                        <span>·</span>
                        <span>{localizeTerm(l.verdict, lang)}</span>
                      </span>
                    </button>
                  );
                })
              )}
            </aside>

            <div className="card">
              {activeLab ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                  <div className="card-head" style={{ marginBottom: 0 }}>
                    <div>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 4 }}>
                        <span className="pill mono">{activeLab.id}</span>
                        <span className="pill">{localizeTerm(activeLab.category, lang)}</span>
                        <span className={`status-badge ${activeLab.verdict === 'verified' ? 'ok' : activeLab.verdict === 'falsified' ? 'err' : 'info'}`}>
                          {localizeTerm(activeLab.verdict, lang)}
                        </span>
                      </div>
                      <h2 className="card-title">
                        {lang === 'zh' && activeLab.zh_title ? activeLab.zh_title : activeLab.title}
                      </h2>
                    </div>
                  </div>

                  <div className="three-col">
                    <div className="surface-inset">
                      <strong style={{ fontSize: 12.5, color: 'var(--ink-strong)' }}>{t(lang, 'hypothesisWord')}</strong>
                      <p style={{ margin: '5px 0 0', fontSize: 13 }}>{activeLab.hypothesis}</p>
                    </div>
                    <div className="surface-inset">
                      <strong style={{ fontSize: 12.5, color: 'var(--ink-strong)' }}>{t(lang, 'controlsWord')}</strong>
                      <p style={{ margin: '5px 0 0', fontSize: 13 }}>{activeLab.controls}</p>
                    </div>
                    <div className="surface-inset">
                      <strong style={{ fontSize: 12.5, color: 'var(--ink-strong)' }}>{t(lang, 'caveatWord')}</strong>
                      <p style={{ margin: '5px 0 0', fontSize: 13 }}>{activeLab.caveat}</p>
                    </div>
                  </div>

                  <div>
                    <h3 style={{ margin: '0 0 8px', fontSize: 13.5, color: 'var(--ink-strong)' }}>
                      {lang === 'zh' ? '关键测量读数' : 'Measured Telemetry Readouts'}
                    </h3>
                    <div className="table-wrap">
                      <table className="ed-table">
                        <thead>
                          <tr>
                            <th>{lang === 'zh' ? '指标项' : 'Telemetry Key'}</th>
                            <th className="num">{lang === 'zh' ? '测量读数' : 'Measured Value'}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(activeLab.metrics ?? {}).slice(0, 12).map(([k, v]) => (
                            <tr key={k}>
                              <td className="mono">{configLabel(k, lang)}</td>
                              <td className="num mono" style={{ overflowWrap: 'anywhere', whiteSpace: 'normal' }}>
                                {formatTelemetryValue(v, lang)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="empty-state">{t(lang, 'noResults')}</div>
              )}
            </div>
          </div>
        </div>
      )}

      {sub === 'tracks' && (
        verticalTracks ? (
          <div className="two-col">
            <div className="card">
              <div className="card-head">
                <div>
                  <h2 className="card-title">{t(lang, 'dlmTitle')}</h2>
                  <p className="card-sub">{verticalTracks.dlm_multiepoch.interpretation}</p>
                </div>
                <span className="pill mono">
                  {verticalTracks.dlm_multiepoch.epochs} {lang === 'zh' ? '轮' : 'epochs'} × {verticalTracks.dlm_multiepoch.steps_per_epoch} {lang === 'zh' ? '步' : 'steps'}
                </span>
              </div>
              <div className="table-wrap">
                <table className="ed-table compact-first">
                  <thead>
                    <tr>
                      <th>{lang === 'zh' ? '训练范式' : 'Regime'}</th>
                      <th className="num">{lang === 'zh' ? '首轮训练 Loss' : 'Epoch 1 Train'}</th>
                      <th className="num">{lang === 'zh' ? '末轮训练 Loss' : 'Final Train'}</th>
                      <th className="num">{lang === 'zh' ? '首轮验证 Loss' : 'Epoch 1 Val'}</th>
                      <th className="num">{lang === 'zh' ? '末轮验证 Loss' : 'Final Val'}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(verticalTracks.dlm_multiepoch.curves ?? {}).map(([name, curve]) => {
                      const tr = curve.train_loss ?? [];
                      const va = curve.val_loss ?? [];
                      return (
                        <tr key={name}>
                          <td className="mono" style={{ fontWeight: 600 }}>{name}</td>
                          <td className="num mono">{fmtNum(tr[0], 3)}</td>
                          <td className="num mono">{fmtNum(tr[tr.length - 1], 3)}</td>
                          <td className="num mono">{fmtNum(va[0], 3)}</td>
                          <td className="num mono">{fmtNum(va[va.length - 1], 3)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <div className="card-head">
                <div>
                  <h2 className="card-title">{lang === 'zh' ? 'RLVR 重要性修正赛道' : 'RLVR Off-Policy Correction Track'}</h2>
                  <p className="card-sub">
                    {lang === 'zh'
                      ? 'CPU 机制验证：截断重要性采样 (TIS) 与策略偏移噪声对照。'
                      : 'CPU mechanism probe comparing truncated importance sampling (TIS) under policy-mismatch noise.'}
                  </p>
                </div>
              </div>
              <div className="table-wrap">
                <table className="ed-table compact-first">
                  <thead>
                    <tr>
                      <th>{t(lang, 'algorithmWord')}</th>
                      <th>{t(lang, 'tisWord')}</th>
                      <th className="num">{t(lang, 'noiseWord')}</th>
                      <th className="num">{t(lang, 'rewardWord')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {verticalTracks.rlvr_compare.map((row, idx) => (
                      <tr key={`${row.algorithm}-${idx}`}>
                        <td className="mono" style={{ fontWeight: 600 }}>{row.algorithm}</td>
                        <td>
                          <span className={`status-badge ${row.use_tis ? 'ok' : 'info'}`}>
                            {row.use_tis ? t(lang, 'tisOn') : t(lang, 'tisOff')}
                          </span>
                        </td>
                        <td className="num mono">{fmtNum(row.mismatch_noise, 3)}</td>
                        <td className="num mono">{fmtNum(row.final_metrics?.reward ?? row.final_metrics?.mean_reward ?? 0, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {verticalTracks.multimodal_demo && (
              <div className="card">
                <div className="card-head">
                  <div>
                    <h2 className="card-title">{lang === 'zh' ? '原生多模态参考赛道' : 'Multimodal Reference Track'}</h2>
                    <p className="card-sub">
                      {verticalTracks.multimodal_demo.note ??
                        (lang === 'zh' ? '紧凑 CPU 视觉前缀嵌入验证骨架。' : 'Compact CPU multimodal prefix-embedding verification scaffold.')}
                    </p>
                  </div>
                  <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                    <span className="pill mono">{verticalTracks.multimodal_demo.tier}</span>
                    <span className="status-badge ok">{localizeTerm(verticalTracks.multimodal_demo.status, lang)}</span>
                  </div>
                </div>
                <div className="table-wrap">
                  <table className="ed-table compact-first">
                    <thead>
                      <tr>
                        <th>{lang === 'zh' ? '验证项' : 'Check Field'}</th>
                        <th>{lang === 'zh' ? '测量读数' : 'Recorded Value'}</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>{lang === 'zh' ? '主干预设' : 'Preset'}</td>
                        <td className="mono" style={{ fontWeight: 600 }}>{verticalTracks.multimodal_demo.preset}</td>
                      </tr>
                      <tr>
                        <td>{lang === 'zh' ? '位置编码' : 'Position Encoding'}</td>
                        <td className="mono">{verticalTracks.multimodal_demo.pe}</td>
                      </tr>
                      <tr>
                        <td>{lang === 'zh' ? '视觉 / 文本词元' : 'Vision / Text Tokens'}</td>
                        <td className="mono">{verticalTracks.multimodal_demo.vision_tokens} / {verticalTracks.multimodal_demo.text_tokens}</td>
                      </tr>
                      <tr>
                        <td>{lang === 'zh' ? '前向损失' : 'Loss'}</td>
                        <td className="mono">{fmtNum(verticalTracks.multimodal_demo.loss, 4)}</td>
                      </tr>
                      <tr>
                        <td>{lang === 'zh' ? '梯度有限性' : 'Grads Finite'}</td>
                        <td>
                          <span className={`status-badge ${verticalTracks.multimodal_demo.grads_finite ? 'ok' : 'err'}`}>
                            {verticalTracks.multimodal_demo.grads_finite ? t(lang, 'passLabel') : t(lang, 'driftLabel')}
                          </span>
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            <div className="card">
              <div className="card-head">
                <div>
                  <h2 className="card-title">{t(lang, 'gymTitle')}</h2>
                  <p className="card-sub">
                    {verticalTracks.gym_demo.note ??
                      (lang === 'zh' ? '受限前向/反向冒烟检查与 HMAC 预算账本。' : 'Bounded synthetic forward/backward smoke check and HMAC budget ledger.')}
                  </p>
                </div>
                <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                  <span className="status-badge ok">{localizeTerm(verticalTracks.gym_demo.status, lang)}</span>
                  <span className={`status-badge ${verticalTracks.gym_demo.evidence_verified ? 'ok' : 'err'}`}>
                    {lang === 'zh'
                      ? (verticalTracks.gym_demo.evidence_verified ? 'HMAC 已验签' : 'HMAC 未验签')
                      : (verticalTracks.gym_demo.evidence_verified ? 'HMAC Verified' : 'HMAC Unverified')}
                  </span>
                </div>
              </div>
              <div className="table-wrap">
                <table className="ed-table compact-first">
                  <thead>
                    <tr>
                      <th>{lang === 'zh' ? '账本项' : 'Ledger Field'}</th>
                      <th>{lang === 'zh' ? '数值 / 状态' : 'Recorded Value'}</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>{lang === 'zh' ? '执行状态' : 'Execution Status'}</td>
                      <td className="mono">{localizeTerm(verticalTracks.gym_demo.status, lang)}</td>
                    </tr>
                    <tr>
                      <td>{lang === 'zh' ? '冒烟校验' : 'Smoke Check'}</td>
                      <td>
                        <span className={`status-badge ${verticalTracks.gym_demo.smoke_passed ? 'ok' : 'err'}`}>
                          {verticalTracks.gym_demo.smoke_passed ? t(lang, 'passLabel') : t(lang, 'driftLabel')}
                        </span>
                      </td>
                    </tr>
                    <tr>
                      <td>{lang === 'zh' ? '总 FLOPs 预算' : 'Total FLOPs Budget'}</td>
                      <td className="mono">{fmtFlops(typeof verticalTracks.gym_demo.budget_after?.total_flops === 'number' ? verticalTracks.gym_demo.budget_after.total_flops : undefined)}</td>
                    </tr>
                    <tr>
                      <td>{lang === 'zh' ? '已消耗 FLOPs' : 'Spent FLOPs'}</td>
                      <td className="mono">{fmtFlops(typeof verticalTracks.gym_demo.budget_after?.spent_flops === 'number' ? verticalTracks.gym_demo.budget_after.spent_flops : undefined)}</td>
                    </tr>
                    <tr>
                      <td>{lang === 'zh' ? '剩余可用预算' : 'Available FLOPs'}</td>
                      <td className="mono">{fmtFlops(typeof verticalTracks.gym_demo.budget_after?.available_flops === 'number' ? verticalTracks.gym_demo.budget_after.available_flops : undefined)}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        ) : (
          <div className="empty-state">{lang === 'zh' ? '正在加载垂直赛道数据...' : 'Loading vertical tracks...'}</div>
        )
      )}
    </section>
  );
};
