import type {
  AblationArm,
  AblationSuite,
  Ci95Value,
  CiBounds,
  ConfigSummary,
  IsoFlopRow,
  Lang,
  Mds6AxisKey,
  Mds6Diagnostics,
  NoiseFloorInfo,
  PresetRecord,
  TrackId,
} from './types';
import { LINEAR_MIXERS, SPARSE_MIXERS } from './math.ts';

export const TRACK_ORDER: readonly TrackId[] = [
  'all',
  'dense',
  'moe_240_tpp',
  'hybrid',
  'looped',
  'sparse',
  'residual',
];

export const TRACK_LABELS: Record<TrackId, { en: string; zh: string }> = {
  all: { en: 'All Tracks', zh: '全部赛道' },
  dense: { en: 'Dense', zh: '稠密 (Dense)' },
  moe_240_tpp: { en: 'MoE 240-TPP', zh: 'MoE 240-TPP' },
  hybrid: { en: 'Hybrid', zh: '混合架构' },
  looped: { en: 'Looped', zh: '循环深度' },
  sparse: { en: 'Sparse', zh: '稀疏注意力' },
  residual: { en: 'Residual', zh: '残差通道' },
};

export function trackLabel(track: TrackId, lang: Lang): string {
  return TRACK_LABELS[track]?.[lang] ?? track;
}

const BASELINE_PRESETS = new Set(['dense_gqa', 'dense_mha', 'dense_full', 'mha_no_ve']);
const MEMORY_PRESETS = new Set([
  'engram_gqa', 'engram_mla', 'xgram_gqa', 'memory_attn_gqa', 'pkm_gqa', 'pkm_moe',
  'ple_stem_gqa', 'cartridge_gqa', 'cplm_gqa', 'smear_backout_gqa', 'sps_gqa', 'hnet_chunk_gqa', 'oe_gqa',
]);
const KV_FRIENDLY_MIXERS = new Set(['mla', 'tpa', 'yoco', 'yoco_pp', 'gva', 'mova', 'kv_mirror', 'orthros']);
const KV_FRIENDLY_PRESETS = new Set(['dense_mqa', 'kv_equal_gqa', 'cla_gqa', 'ced_gqa', 'gated_mla']);

/** Resolve architectural family from loaded atlas or row config_summary when atlas is lazy-unloaded. */
export function inferRunFamily(row: Pick<IsoFlopRow, 'preset' | 'family' | 'config_summary'>, presets?: Map<string, PresetRecord>): string {
  const fromAtlas = presets?.get(row.preset)?.family;
  if (fromAtlas) return fromAtlas;
  if (row.family) return row.family;

  const name = row.preset;
  if (BASELINE_PRESETS.has(name)) return 'baseline';

  const cs = row.config_summary;
  if (cs?.loop_mode && cs.loop_mode !== 'none') return 'looped';
  if (name.startsWith('loop_') || name === 't3_looped_moe') return 'looped';

  const isHybrid =
    (cs?.hybrid_global_every ?? 0) > 0 ||
    (cs?.layer_mixers?.length ?? 0) > 0 ||
    cs?.mixer === 'hymba' ||
    name.includes('hybrid') ||
    name === 'k3' ||
    name === 'llama4_irope' ||
    name === 'gemma4_hybrid';
  if (isHybrid) return 'hybrid';

  if ((cs?.memory_aug && cs.memory_aug !== 'none') || MEMORY_PRESETS.has(name)) return 'memory';
  if (cs?.mixer && LINEAR_MIXERS.has(cs.mixer)) return 'linear';
  if (cs?.mixer && SPARSE_MIXERS.has(cs.mixer)) return 'sparse';
  if ((cs?.mixer && KV_FRIENDLY_MIXERS.has(cs.mixer)) || (cs?.kv_share_mode && cs.kv_share_mode !== 'none') || KV_FRIENDLY_PRESETS.has(name)) {
    return 'kv_friendly';
  }
  if (cs?.ffn === 'moe' || cs?.ffn === 'latent_moe') return 'moe';
  if (cs?.residual && cs.residual !== 'prenorm') return 'residual';
  return 'others';
}

function normalizeExplicitTrack(raw: string | undefined): TrackId | null {
  if (!raw) return null;
  const s = raw.trim().toLowerCase().replace(/[\s-]+/g, '_');
  if (s === 'dense') return 'dense';
  if (s === 'moe' || s === 'moe_240_tpp' || s === '240_tpp' || s === 'moe_240tpp') return 'moe_240_tpp';
  if (s === 'hybrid') return 'hybrid';
  if (s === 'looped' || s === 'loop') return 'looped';
  if (s === 'sparse') return 'sparse';
  if (s === 'residual') return 'residual';
  return null;
}

export function isMoeRun(row: IsoFlopRow, presets?: Map<string, PresetRecord>): boolean {
  const explicit = normalizeExplicitTrack(row.track);
  if (explicit === 'moe_240_tpp') return true;
  if (explicit === 'dense') return false;
  const cs = row.config_summary;
  if (cs?.ffn === 'moe' || cs?.ffn === 'latent_moe') return true;
  if (row.cost_basis === 'algorithmic_top_k' && (cs?.moe_num_experts ?? (row.moe_expert_dim ? 2 : 0)) > 1) return true;
  return inferRunFamily(row, presets) === 'moe';
}

/** Check whether an IsoFlopRow belongs to a selected observatory track filter. */
export function matchesTrack(row: IsoFlopRow, track: TrackId, presets?: Map<string, PresetRecord>): boolean {
  if (track === 'all') return true;
  const explicit = normalizeExplicitTrack(row.track);
  if (explicit === track) return true;

  const fam = inferRunFamily(row, presets);
  const cs = row.config_summary;
  const moe = isMoeRun(row, presets);

  if (track === 'moe_240_tpp') return moe;
  if (track === 'dense') return !moe;
  if (track === 'hybrid') {
    return fam === 'hybrid' || (cs?.hybrid_global_every ?? 0) > 0 || (cs?.layer_mixers?.length ?? 0) > 0 || cs?.mixer === 'hymba' || row.preset.includes('hybrid');
  }
  if (track === 'looped') {
    return fam === 'looped' || (cs?.loop_mode !== undefined && cs.loop_mode !== 'none') || (row.loop_repeats ?? cs?.loop_repeats ?? 1) > 1;
  }
  if (track === 'sparse') {
    return fam === 'sparse' || (cs?.mixer !== undefined && SPARSE_MIXERS.has(cs.mixer));
  }
  if (track === 'residual') {
    return fam === 'residual' || (cs?.residual !== undefined && cs.residual !== 'prenorm');
  }
  return false;
}

export const MDS6_AXES: ReadonlyArray<{ key: Mds6AxisKey; en: string; zh: string }> = [
  { key: 'recall_needle', en: 'Recall / NIAH', zh: '关联召回 / NIAH' },
  { key: 'state_tracking', en: 'State Track', zh: '状态跟踪' },
  { key: 'copy_induction', en: 'Copy / Induction', zh: '复制 / 归纳' },
  { key: 'long_context_slope', en: 'Context Slope', zh: '长程斜率' },
  { key: 'tokenizer_audit_bpb', en: 'Tok / BPB', zh: '分词 / BPB' },
  { key: 'spike_forensics', en: 'Spike Health', zh: '尖峰稳健' },
];

const ALLOWED_MDS6_KEYS = new Set<string>(MDS6_AXES.map((a) => a.key));

export interface ExtractedMds6 {
  composite: number | null;
  axes: Record<Mds6AxisKey, number | null>;
  aboveCount: number;
  totalAxes: number;
  allFinite: boolean;
  aboveList: string[];
}

export function extractMds6Scores(mds6?: Mds6Diagnostics | null): ExtractedMds6 | null {
  if (!mds6) return null;
  const axes = {} as Record<Mds6AxisKey, number | null>;
  const vals: number[] = [];
  const inferredAbove: string[] = [];

  for (const { key } of MDS6_AXES) {
    const rawScore =
      mds6.axis_scores?.[key] ??
      mds6.axes?.[key]?.score ??
      (typeof mds6[key] === 'number' ? mds6[key] : undefined);
    const val = typeof rawScore === 'number' && Number.isFinite(rawScore) ? rawScore : null;
    axes[key] = val;
    if (val !== null) vals.push(val);
    if (mds6.axes?.[key]?.above_noise_floor) inferredAbove.push(key);
  }

  const rawAbove = Array.isArray(mds6.axes_above_noise_floor)
    ? mds6.axes_above_noise_floor
    : inferredAbove;
  const aboveList = Array.from(
    new Set(rawAbove.filter((id): id is string => typeof id === 'string' && ALLOWED_MDS6_KEYS.has(id))),
  );

  const composite =
    typeof mds6.composite_score === 'number' && Number.isFinite(mds6.composite_score)
      ? mds6.composite_score
      : vals.length > 0
        ? vals.reduce((a, b) => a + b, 0) / vals.length
        : null;

  if (composite === null && vals.length === 0) return null;

  return {
    composite,
    axes,
    aboveCount: aboveList.length,
    totalAxes: MDS6_AXES.length,
    allFinite: mds6.all_finite ?? vals.length === MDS6_AXES.length,
    aboveList,
  };
}

export function extractNoiseFloor(
  item: {
    above_noise_floor?: boolean;
    noise_floor?: number | NoiseFloorInfo;
    fairness?: { above_noise_floor?: boolean } | null;
  },
): { floor: number | null; deltaBand: number | null; above: boolean | null; zScore: number | null } {
  const nfObj = item.noise_floor && typeof item.noise_floor === 'object' ? item.noise_floor : null;
  const floorRaw = typeof item.noise_floor === 'number'
    ? item.noise_floor
    : nfObj?.floor ?? nfObj?.noise_floor;
  const floor = typeof floorRaw === 'number' && Number.isFinite(floorRaw) ? floorRaw : null;
  const bandRaw = nfObj?.delta_noise_band;
  const deltaBand = typeof bandRaw === 'number' && Number.isFinite(bandRaw) ? bandRaw : null;
  const zRaw = nfObj?.z_score;
  const zScore = typeof zRaw === 'number' && Number.isFinite(zRaw) ? zRaw : null;
  const above =
    typeof item.above_noise_floor === 'boolean'
      ? item.above_noise_floor
      : typeof item.fairness?.above_noise_floor === 'boolean'
        ? item.fairness.above_noise_floor
        : typeof nfObj?.above_noise_floor === 'boolean'
          ? nfObj.above_noise_floor
          : typeof nfObj?.clears_noise_floor === 'boolean'
            ? nfObj.clears_noise_floor
            : null;
  return { floor, deltaBand, above, zScore };
}

export function extractSeedStd(
  row: Pick<IsoFlopRow, 'seed_std'>,
  metric: 'val_bpb' | 'val_loss' | 'mqar_acc' | 'induction_acc' = 'val_bpb',
): number | null {
  const raw = row.seed_std;
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    return metric === 'val_bpb' ? raw : null;
  }
  if (raw && typeof raw === 'object') {
    const val = raw[metric];
    if (typeof val === 'number' && Number.isFinite(val)) return val;
  }
  return null;
}

function readCiPair(raw: unknown): { low: number; high: number } | null {
  if (Array.isArray(raw) && raw.length >= 2) {
    const lo = raw[0];
    const hi = raw[1];
    if (typeof lo === 'number' && typeof hi === 'number' && Number.isFinite(lo) && Number.isFinite(hi)) {
      return { low: Math.min(lo, hi), high: Math.max(lo, hi) };
    }
  }
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    const obj = raw as CiBounds;
    const lo = obj.ci_low ?? obj.low;
    const hi = obj.ci_high ?? obj.high;
    if (typeof lo === 'number' && typeof hi === 'number' && Number.isFinite(lo) && Number.isFinite(hi)) {
      return { low: Math.min(lo, hi), high: Math.max(lo, hi) };
    }
  }
  return null;
}

export function extractCi95(
  item: {
    ci_low?: number;
    ci_high?: number;
    ci_95?: Ci95Value;
    delta_ci_95?: { ci_low?: number; ci_high?: number; low?: number; high?: number } | null;
    paired_bootstrap?: { ci_low?: number; ci_high?: number; low?: number; high?: number } | null;
  },
  key?: string,
): { low: number; high: number } | null {
  if (key === 'delta_val_bpb') {
    const fromDelta = readCiPair(item.delta_ci_95);
    if (fromDelta) return fromDelta;
    const fromBootstrap = readCiPair(item.paired_bootstrap);
    if (fromBootstrap) return fromBootstrap;
    if (item.ci_95 && typeof item.ci_95 === 'object' && !Array.isArray(item.ci_95)) {
      const map = item.ci_95 as Record<string, unknown>;
      if (map.delta_val_bpb) {
        const keyed = readCiPair(map.delta_val_bpb);
        if (keyed) return keyed;
      }
    }
    return null;
  }

  if (typeof item.ci_low === 'number' && typeof item.ci_high === 'number' && Number.isFinite(item.ci_low) && Number.isFinite(item.ci_high)) {
    return { low: Math.min(item.ci_low, item.ci_high), high: Math.max(item.ci_low, item.ci_high) };
  }
  if (!item.ci_95) return null;
  const direct = readCiPair(item.ci_95);
  if (direct) return direct;
  if (typeof item.ci_95 === 'object' && !Array.isArray(item.ci_95)) {
    const map = item.ci_95 as Record<string, unknown>;
    if (key && map[key]) {
      const keyed = readCiPair(map[key]);
      if (keyed) return keyed;
    }
    for (const fallbackKey of ['delta_val_bpb', 'val_bpb', 'mean']) {
      if (map[fallbackKey]) {
        const found = readCiPair(map[fallbackKey]);
        if (found) return found;
      }
    }
  }
  return null;
}

export function extractProbeScore(
  primary: number | { score?: number; exact_acc?: number; overall_acc?: number; accuracy?: number } | undefined,
  fallback?: number,
): number | undefined {
  if (typeof primary === 'number' && Number.isFinite(primary)) return primary;
  if (primary && typeof primary === 'object') {
    for (const k of ['score', 'exact_acc', 'overall_acc', 'accuracy'] as const) {
      const v = primary[k];
      if (typeof v === 'number' && Number.isFinite(v)) return v;
    }
  }
  return typeof fallback === 'number' && Number.isFinite(fallback) ? fallback : undefined;
}

export interface FairnessDisplay {
  status: 'admitted' | 'provisional' | 'disqualified';
  tone: 'ok' | 'warn' | 'bad';
  label: string;
  rawBadge: string;
  protocolValid: boolean;
  isAnchor: boolean;
  vsAnchor: 'anchor' | 'superior' | 'equivalent' | 'inferior' | 'unpaired' | string;
  vsAnchorLabel: string;
  vsAnchorTone: 'anchor' | 'ok' | 'warn' | 'bad' | 'info';
  evalMode: string | null;
  aboveNoiseFloor: boolean | null;
  reasons: string[];
  tooltip: string;
}

const REASON_LABELS: Record<string, { en: string; zh: string }> = {
  admission_rejected: { en: 'run failed admission', zh: '运行未准入' },
  eval_mode_loss_only_circular_risk: { en: 'loss_only circular evaluation risk', zh: 'loss_only 循环评估风险' },
  circular_probe_collapse: { en: 'circular probe reweighting detected', zh: '检测到探针循环加权坍缩' },
  rel_flops_err_exceeded: { en: 'preflight FLOPs error > 1%', zh: '预检 FLOPs 误差超过 1%' },
  cumulative_flops_err_exceeded: { en: 'cumulative FLOPs error > 2%', zh: '累计 FLOPs 误差超过 2%' },
  rel_tokens_err_exceeded: { en: 'token budget mismatch > 1%', zh: '词元预算误差超过 1%' },
  rel_params_err_exceeded: { en: 'active parameter alignment > 15%', zh: '激活参数对齐偏差超过 15%' },
  max_grad_norm_exceeded: { en: 'gradient norm threshold exceeded', zh: '梯度范数超限' },
  runaway_spike_detected: { en: 'training loss/telemetry spike detected', zh: '检测到训练尖峰告警' },
  not_statistically_significant: { en: '95% paired bootstrap CI includes 0', zh: '95% 配对自助置信区间包含 0' },
  statistically_inferior_to_anchor: { en: 'statistically worse than anchor', zh: '统计上显著弱于对照锚点' },
  within_random_chance_noise_floor: { en: 'within random-chance noise floor', zh: '处于随机猜测噪声基底范围内' },
  hpo_lr_tuning_mismatch: { en: 'HPO LR tuning parity mismatch', zh: 'HPO 学习率调优不对等' },
  hpo_trial_budget_exceeded: { en: 'HPO trial budget exceeded', zh: 'HPO 试验次数超出基线预算' },
  hpo_flops_budget_exceeded: { en: 'HPO FLOPs budget exceeded', zh: 'HPO 总算力超出基线预算' },
  wsd_sh_budget_mismatch: { en: 'WSD-SH schedule budget mismatch', zh: 'WSD-SH 调度预算不匹配' },
  hpo_budget_not_matched: { en: 'HPO budget not matched', zh: 'HPO 预算未对齐' },
  hpo_budget_unverified: { en: 'HPO budget parity unverified', zh: 'HPO 预算对等性尚未验证' },
};

export function formatFairnessReason(reason: string, lang: Lang): string {
  return REASON_LABELS[reason]?.[lang] ?? reason.replaceAll('_', ' ');
}

function resolveVsAnchorBadge(
  vsAnchor: string,
  upperBadge: string,
  lang: Lang,
): { vsAnchorLabel: string; vsAnchorTone: 'anchor' | 'ok' | 'warn' | 'bad' | 'info' } {
  if (vsAnchor === 'anchor' || upperBadge === 'ANCHOR') {
    return { vsAnchorLabel: lang === 'zh' ? '对照锚点' : 'ANCHOR', vsAnchorTone: 'anchor' };
  }
  if (vsAnchor === 'inferior' || upperBadge === 'INFERIOR') {
    return { vsAnchorLabel: lang === 'zh' ? '弱于锚点' : 'INFERIOR', vsAnchorTone: 'bad' };
  }
  if (vsAnchor === 'superior' || upperBadge === 'ADMITTED' || upperBadge === 'ORACLE_VERIFIED') {
    return { vsAnchorLabel: lang === 'zh' ? '显著优于锚点' : 'SUPERIOR', vsAnchorTone: 'ok' };
  }
  if (vsAnchor === 'equivalent' || upperBadge === 'WITHIN_NOISE') {
    return { vsAnchorLabel: lang === 'zh' ? '与锚点无显著差异' : 'WITHIN_NOISE', vsAnchorTone: 'warn' };
  }
  return { vsAnchorLabel: lang === 'zh' ? '未配对对照' : 'UNPAIRED', vsAnchorTone: 'info' };
}

const BADGE_RANK_ORDER: Record<string, number> = {
  ANCHOR: 0,
  ADMITTED: 1,
  ORACLE_VERIFIED: 1,
  FAIR_ADMITTED: 1,
  PROVISIONAL: 2,
  PROTOCOL_VALID: 2,
  WITHIN_NOISE: 3,
  INFERIOR: 4,
  CIRCULAR_RISK: 5,
  DISQUALIFIED: 5,
};

/** Return lower-is-better rank for fairness badges so WITHIN_NOISE ranks above INFERIOR. */
export function fairnessBadgeRank(
  badgeOrTarget: string | { rawBadge?: string; badge?: string; fairness?: { badge?: string } | null },
): number {
  const raw =
    typeof badgeOrTarget === 'string'
      ? badgeOrTarget
      : badgeOrTarget.rawBadge ?? badgeOrTarget.fairness?.badge ?? badgeOrTarget.badge ?? '';
  const upper = raw.trim().toUpperCase();
  return BADGE_RANK_ORDER[upper] ?? 6;
}

export function resolveFairnessDisplay(
  row: Pick<IsoFlopRow, 'admitted' | 'fairness' | 'eval_mode' | 'above_noise_floor' | 'noise_floor'> & {
    rel_flops_err?: number;
    cumulative_flops_err?: number;
    health?: IsoFlopRow['health'];
  },
  lang: Lang,
): FairnessDisplay {
  const f = row.fairness;
  const nf = extractNoiseFloor(row);
  const evalMode = (f?.eval_mode ?? row.eval_mode ?? null) as string | null;

  if (f) {
    const reasons = f.disqualification_reasons ?? [];
    const upper = String(f.badge ?? '').toUpperCase();
    const isAnchor = Boolean(f.is_anchor) || upper === 'ANCHOR' || f.vs_anchor === 'anchor';
    const invalidBadge = upper === 'DISQUALIFIED' || upper === 'CIRCULAR_RISK';
    const protocolValid = !invalidBadge && f.protocol_valid !== false;
    const rejected = !protocolValid || (isAnchor && (f.admitted === false || row.admitted === false));
    const vsAnchor = (f.vs_anchor ?? (isAnchor ? 'anchor' : f.admitted ? 'superior' : upper === 'INFERIOR' ? 'inferior' : upper === 'WITHIN_NOISE' ? 'equivalent' : 'unpaired')) as FairnessDisplay['vsAnchor'];
    const { vsAnchorLabel, vsAnchorTone } = rejected
      ? { vsAnchorLabel: lang === 'zh' ? '取消准入' : 'Disqualified', vsAnchorTone: 'bad' as const }
      : resolveVsAnchorBadge(vsAnchor, upper, lang);

    const isInferior = upper === 'INFERIOR' || vsAnchor === 'inferior';
    const isAdmitted = !rejected && Boolean(f.admitted);
    const isProvisional = !rejected && !isAdmitted && protocolValid && (upper === 'WITHIN_NOISE' || upper === 'PROVISIONAL' || vsAnchor === 'equivalent');
    const isProtocolOnly = !rejected && !isAdmitted && !isProvisional && protocolValid;
    const status: FairnessDisplay['status'] = isAdmitted
      ? 'admitted'
      : isProvisional || (isProtocolOnly && !isInferior)
        ? 'provisional'
        : 'disqualified';
    const tone: FairnessDisplay['tone'] = isAdmitted || isProtocolOnly ? 'ok' : status === 'provisional' ? 'warn' : 'bad';
    const label = isAnchor && isAdmitted
      ? (lang === 'zh' ? '协议锚点' : 'Protocol Anchor')
      : isAdmitted
        ? (upper === 'ORACLE_VERIFIED'
            ? (lang === 'zh' ? 'Oracle 公平准入' : 'Fair Admitted (Oracle)')
            : (lang === 'zh' ? '公平准入' : 'Fair Admitted'))
        : isProtocolOnly
          ? (lang === 'zh' ? '协议合规' : 'Protocol Valid')
          : status === 'provisional'
            ? (lang === 'zh' ? '暂定 (噪声内)' : 'Provisional')
            : (lang === 'zh' ? '取消准入' : 'Disqualified');
    const readableReasons = reasons.map((r) => formatFairnessReason(r, lang));
    const tooltipParts = [
      `${label} [${f.badge}]`,
      `vs_anchor=${vsAnchor}`,
      evalMode ? `eval_mode=${evalMode}` : '',
      readableReasons.length ? `${lang === 'zh' ? '原因' : 'Reasons'}: ${readableReasons.join('; ')}` : '',
    ].filter(Boolean);
    return {
      status,
      tone,
      label,
      rawBadge: f.badge,
      protocolValid,
      isAnchor,
      vsAnchor,
      vsAnchorLabel,
      vsAnchorTone,
      evalMode,
      aboveNoiseFloor: nf.above,
      reasons,
      tooltip: tooltipParts.join(' · '),
    };
  }

  // Fallback for single-seed reference T0 rows without an attached FairnessLedger
  const alerts = row.health?.alerts ?? [];
  const reasons = [
    ...(row.admitted ? [] : ['admission_rejected']),
    ...(Math.abs(row.rel_flops_err ?? 0) <= 0.01 ? [] : ['rel_flops_err_exceeded']),
    ...(Math.abs(row.cumulative_flops_err ?? 0) <= 0.02 ? [] : ['cumulative_flops_err_exceeded']),
    ...alerts,
  ];
  if (reasons.length > 0) {
    return {
      status: 'disqualified',
      tone: 'bad',
      label: lang === 'zh' ? '未准入' : 'Disqualified',
      rawBadge: 'DISQUALIFIED',
      protocolValid: false,
      isAnchor: false,
      vsAnchor: 'unpaired',
      vsAnchorLabel: lang === 'zh' ? '未准入' : 'DISQUALIFIED',
      vsAnchorTone: 'bad',
      evalMode,
      aboveNoiseFloor: nf.above,
      reasons,
      tooltip: reasons.map((r) => formatFairnessReason(r, lang)).join('; '),
    };
  }

  return {
    status: 'provisional',
    tone: 'warn',
    label: lang === 'zh' ? '暂定 (T0 单种子)' : 'Provisional',
    rawBadge: 'PROVISIONAL',
    protocolValid: true,
    isAnchor: false,
    vsAnchor: 'unpaired',
    vsAnchorLabel: lang === 'zh' ? '待多种子审计' : 'PROVISIONAL',
    vsAnchorTone: 'info',
    evalMode,
    aboveNoiseFloor: nf.above,
    reasons: [],
    tooltip:
      lang === 'zh'
        ? '已满足单种子 FLOPs 成本对齐；多随机种子 FairnessLedger 检验待 T0-v2 导出后补齐。'
        : 'Cost-matched on single-seed T0; multi-seed FairnessLedger admission awaits T0-v2 export.',
  };
}

export function hydrateConfigSummary(
  summary: Partial<ConfigSummary> | undefined,
  defaults?: Record<string, unknown>,
): ConfigSummary {
  return { ...(defaults ?? {}), ...(summary ?? {}) } as ConfigSummary;
}

export function resolveEvalMode(
  item: { eval_mode?: string; fairness?: { eval_mode?: string } | null },
  suiteFallback?: string,
): string | null {
  return item.fairness?.eval_mode ?? item.eval_mode ?? suiteFallback ?? null;
}

export function evalModeBadgeTone(mode: string | null): 'ok' | 'info' | 'warn' | 'bad' {
  if (mode === 'unweighted_bpb_probe') return 'ok';
  if (mode === 'oracle') return 'info';
  if (mode === 'loss_only') return 'bad';
  return 'info';
}

export function suiteAnchorArm(suite: AblationSuite): AblationArm | undefined {
  return suite.results.find((r) => r.arm === suite.anchor_arm) ?? suite.results[0];
}
