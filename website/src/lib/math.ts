import type { ConfigSummary, IsoFlopRow, LearningPoint } from './types';

export function fmtNum(n: number | undefined | null, digits = 3): string {
  if (n === undefined || n === null || !Number.isFinite(n)) return '—';
  return n.toFixed(digits);
}

export function fmtPct(n: number | undefined | null, digits = 1): string {
  if (n === undefined || n === null || !Number.isFinite(n)) return '—';
  return `${(n * 100).toFixed(digits)}%`;
}

export function fmtSigned(n: number | undefined | null, digits = 3): string {
  if (n === undefined || n === null || !Number.isFinite(n)) return '—';
  return `${n >= 0 ? '+' : ''}${n.toFixed(digits)}`;
}

export function fmtCount(n: number | undefined | null): string {
  if (n === undefined || n === null || !Number.isFinite(n)) return '—';
  if (Math.abs(n) >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (Math.abs(n) >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(Math.round(n));
}

export function fmtBytes(bytes: number | undefined | null): string {
  if (bytes === undefined || bytes === null || !Number.isFinite(bytes)) return '—';
  if (bytes === 0) return '0 B';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${Math.round(bytes)} B`;
}

export function fmtFlops(flops: number | undefined | null): string {
  if (flops === undefined || flops === null || !Number.isFinite(flops)) return '—';
  if (flops >= 1e12) return `${(flops / 1e12).toFixed(2)} TFLOP`;
  if (flops >= 1e9) return `${(flops / 1e9).toFixed(2)} GFLOP`;
  if (flops >= 1e6) return `${(flops / 1e6).toFixed(2)} MFLOP`;
  if (flops >= 1e3) return `${(flops / 1e3).toFixed(1)} KFLOP`;
  return `${Math.round(flops)} FLOP`;
}

/** Estimate rendered SVG text width in px, accounting for wider CJK glyphs. */
export function estimateSvgTextWidth(s: string, px = 10.5): number {
  return Array.from(s).reduce(
    (w, ch) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(ch) ? px : px * 0.62),
    0,
  );
}

/** Compute human-readable linear axis tick values across [min, max]. */
export function niceTicks(min: number, max: number, targetCount = 5): number[] {
  const span = Math.max(1e-9, max - min);
  const rawStep = span / Math.max(1, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const stepMult = norm <= 1.2 ? 1 : norm <= 2.2 ? 2 : norm <= 3.0 ? 2.5 : norm <= 6.0 ? 5 : 10;
  const step = stepMult * mag;
  const start = Math.ceil(min / step - 1e-9) * step;
  const ticks: number[] = [];
  for (let v = start; v <= max + step * 1e-6; v += step) {
    const clean = Math.abs(v) < step * 1e-6 ? 0 : Number(v.toPrecision(10));
    ticks.push(clean);
  }
  return ticks.length >= 2 ? ticks : [min, (min + max) / 2, max];
}

export type CurveMetric = 'val_bpb' | 'val_loss' | 'mqar_acc' | 'induction_acc';

export function selectTrajectoryCandidate(pool: IsoFlopRow[], preferred: string, focused: string | null): IsoFlopRow | undefined {
  const candidates = pool.filter((run) => run.preset !== 'dense_gqa');
  return candidates.find((run) => run.preset === preferred)
    ?? candidates.find((run) => run.preset === focused)
    ?? candidates[0];
}

export function metricValueAtStep(
  row: IsoFlopRow,
  metric: CurveMetric,
  step?: number,
): number {
  const curve = row.learning_curve ?? [];
  if (step === undefined || !curve.length) {
    if (metric === 'val_bpb') return row.val_bpb;
    if (metric === 'val_loss') return row.val_loss;
    if (metric === 'mqar_acc') return row.mqar_acc;
    return row.induction_acc;
  }
  const exact = curve.find((p) => p.step === step);
  if (exact) return exact[metric];
  let nearest: LearningPoint = curve[0]!;
  let best = Math.abs(nearest.step - step);
  for (const pt of curve) {
    const d = Math.abs(pt.step - step);
    if (d < best) {
      nearest = pt;
      best = d;
    }
  }
  return nearest[metric];
}

export function deltaVsBaselineAtStep(
  row: IsoFlopRow,
  baseline: IsoFlopRow | undefined,
  metric: CurveMetric,
  step?: number,
): number {
  const val = metricValueAtStep(row, metric, step);
  if (!baseline) return 0;
  const baseVal = metricValueAtStep(baseline, metric, step);
  return val - baseVal;
}

export interface RankedRun {
  run: IsoFlopRow;
  rank: number;
  score: number;
}

/** Standard competition ranking (1, 1, 3) within tie tolerance. */
export function rankWithTies(
  rows: IsoFlopRow[],
  metric: 'val_bpb' | 'mqar_acc' | 'induction_acc',
  step?: number,
  tieTol = 1e-9,
): RankedRun[] {
  const lowerIsBetter = metric === 'val_bpb';
  const scored = rows.map((run) => ({
    run,
    score: metricValueAtStep(run, metric, step),
  }));
  scored.sort((a, b) => {
    const d = lowerIsBetter ? a.score - b.score : b.score - a.score;
    if (Math.abs(d) > tieTol) return d;
    return a.run.preset.localeCompare(b.run.preset);
  });
  let currentRank = 1;
  return scored.map((item, idx) => {
    if (idx > 0 && Math.abs(item.score - scored[idx - 1]!.score) > tieTol) {
      currentRank = idx + 1;
    }
    return { run: item.run, rank: currentRank, score: item.score };
  });
}

export function computeSharedDomain(
  rows: IsoFlopRow[],
  metric: CurveMetric,
  padFraction = 0.08,
): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const row of rows) {
    const curve = row.learning_curve ?? [];
    if (!curve.length) {
      const v = row[metric];
      if (Number.isFinite(v)) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
    } else {
      for (const pt of curve) {
        const v = pt[metric];
        if (Number.isFinite(v)) {
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        }
      }
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  const span = Math.max(1e-6, hi - lo);
  return [lo - span * padFraction, hi + span * padFraction];
}

export interface PlacedLabel {
  id: string;
  x: number;
  y: number;
  anchor: 'start' | 'end' | 'middle';
  text: string;
  leader?: { x1: number; y1: number; x2: number; y2: number };
}

export interface LabelBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

function boxesOverlap(a: LabelBox, b: LabelBox, pad = 4): boolean {
  return !(
    a.x2 + pad < b.x1 ||
    b.x2 + pad < a.x1 ||
    a.y2 + pad < b.y1 ||
    b.y2 + pad < a.y1
  );
}

/** 4-direction bounding-box label placement with leader-line offsets for tight clusters. */
export function placeScatterLabels(
  points: Array<{ id: string; px: number; py: number; r: number; label: string; priority: number }>,
  bounds: { minX: number; maxX: number; minY: number; maxY: number },
  obstacles: LabelBox[] = [],
): Map<string, PlacedLabel> {
  const sorted = [...points].sort((a, b) => b.priority - a.priority);
  const placed: LabelBox[] = [
    ...obstacles,
    ...points.map((pt) => ({
      x1: pt.px - pt.r - 2,
      y1: pt.py - pt.r - 2,
      x2: pt.px + pt.r + 2,
      y2: pt.py + pt.r + 2,
    })),
  ];

  const out = new Map<string, PlacedLabel>();
  const labelH = 14;

  for (const pt of sorted) {
    const textW = Math.max(30, estimateSvgTextWidth(pt.label, 11.5) + 4);
    const gap = pt.r + 6;
    const candidates: Array<{
      x: number;
      y: number;
      anchor: 'start' | 'end' | 'middle';
      box: LabelBox;
      leader?: { x1: number; y1: number; x2: number; y2: number };
    }> = [
      {
        x: pt.px + gap,
        y: pt.py + 4,
        anchor: 'start',
        box: { x1: pt.px + gap, y1: pt.py - 8, x2: pt.px + gap + textW, y2: pt.py + 6 },
      },
      {
        x: pt.px - gap,
        y: pt.py + 4,
        anchor: 'end',
        box: { x1: pt.px - gap - textW, y1: pt.py - 8, x2: pt.px - gap, y2: pt.py + 6 },
      },
      {
        x: pt.px,
        y: pt.py - gap,
        anchor: 'middle',
        box: { x1: pt.px - textW / 2, y1: pt.py - gap - labelH, x2: pt.px + textW / 2, y2: pt.py - gap + 2 },
      },
      {
        x: pt.px,
        y: pt.py + pt.r + 16,
        anchor: 'middle',
        box: { x1: pt.px - textW / 2, y1: pt.py + pt.r + 4, x2: pt.px + textW / 2, y2: pt.py + pt.r + 18 },
      },
      {
        x: pt.px + 18,
        y: pt.py - 22,
        anchor: 'start',
        box: { x1: pt.px + 18, y1: pt.py - 34, x2: pt.px + 18 + textW, y2: pt.py - 20 },
        leader: { x1: pt.px, y1: pt.py - pt.r, x2: pt.px + 16, y2: pt.py - 24 },
      },
      {
        x: pt.px - 18,
        y: pt.py - 22,
        anchor: 'end',
        box: { x1: pt.px - 18 - textW, y1: pt.py - 34, x2: pt.px - 18, y2: pt.py - 20 },
        leader: { x1: pt.px, y1: pt.py - pt.r, x2: pt.px - 16, y2: pt.py - 24 },
      },
      {
        x: pt.px + 22,
        y: pt.py - 40,
        anchor: 'start',
        box: { x1: pt.px + 22, y1: pt.py - 52, x2: pt.px + 22 + textW, y2: pt.py - 38 },
        leader: { x1: pt.px, y1: pt.py - pt.r, x2: pt.px + 20, y2: pt.py - 42 },
      },
    ];

    for (const cand of candidates) {
      if (
        cand.box.x1 < bounds.minX ||
        cand.box.x2 > bounds.maxX ||
        cand.box.y1 < bounds.minY ||
        cand.box.y2 > bounds.maxY
      ) {
        continue;
      }
      if (!placed.some((b) => boxesOverlap(b, cand.box))) {
        placed.push(cand.box);
        out.set(pt.id, {
          id: pt.id,
          x: cand.x,
          y: cand.y,
          anchor: cand.anchor,
          text: pt.label,
          leader: cand.leader,
        });
        break;
      }
    }
  }
  return out;
}

export interface ComposerEstimate {
  paramsTotal: number;
  paramsActive: number;
  paramsDenseEquiv: number;
  nonTernaryParams: number;
  hiddenMatrixParams: number;
  weightBytes: number;
  effectiveDepth: number;
  flopsPerToken: number;
  kvOrStateBytesPerToken: number;
  fixedStateBytes: number;
  decodeWeightReadBytes: number;
  decodeArithmeticIntensity: number;
  attnSharePct: number;
  mixerSharePct: number;
  ffnSharePct: number;
  embedSharePct: number;
}

export const LINEAR_MIXERS = new Set([
  'efla',
  'hla2',
  'm2rnn',
  'deltanet',
  'deltaproduct',
  'deltaformer',
  'gdn',
  'gdn2',
  'stable_gdn2',
  'kda',
  'gla',
  'gsa',
  'retnet',
  'hgrn2',
  'mamba2',
  'mamba3',
  'rwkv7',
  'titans',
  'ttt_linear',
  'ttt_mlp',
  'lact',
  'comba',
  'mesanet',
  'path',
  'rodimus',
  'elu_linear',
  'elu_norm',
  'elu_qknorm',
  'log_linear',
  'mom',
  'ham',
  'cyfa',
  'kla',
  'eda',
  'lightning',
  'mlstm',
  'lfm2_conv',
  'gsa2',
  'abc',
  'based',
  'rebased',
  'simple_gla',
  'lightnet',
  'hgrn',
  'mamba1',
  'rwkv6',
  'precond_gdn',
  'precond_kda',
  'momentum_deltanet',
  'gka',
  'raven',
  'gated_oja',
]);

export const SPARSE_MIXERS = new Set([
  'dsa',
  'nsa',
  'moba',
  'qsa',
  'seer',
  'cobs',
  'hysparse2',
  'cat_attn',
  'dosa',
  'infllm_v2',
  'twilight',
  'chunk_attn',
]);

const MULTI_STREAM_RESIDUALS: Record<string, number> = {
  hc: 4,
  simple_hc: 4,
  mhc: 4,
  mhc_lite: 4,
  go_mhc: 4,
  xhc: 4,
  mhar: 4,
  msar: 3,
  moda: 2,
  attnres: 2,
  block_attnres: 2,
  lr_attnres: 2,
  unet_skip: 2,
  whitematter: 2,
};

/**
 * Browser-side analytical proxy, not the backend graph audit or measured throughput.
 * Counts major projections and configured layer layouts; elementwise operations,
 * specialized mixer internals and optimizer costs remain approximate.
 */
export function estimateArchitectureCost(
  cfg: Partial<ConfigSummary> & { seq_len?: number; loop_repeats?: number },
): ComposerEstimate {
  // Bound untrusted form inputs before arithmetic and array allocation.
  const dim = (value: number | undefined, fallback: number, min = 1, max = 1_000_000) =>
    Math.max(min, Math.min(max, Math.floor(typeof value === 'number' && Number.isFinite(value) ? value : fallback)));
  const d = dim(cfg.d_model, 768);
  const L = dim(cfg.n_layers, 12, 1, 1024);
  const H = dim(cfg.n_heads, 12);
  const Hkv = dim(cfg.n_kv_heads, H, 1, H);
  const hd = dim(cfg.head_dim, Math.max(1, Math.floor(d / H)));
  const dff = dim(cfg.d_ff, Math.round(d * 8 / 3));
  const S = dim(cfg.seq_len, 2048);
  const vocab = dim(cfg.vocab_size, 32000);
  const mixer = cfg.mixer ?? 'gqa';
  const ffn = cfg.ffn ?? 'swiglu';
  const E = dim(cfg.moe_num_experts, 8);
  const K = dim(cfg.moe_top_k, 2, 1, E);
  const dExp = dim(cfg.moe_expert_dim, dff);
  const dLat = dim(cfg.moe_latent_dim, Math.max(1, Math.floor(d / 2)));
  const loopMode = cfg.loop_mode ?? 'none';
  const repeats = loopMode === 'none' ? 1 : dim(cfg.loop_repeats, 2, 1, 1024);
  const shareGlobalKv = Boolean(cfg.loop_share_global_kv) || loopMode === 'plt' || loopMode === 'yoco_u';
  const multiplicities = Array.from({ length: L }, (_, i) => {
    if ((loopMode === 'prc' || loopMode === 'fixed_recursive') && L >= 3) return i === 0 || i === L - 1 ? 1 : repeats;
    if (loopMode === 'yoco_u' && L >= 2) return i < Math.floor(L / 2) ? repeats : 1;
    return repeats;
  });
  const effectiveDepth = multiplicities.reduce((a, b) => a + b, 0);
  const every = dim(cfg.hybrid_global_every, 0, 0, 1024);
  const explicit = cfg.layer_mixers?.length === L ? cfg.layer_mixers : undefined;
  const layers = Array.from({ length: L }, (_, i) => {
    if (explicit) return explicit[i]!;
    if (every > 0 && (i + 1) % every === 0) return cfg.hybrid_global_mixer ?? 'gqa';
    // Compatibility with older summaries that exported composite slugs.
    if (mixer === 'hybrid_3_1') return (i + 1) % 4 === 0 ? 'gqa' : 'gdn';
    if (mixer === 'hybrid_kda_mla') return (i + 1) % 4 === 0 ? 'mla' : 'kda';
    return mixer;
  });
  const latentDim = dim(cfg.kv_lora_rank, Math.max(1, Math.floor(d / 4)));
  const qRank = dim(cfg.q_lora_rank, latentDim);
  const tpaRank = 4;
  const isMoe = ffn === 'moe' || ffn === 'latent_moe';
  const effK = isMoe && cfg.moe_balance === 'relu_routing' ? Math.min(E, K + 0.5) : K;
  const expertKind = cfg.moe_expert_ffn ?? 'swiglu';
  const expertWidth = ffn === 'latent_moe' ? dLat : d;
  const powluDeg = dim(cfg.powlu_degree, 3, 2, 16);
  const singleExpert = (expertKind === 'relu2' ? 2 : 3) * expertWidth * dExp + (expertKind === 'conv_swiglu' ? 4 * dExp : 0);
  const shared = dim(cfg.moe_num_shared, 1, 0);
  const router = d * E;
  const routerTotal = router * (cfg.moe_loop_router_mode === 'per_step' ? repeats : 1);
  const latentProj = ffn === 'latent_moe' ? 2 * d * dLat : 0;
  const denseFfn = (ffn === 'relu2' ? 2 : 3) * d * dff + (ffn === 'conv_swiglu' ? 4 * dff : 0) + (ffn === 'powlu' ? powluDeg : 0);
  const ffnTotal = isMoe ? latentProj + (E + shared) * singleExpert + routerTotal : denseFfn;
  const ffnActive = isMoe ? latentProj + (effK + shared) * singleExpert + routerTotal : denseFfn;
  const ffnExecuted = isMoe ? latentProj + (effK + shared) * singleExpert + router : denseFfn;
  const residualMult = MULTI_STREAM_RESIDUALS[cfg.residual ?? 'prenorm'] ?? 1;
  const norm = cfg.norm ?? 'rmsnorm';
  const normParams = norm === 'param_free_rmsnorm' ? 0 : norm === 'derf' || norm === 'dyt' ? 4 * d * residualMult : norm === 'gated_norm' ? 2 * d * d : 2 * d * residualMult;
  const residualParams = cfg.residual === 'laurel' ? 2 * d * Math.max(1, Math.floor(d / 4)) + 2 * d
    : cfg.residual === 'mudd' ? (cfg.attnres_separate_sublayers === false ? 1 : 2) * (1 + 2 * effectiveDepth) * (d + 1) : 0;
  const memParams = cfg.memory_aug && cfg.memory_aug !== 'none' ? 4 * d * 256 : 0;
  const modelExtras = (cfg.use_smear ? d : 0) + (cfg.use_backout ? d : 0);
  const embeddingParams = vocab * d * (cfg.tie_embeddings === false ? 2 : 1);
  let paramsTotal = embeddingParams + memParams + modelExtras;
  let paramsActive = paramsTotal;
  let paramsDenseEquiv = paramsTotal;
  let nonTernaryParams = embeddingParams + memParams + modelExtras;
  let nonTernaryExecuted = embeddingParams + memParams + modelExtras;
  let executedParams = 0;
  let executedFfnParams = 0;
  let kernelFlops = 0;
  let kvBytesPerToken = 0;
  let fixedStateBytes = 0;
  const chunk = dim(cfg.chunk_size, 16, 1, S);
  const window = dim(cfg.window_size, 512, 1, S);
  const convHistory = dim(cfg.conv_kernel_size, 4) - 1;
  const convStreams = Number(cfg.conv_on_q ?? false) + Number(cfg.conv_on_k ?? true) + Number(cfg.conv_on_v ?? true);
  const convStateElems = (cfg.use_short_conv ?? true) ? H * hd * convHistory * convStreams : 0;
  const replayMult = cfg.replay_ssm ? S : 1;
  const kvShareMode = cfg.kv_share_mode ?? 'none';
  const kvShareTail = dim(cfg.kv_share_tail_layers, 0, 0, L);
  const tailCutoff = kvShareTail > 0 ? Math.max(1, L - kvShareTail) : L;
  const cedCutoff = kvShareMode === 'ced' && kvShareTail > 0 ? Math.max(1, L - kvShareTail) : Math.floor(L / 2);
  let claKvReady = false;
  let cedKvReady = false;
  let tailKvReady = false;
  layers.forEach((kind, i) => {
    const count = multiplicities[i]!;
    const pe = every > 0 && (i + 1) % every === 0 ? cfg.hybrid_global_pe ?? 'nope' : cfg.pe ?? 'rope';
    const ropeDim = pe === 'nope' ? 0 : dim(cfg.rope_head_dim, 32, 0, hd);
    const linear = LINEAR_MIXERS.has(kind);
    const isSparse = SPARSE_MIXERS.has(kind);
    const shareEligible = !linear && kind !== 'mla' && kind !== 'tpa' && kind !== 'hymba' && kind !== 'yoco' && kind !== 'yoco_pp' && kind !== 'hysparse2' && kind !== 'kv_mirror' && kind !== 'lfm2_conv';
    const inTail = kvShareTail === 0 || i >= tailCutoff;
    const isKvConsumer = shareEligible && (
      (kvShareMode === 'cla' && i % 2 === 1 && inTail && claKvReady) ||
      (kvShareMode === 'ced' && i >= cedCutoff && cedKvReady) ||
      (kvShareMode === 'none' && kvShareTail > 0 && i >= tailCutoff && tailKvReady)
    );
    if (shareEligible) {
      if (kvShareMode === 'cla' && i % 2 === 0) claKvReady = true;
      if (kvShareMode === 'ced' && i === cedCutoff - 1) cedKvReady = true;
      if (kvShareMode === 'none' && kvShareTail > 0 && i === tailCutoff - 1) tailKvReady = true;
    }
    // Paired heads attend over twice as many positions per head pair.
    // key_offset only shifts existing K channels: no parameters or larger cache.
    const pairedKernel = cfg.paired_heads && !linear && kind !== 'mla' && kind !== 'tpa' && !isSparse && kind !== 'hymba' && kind !== 'hysparse2' ? 2 : 1;
    let projections = d * H * hd + (isKvConsumer ? 0 : 2 * d * Hkv * hd) + H * hd * d;
    if (kind === 'mla') projections = d * qRank + qRank * H * (hd + ropeDim) + d * latentDim + latentDim * 2 * H * hd + d * ropeDim + H * hd * d;
    if (kind === 'tpa') projections = 3 * d * tpaRank * (H + hd) + H * hd * d;
    if (linear || kind === 'hymba') projections += 3 * d * H + d * 4;
    if (kind === 'yoco_pp') projections += 2; // Learned residual-local KV weights.
    const hasTalking = Boolean(cfg.talking_heads) && !linear && !isSparse && kind !== 'mla' && kind !== 'tpa' && kind !== 'hymba' && kind !== 'lfm2_conv';
    if (hasTalking) projections += 2 * H * H;
    const atEnd = L >= 6 ? i < 3 || i >= L - 3 : i === 0 || i === L - 1;
    const valueEmbed = cfg.use_value_embed && (cfg.value_embed_pattern !== 'ends' || atEnd) && !linear ? vocab * Hkv * hd : 0;
    const layerScalar = cfg.use_layer_scalar ? 1 : 0;
    const common = projections + normParams + residualParams + valueEmbed + layerScalar;
    const layerNonTernary = normParams + valueEmbed + layerScalar + (isMoe ? routerTotal : 0);
    const layerNonTernaryExec = normParams + valueEmbed + layerScalar + (isMoe ? router : 0);
    paramsTotal += common + ffnTotal;
    paramsActive += common + ffnActive;
    paramsDenseEquiv += count * (common + ffnActive);
    nonTernaryParams += layerNonTernary;
    nonTernaryExecuted += count * layerNonTernaryExec;
    executedParams += count * (common + ffnExecuted);
    executedFfnParams += count * ffnExecuted;
    const sparseEffLen = kind === 'chunk_attn' ? Math.min(S, Math.max(64, chunk * 4)) : Math.min(S, Math.max(64, Math.round(S * 0.25)));
    kernelFlops += pairedKernel * count * 6 * H * (linear ? hd * chunk + hd * hd : hd * (kind === 'swa' ? window : isSparse ? sparseEffLen : S)) + (hasTalking ? count * 2 * S * H * H : 0);
    if (linear) {
      let stateElems = H * hd * hd;
      if (kind === 'lfm2_conv') stateElems = d * convHistory;
      else if (kind === 'hgrn') stateElems = H * hd;
      else if (kind === 'mamba1') stateElems = H * hd * Math.min(16, hd);
      else if (kind === 'gsa' || kind === 'gsa2') stateElems = 2 * H * hd * dim(cfg.gsa_num_slots, 32);
      else if (kind === 'abc' || kind === 'raven') stateElems = 2 * H * hd * Math.min(16, hd);
      else if (kind === 'based' || kind === 'rebased') { const p = Math.min(8, hd); stateElems = H * p * (hd + 1); }
      else if (kind === 'momentum_deltanet' || kind === 'gka') stateElems = 2 * H * hd * hd;
      else if (kind === 'precond_gdn' || kind === 'precond_kda') stateElems = H * hd * hd + H * hd;
      else if (kind === 'titans' || kind === 'mesanet' || kind === 'hla2') stateElems = 2 * H * hd * hd;
      else if (kind === 'lact' || kind === 'ttt_mlp') stateElems = 3 * H * hd * hd;
      if (kind !== 'lfm2_conv') stateElems += convStateElems;
      fixedStateBytes += count * stateElems * 4 * replayMult;
      return;
    }
    if (isKvConsumer) return;
    const kvCount = shareGlobalKv && kind !== 'swa' ? 1 : count;
    // Current portable YOCO uses dense self-decoder attention, not recurrent
    // state. Cross-decoder KV aliases the midpoint; YOCO++ also keeps local KV.
    if ((kind === 'yoco' || kind === 'yoco_u') && i >= Math.floor(L / 2)) return;
    if (kind === 'hymba') fixedStateBytes += count * (H * hd * hd + convStateElems) * 4 * replayMult;
    const kv = kind === 'mla' ? (latentDim + ropeDim) * 4 : kind === 'tpa' ? 8 * tpaRank * (H + hd) : kind === 'hymba' || kind === 'gva' ? 4 * Hkv * hd : 8 * Hkv * hd;
    kvBytesPerToken += kvCount * kv * (kind === 'swa' ? Math.min(1, window / S) : 1);
  });
  const embedFlops = 6 * (vocab * d + memParams + modelExtras);
  const ffnFlops = 6 * executedFfnParams;
  const projFlops = 6 * (executedParams - executedFfnParams);
  const flopsPerToken = embedFlops + projFlops + ffnFlops + kernelFlops;
  // Weight streaming & HBM footprint: 0.25 B/param ONLY for ternary hidden 2D matrices;
  // embeddings, memory tables, norms, routers, and model extras remain BF16 (2 B/param).
  const hiddenWeightBytes = cfg.bitnet_ternary ? 0.25 : 2;
  const hiddenMatrixParams = Math.max(0, paramsTotal - nonTernaryParams);
  const weightBytes = hiddenWeightBytes * hiddenMatrixParams + 2 * nonTernaryParams;
  const hiddenExecuted = Math.max(0, executedParams - (nonTernaryExecuted - (embeddingParams + memParams + modelExtras)));
  const decodeWeightReadBytes = hiddenWeightBytes * hiddenExecuted + 2 * nonTernaryExecuted;
  const decodeArithmeticIntensity = flopsPerToken / Math.max(1, decodeWeightReadBytes + kvBytesPerToken);
  return {
    paramsTotal, paramsActive, paramsDenseEquiv, nonTernaryParams, hiddenMatrixParams, weightBytes,
    effectiveDepth, flopsPerToken,
    kvOrStateBytesPerToken: kvBytesPerToken, fixedStateBytes,
    decodeWeightReadBytes, decodeArithmeticIntensity,
    attnSharePct: kernelFlops / flopsPerToken,
    mixerSharePct: (projFlops + kernelFlops) / flopsPerToken,
    ffnSharePct: ffnFlops / flopsPerToken,
    embedSharePct: embedFlops / flopsPerToken,
  };
}
