/** Analytical explorer: per-device peaks and L2 cache mirror tinyarch_lab/systems/hardware.py & roofline.py.
 * This deliberately simple model is not calibrated cluster telemetry. */
export const HARDWARE_VENDORS = ['NVIDIA', 'Google', 'AMD', 'Apple'] as const;
export type HardwareVendor = (typeof HARDWARE_VENDORS)[number] | 'Other';
export type RooflineArch = 'gqa' | 'mla' | 'yoco' | 'yoco_u';

export interface HardwareProfile {
  id: string; memoryGb: number; bandwidthTb: number; bf16: number; fp8: number; fp4: number;
  l2CacheMb?: number;
  sfuTflops?: number;
  vendor?: HardwareVendor;
  name?: string;
}

const KNOWN_L2_CACHE_MB: Record<string, number> = {
  a100_80gb: 40,
  h100_sxm: 50,
  h200_sxm: 50,
  h20_96gb: 50,
  b200_sxm: 126,
  gb200_nvl72: 126,
  gb300_nvl144: 126,
  mi300x: 256,
  mi355x: 256,
};

const KNOWN_VENDORS: Record<string, HardwareVendor> = {
  a100_80gb: 'NVIDIA',
  h100_sxm: 'NVIDIA',
  h200_sxm: 'NVIDIA',
  h20_96gb: 'NVIDIA',
  b200_sxm: 'NVIDIA',
  gb200_nvl72: 'NVIDIA',
  gb300_nvl144: 'NVIDIA',
  vera_rubin_nvl72: 'NVIDIA',
  rtx_5090: 'NVIDIA',
  tpu_v5p: 'Google',
  tpu_v6e: 'Google',
  tpu_v7_ironwood: 'Google',
  mi300x: 'AMD',
  mi355x: 'AMD',
  apple_m4_max: 'Apple',
  apple_m3_ultra: 'Apple',
};

const KNOWN_NAMES: Record<string, string> = {
  a100_80gb: 'A100 80GB',
  h100_sxm: 'H100 SXM',
  h200_sxm: 'H200 SXM',
  h20_96gb: 'H20 96GB',
  b200_sxm: 'B200 SXM',
  gb200_nvl72: 'GB200 NVL72',
  gb300_nvl144: 'GB300 NVL144',
  vera_rubin_nvl72: 'Vera Rubin NVL72',
  rtx_5090: 'RTX 5090',
  tpu_v5p: 'Google TPU v5p',
  tpu_v6e: 'Google TPU v6e',
  tpu_v7_ironwood: 'Google TPU v7 Ironwood',
  mi300x: 'AMD MI300X',
  mi355x: 'AMD MI355X',
  apple_m4_max: 'Apple M4 Max',
  apple_m3_ultra: 'Apple M3 Ultra',
};

export function hardwareVendor(id: string, catalogRow?: Record<string, unknown>): HardwareVendor {
  const raw = typeof catalogRow?.vendor === 'string' ? catalogRow.vendor : '';
  if ((HARDWARE_VENDORS as readonly string[]).includes(raw)) return raw as HardwareVendor;
  if (KNOWN_VENDORS[id]) return KNOWN_VENDORS[id];
  if (id.startsWith('tpu_')) return 'Google';
  if (id.startsWith('mi')) return 'AMD';
  if (id.startsWith('apple_')) return 'Apple';
  if (/^(a100|h100|h200|h20|b200|gb200|gb300|vera_rubin|rtx_)/.test(id)) return 'NVIDIA';
  return 'Other';
}

export function hardwareLabel(
  id: string,
  catalogOrRow?: Record<string, unknown> | Array<Record<string, unknown>>,
): string {
  const catalogRow = Array.isArray(catalogOrRow)
    ? catalogOrRow.find((r) => String(r.id ?? r.hw_id ?? '') === id)
    : catalogOrRow;
  const raw = typeof catalogRow?.name === 'string' ? catalogRow.name.trim() : '';
  return raw || KNOWN_NAMES[id] || id.toUpperCase();
}

export function groupHardwareByVendor(
  ids: string[],
  catalog: Array<Record<string, unknown>> = [],
): Array<{ vendor: HardwareVendor; items: Array<{ id: string; label: string }> }> {
  const byId = new Map<string, Record<string, unknown>>();
  for (const row of catalog) {
    const key = String(row.id ?? row.hw_id ?? '');
    if (key) byId.set(key, row);
  }
  const buckets = new Map<HardwareVendor, Array<{ id: string; label: string }>>();
  for (const id of ids) {
    const row = byId.get(id);
    const vendor = hardwareVendor(id, row);
    const list = buckets.get(vendor) ?? [];
    list.push({ id, label: hardwareLabel(id, row) });
    buckets.set(vendor, list);
  }
  const order: HardwareVendor[] = [...HARDWARE_VENDORS, 'Other'];
  return order
    .map((vendor) => ({ vendor, items: buckets.get(vendor) ?? [] }))
    .filter((group) => group.items.length > 0);
}

export function hardwareVendorLabel(vendor: HardwareVendor, lang: 'en' | 'zh'): string {
  if (vendor === 'Other') return lang === 'zh' ? '其他' : 'Other';
  return vendor;
}

export const HARDWARE: HardwareProfile[] = [
  ['a100_80gb',80,2.04,312,0,0], ['h100_sxm',80,3.35,989,1979,0],
  ['h200_sxm',141,4.8,989,1979,0], ['h20_96gb',96,4,148,296,0],
  ['b200_sxm',192,8,2250,4500,9000], ['gb200_nvl72',192,8,2500,5000,10000],
  ['gb300_nvl144',288,8,2500,5000,15000], ['vera_rubin_nvl72',288,22,2500,5000,25000],
  ['rtx_5090',32,1.79,209,419,838],
  ['tpu_v5p',95,2.76,459,0,0], ['tpu_v6e',32,1.64,918,0,0],
  ['tpu_v7_ironwood',192,7.38,2307,4614,0],
  ['mi300x',192,5.3,1307,2614,0], ['mi355x',288,8,2500,5000,10000],
  ['apple_m4_max',128,.546,45,0,0], ['apple_m3_ultra',512,.819,54,0,0],
].map(([id, memoryGb, bandwidthTb, bf16, fp8, fp4]) => {
  const hwId = String(id);
  return {
    id: hwId,
    memoryGb: Number(memoryGb),
    bandwidthTb: Number(bandwidthTb),
    bf16: Number(bf16),
    fp8: Number(fp8),
    fp4: Number(fp4),
    l2CacheMb: KNOWN_L2_CACHE_MB[hwId] ?? 0,
    vendor: hardwareVendor(hwId),
    name: hardwareLabel(hwId),
  };
});
export type Precision = 'bf16' | 'fp8' | 'fp4';
export type KvPrecision = Precision | 'int8' | 'int4';
export interface RooflineInputs {
  precision: Precision; batch: number; sequence: number; loops: number;
  experts: number; topK: number;
  arch?: RooflineArch;
  kvPrecision?: KvPrecision;
  fa4EmulatedExp?: boolean;
  paramsTotalB?: number;
  expertFraction?: number;
  nLayers?: number;
  nHeads?: number;
  nKvHeads?: number;
  headDim?: number;
  kvLoraRank?: number;
  ropeHeadDim?: number;
  shareLoopKv?: boolean;
}
export function ceilingTflops(ai: number, bandwidthTb: number, peakTflops: number): number {
  return Math.min(Math.max(0, ai) * Math.max(0, bandwidthTb), Math.max(0, peakTflops));
}
export function estimateRoofline(hw: HardwareProfile, input: RooflineInputs) {
  const precision = hw[input.precision] > 0 ? input.precision : 'bf16';
  const bytes = precision === 'bf16' ? 2 : precision === 'fp8' ? 1 : .5;
  const kvPrecision: KvPrecision = input.kvPrecision ?? precision;
  const kvElemBytes = kvPrecision === 'bf16' ? 2 : (kvPrecision === 'fp8' || kvPrecision === 'int8') ? 1 : .5;
  const fa4EmulatedExp = Boolean(input.fa4EmulatedExp);
  const peak = hw[precision];
  const sfuRate = typeof hw.sfuTflops === 'number' && Number.isFinite(hw.sfuTflops) && hw.sfuTflops > 0
    ? hw.sfuTflops * 1e12
    : hw.bf16 * 1e12 * 0.001;
  const arch: RooflineArch = input.arch ?? 'gqa';
  const batch = Math.max(1, Math.floor(input.batch));
  const sequence = Math.max(1, Math.floor(input.sequence));
  const loops = Math.max(1, Math.floor(input.loops));
  const experts = Math.max(1, Math.floor(input.experts));
  const topK = Math.max(1, Math.min(experts, Math.floor(input.topK)));
  const nLayers = Math.max(1, Math.floor(input.nLayers ?? 32));
  const nHeads = Math.max(1, Math.floor(input.nHeads ?? 32));
  const nKvHeads = Math.max(1, Math.min(nHeads, Math.floor(input.nKvHeads ?? 8)));
  const headDim = Math.max(1, Math.floor(input.headDim ?? 128));
  const kvLoraRank = Math.max(1, Math.floor(input.kvLoraRank ?? 512));
  const ropeHeadDim = Math.max(0, Math.floor(input.ropeHeadDim ?? 64));
  const shareLoopKv = Boolean(input.shareLoopKv);

  const paramsTotalB = typeof input.paramsTotalB === 'number' && Number.isFinite(input.paramsTotalB) && input.paramsTotalB > 0
    ? input.paramsTotalB
    : 7;
  const totalParams = paramsTotalB * 1e9;
  const expertFraction = typeof input.expertFraction === 'number' && Number.isFinite(input.expertFraction)
    ? Math.max(0, Math.min(1, input.expertFraction))
    : (experts > 1 ? 2 / 3 : 0);

  // Layer breakdown matching tinyarch_lab/systems/roofline.py (including yoco_u lower-half-only repeats).
  const baseLinear = arch === 'yoco' || arch === 'yoco_u' ? Math.floor(nLayers / 2) : 0;
  const baseFull = arch === 'yoco' || arch === 'yoco_u' ? nLayers - baseLinear : nLayers;
  const full = arch === 'yoco_u' ? baseFull : baseFull * loops;
  const linear = baseLinear * loops;
  const executedLayers = full + linear;
  const passMultiplier = executedLayers / nLayers;

  const shared = totalParams * (1 - expertFraction);
  const routedTotal = totalParams * expertFraction;
  const activeParams = expertFraction > 0 ? shared + routedTotal * (topK / experts) : totalParams;
  const computeParams = activeParams * passMultiplier;

  const union = experts * (1 - Math.pow(1 - topK / experts, batch * loops));
  const perPassUnion = experts * (1 - Math.pow(1 - topK / experts, batch));
  const touchedParams = expertFraction > 0
    ? Math.min(totalParams, Math.max(activeParams, shared + routedTotal * union / experts))
    : activeParams;
  const perPassTouchedParams = expertFraction > 0
    ? Math.min(totalParams, Math.max(activeParams, shared + routedTotal * perPassUnion / experts))
    : activeParams;

  const uniqueWeightReadBytes = touchedParams * bytes;
  const perPassWeightBytes = perPassTouchedParams * bytes;
  const l2CacheMb = hw.l2CacheMb ?? KNOWN_L2_CACHE_MB[hw.id] ?? 0;
  const l2Resident = uniqueWeightReadBytes <= l2CacheMb * 1e6;
  const weightTraffic = l2Resident ? uniqueWeightReadBytes : perPassWeightBytes * passMultiplier;

  // Cache & recurrent state parity with tinyarch_lab/systems/kv_cache.py and tinyarch_lab/systems/roofline.py.
  let kvBytes = 0;
  let cacheWrite = 0;
  let recurrentStateBytes = 0;
  if (arch === 'mla') {
    const cacheCopies = shareLoopKv ? 1 : loops;
    kvBytes = batch * sequence * nLayers * (kvLoraRank + ropeHeadDim) * kvElemBytes * cacheCopies;
    cacheWrite = batch * nLayers * (kvLoraRank + ropeHeadDim) * kvElemBytes * cacheCopies;
  } else if (arch === 'yoco' || arch === 'yoco_u') {
    const cacheCopies = arch === 'yoco' && !shareLoopKv ? loops : 1;
    kvBytes = batch * sequence * 2 * nKvHeads * headDim * kvElemBytes * cacheCopies;
    cacheWrite = batch * 2 * nKvHeads * headDim * kvElemBytes * cacheCopies;
    recurrentStateBytes = Math.floor(nLayers / 2) * nHeads * headDim * headDim * 4 * batch * loops;
  } else {
    const cacheCopies = shareLoopKv ? 1 : loops;
    kvBytes = batch * sequence * nLayers * 2 * nKvHeads * headDim * kvElemBytes * cacheCopies;
    cacheWrite = batch * nLayers * 2 * nKvHeads * headDim * kvElemBytes * cacheCopies;
  }
  const totalCacheBytes = kvBytes + recurrentStateBytes;
  const stateTraffic = 2 * recurrentStateBytes;
  const kvSharedMultiPass = shareLoopKv && loops > 1;
  const kvL2Resident = (arch === 'yoco' || arch === 'yoco_u' || kvSharedMultiPass) && l2CacheMb > 0
    && (uniqueWeightReadBytes + totalCacheBytes <= l2CacheMb * 1e6);
  const yocoCopies = arch === 'yoco' && !shareLoopKv ? loops : 1;
  const kvTraffic = (arch === 'yoco' || arch === 'yoco_u') && !kvL2Resident
    ? kvBytes * (full / yocoCopies)
    : kvSharedMultiPass && !kvL2Resident
      ? kvBytes * loops
      : kvBytes;

  // Expanded MLA prefill QK uses (D + D_r) and PV uses D => average (D + 0.5 * D_r).
  // Absorbed MLA decode QK uses (R + D_r) and PV uses R => average (R + 0.5 * D_r).
  const prefillDim = arch === 'mla' ? headDim + 0.5 * ropeHeadDim : headDim;
  const decodeDim = arch === 'mla' ? kvLoraRank + 0.5 * ropeHeadDim : headDim;
  const dModel = nHeads * headDim;
  const efficiency = (0.65 * full + 0.52 * linear) / executedLayers;
  const fmaRate = hw.bf16 * 1e12 * 0.06;

  const makePoint = (phase: 'prefill' | 'decode') => {
    const tokens = phase === 'prefill' ? sequence : 1;
    const denseFlops = 2 * computeParams * batch * tokens;
    const attnPairs = phase === 'prefill' ? full * (sequence * (sequence + 1) / 2) : full * sequence;
    const attnDim = phase === 'prefill' ? prefillDim : decodeDim;
    const attentionFlops = 4 * batch * nHeads * attnDim * attnPairs;
    const linearFlops = 8 * batch * linear * nHeads * headDim * headDim * tokens;
    const flops = denseFlops + attentionFlops + linearFlops;
    const activationIo = 4 * batch * tokens * executedLayers * dModel * bytes;
    const cacheIo = phase === 'prefill' ? totalCacheBytes + activationIo : kvTraffic + stateTraffic + cacheWrite + activationIo;
    const traffic = weightTraffic + cacheIo;
    const ai = flops / traffic;
    const extraFmaOps = fa4EmulatedExp ? 8 * batch * nHeads * attnPairs : 0;
    const computeMs = (flops / (peak * efficiency * 1e12) + (extraFmaOps > 0 ? extraFmaOps / fmaRate : 0)) * 1e3;
    const memoryMs = traffic / (hw.bandwidthTb * 1e12) * 1e3;
    const sfuRowTokens = phase === 'prefill' ? full * sequence : full;
    const sfuOps = fa4EmulatedExp
      ? batch * nHeads * sfuRowTokens + 4 * batch * linear * nHeads * headDim * tokens
      : 5 * batch * nHeads * attnPairs + 4 * batch * linear * nHeads * headDim * tokens;
    const sfuMs = sfuOps / sfuRate * 1e3;
    const latencyMs = Math.max(computeMs, memoryMs, sfuMs);
    const tflops = flops / latencyMs / 1e9;
    const hbmCacheIo = phase === 'prefill' ? traffic - weightTraffic : kvTraffic + stateTraffic + cacheWrite;
    const bottleneck = sfuMs > Math.max(computeMs, memoryMs)
      ? 'SFU'
      : computeMs >= memoryMs
        ? 'Tensor Core'
        : hbmCacheIo > weightTraffic
          ? 'KV/State HBM'
          : 'Weights HBM';
    return { phase, flops, traffic, ai, tflops, latencyMs, tokensPerSecond: batch * tokens / (latencyMs / 1e3), bottleneck };
  };
  const residentBytes = totalParams * bytes + totalCacheBytes;
  return {
    precision, kvPrecision, fa4EmulatedExp, sfuTflops: sfuRate / 1e12,
    arch, peak, ridge: peak / hw.bandwidthTb, activeParams, computeParams, totalParams, residentBytes,
    kvBytes, recurrentStateBytes, weightTraffic, uniqueWeightReadBytes, l2Resident, kvL2Resident,
    kvTraffic,
    loopWeightRegime: (l2Resident ? 'L2' : 'HBM') as 'L2' | 'HBM',
    union, perPassUnion,
    fits: residentBytes <= hw.memoryGb * 1e9, prefill: makePoint('prefill'), decode: makePoint('decode'),
  };
}

/** Prefer a supplied catalog when it carries usable peak and bandwidth fields. */
export function hardwareProfiles(catalog: Array<Record<string, unknown>> = []): HardwareProfile[] {
  const profiles = new Map(HARDWARE.map((hw) => [hw.id, hw]));
  for (const row of catalog) {
    const id = String(row.id ?? row.hw_id ?? '');
    const base = profiles.get(id);
    const read = (keys: string[], fallback = 0) => { for (const key of keys) { const value = row[key]; if (typeof value === 'number' && Number.isFinite(value)) return value; } return fallback; };
    const rawSfu = read(['sfu_tflops', 'sfuTflops'], base?.sfuTflops ?? 0);
    const profile: HardwareProfile = {
      id,
      memoryGb: read(['memory_gb', 'hbm_gb'], base?.memoryGb),
      bandwidthTb: read(['hbm_bw_tb_s', 'bandwidth_tb_s'], base?.bandwidthTb),
      bf16: read(['bf16_tflops', 'peak_bf16_tflops'], base?.bf16),
      fp8: read(['fp8_tflops', 'peak_fp8_tflops'], base?.fp8),
      fp4: read(['fp4_tflops', 'peak_fp4_tflops'], base?.fp4),
      l2CacheMb: read(['l2_cache_mb', 'l2CacheMb'], base?.l2CacheMb ?? KNOWN_L2_CACHE_MB[id] ?? 0),
      ...(rawSfu > 0 ? { sfuTflops: rawSfu } : {}),
      vendor: hardwareVendor(id, row),
      name: hardwareLabel(id, row),
    };
    if (id && profile.memoryGb > 0 && profile.bandwidthTb > 0 && profile.bf16 > 0) profiles.set(id, profile);
  }
  return [...profiles.values()];
}
