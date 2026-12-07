import type { ConfigSummary, IsoFlopRow, Mds6AxisKey, PresetRecord } from './types';
import { extractMds6Scores, MDS6_AXES } from './tracks.ts';
export const MAX_COMPARE = 3;
export const RADAR_CONTEXT_TOKENS = 2048;
export function addComparePreset(names: string[], name: string): string[] {
  return names.includes(name) || names.length >= MAX_COMPARE ? names : [...names, name];
}
export const radarAxes = [
  { key: 'val_bpb', en: 'BPB ↓', zh: 'BPB ↓', lower: true },
  { key: 'mqar_acc', en: 'MQAR ↑', zh: '关联召回 ↑', lower: false },
  { key: 'induction_acc', en: 'Induction ↑', zh: '归纳 ↑', lower: false },
  { key: 'tokens_per_sec', en: 'Tokens/s ↑', zh: '吞吐 ↑', lower: false },
  { key: 'params_active', en: 'Active params ↓', zh: '活跃参数 ↓', lower: true },
  { key: 'kv_or_state_bytes_per_token', en: 'State/token ↓', zh: '每词元状态 ↓', lower: true },
] as const;

export const mds6RadarAxes: ReadonlyArray<{ key: Mds6AxisKey; en: string; zh: string }> = MDS6_AXES.map((a) => ({
  key: a.key,
  en: `${a.en} ↑`,
  zh: `${a.zh} ↑`,
}));

/** Extract normalized [0, 1] MDS-6 scores across the 6 diagnostic axes; missing axes stay null. */
export function normalizeMds6Radar(row: Pick<IsoFlopRow, 'mds6'>): Array<number | null> {
  const parsed = extractMds6Scores(row.mds6);
  if (!parsed) return mds6RadarAxes.map(() => null);
  return mds6RadarAxes.map(({ key }) => {
    const val = parsed.axes[key];
    if (val === null || !Number.isFinite(val)) return null;
    return Math.max(0, Math.min(1, val));
  });
}
export function amortizedStateBytes(row: Pick<IsoFlopRow, 'kv_or_state_bytes_per_token' | 'fixed_state_bytes'>): number {
  return row.kv_or_state_bytes_per_token + row.fixed_state_bytes / RADAR_CONTEXT_TOKENS;
}
/** Per-axis min/max across the available run cohort; larger always means better. */
export function normalizeRadar(row: IsoFlopRow, cohort: IsoFlopRow[]): Array<number | null> {
  return radarAxes.map(({ key, lower }) => {
    const axisValue = (r: IsoFlopRow) => key === 'kv_or_state_bytes_per_token' ? amortizedStateBytes(r) : r[key];
    const value = axisValue(row);
    const values = cohort.map(axisValue).filter(Number.isFinite);
    if (!Number.isFinite(value) || !values.length) return null;
    const lo = Math.min(...values), hi = Math.max(...values);
    if (lo === hi) return 0.5;
    const score = Math.max(0, Math.min(1, (value - lo) / (hi - lo)));
    return lower ? 1 - score : score;
  });
}
export function differingConfigKeys(configs: Array<Partial<ConfigSummary>>): Array<keyof ConfigSummary> {
  const keys = [...new Set(configs.flatMap(c => Object.keys(c)))] as Array<keyof ConfigSummary>;
  const priority: Array<keyof ConfigSummary> = ['mixer', 'pe', 'residual', 'norm', 'ffn', 'loop_mode', 'memory_aug'];
  const order = (key: keyof ConfigSummary) => priority.indexOf(key) < 0 ? priority.length : priority.indexOf(key);
  return keys.filter(k => new Set(configs.map(c => JSON.stringify(c[k]) ?? 'missing')).size > 1)
    .sort((a, b) => order(a) - order(b));
}
export function comparisonConfig(name: string, presets: Map<string, PresetRecord>, runs: IsoFlopRow[]): Partial<ConfigSummary> {
  return runs.find(r => r.preset === name)?.config_summary ?? presets.get(name)?.config_summary ?? {};
}
export function configProvenance(name: string, runs: IsoFlopRow[]): 'calibrated' | 'catalog' {
  return runs.some(r => r.preset === name) ? 'calibrated' : 'catalog';
}
