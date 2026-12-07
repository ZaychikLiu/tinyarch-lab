import type { CoreTaskScore, Mds6AxisKey, Mds6AxisResult, Mds6Diagnostics } from './types';
import { extractMds6Scores, MDS6_AXES } from './tracks.ts';

const MAX_PAYLOAD_BYTES = 1_048_576;
const MAX_OBJECT_KEYS = 128;
const MAX_LABEL_CHARS = 128;
const MAX_TRAVERSAL_DEPTH = 16;
const ALLOWED_MDS6_AXIS_IDS = new Set<string>(MDS6_AXES.map((a) => a.key));
const utf8Encoder = new TextEncoder();

function asFiniteNumber(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function utf8ByteLength(s: string): number {
  return utf8Encoder.encode(s).length;
}

function capLabel(raw: unknown, fallback: string): string {
  if (typeof raw !== 'string') return fallback.slice(0, MAX_LABEL_CHARS);
  const trimmed = raw.trim();
  return (trimmed || fallback).slice(0, MAX_LABEL_CHARS);
}

function assertSafeObjectPayload(rawJson: unknown, label: string): Record<string, unknown> {
  if (typeof rawJson === 'string') {
    if (utf8ByteLength(rawJson) > MAX_PAYLOAD_BYTES) {
      throw new Error(`${label} payload exceeds ${MAX_PAYLOAD_BYTES} byte limit`);
    }
    throw new Error(`${label} payload must be a JSON object`);
  }
  if (!rawJson || typeof rawJson !== 'object' || Array.isArray(rawJson)) {
    throw new Error(`${label} payload must be a JSON object`);
  }

  let totalStringBytes = 0;
  const seen = new WeakSet<object>();
  const stack: Array<{ value: unknown; depth: number }> = [{ value: rawJson, depth: 0 }];

  while (stack.length > 0) {
    const { value, depth } = stack.pop()!;
    if (typeof value === 'string') {
      const bytes = utf8ByteLength(value);
      totalStringBytes += bytes;
      if (bytes > MAX_PAYLOAD_BYTES || totalStringBytes > MAX_PAYLOAD_BYTES) {
        throw new Error(`${label} payload exceeds ${MAX_PAYLOAD_BYTES} byte limit`);
      }
      continue;
    }
    if (!value || typeof value !== 'object') continue;
    if (depth > MAX_TRAVERSAL_DEPTH) {
      throw new Error(`${label} payload exceeds maximum nesting depth`);
    }
    if (seen.has(value)) {
      throw new Error(`${label} payload contains circular references`);
    }
    seen.add(value);
    if (Array.isArray(value)) {
      for (const entry of value) {
        stack.push({ value: entry, depth: depth + 1 });
      }
    } else {
      const keys = Object.keys(value);
      if (keys.length > MAX_OBJECT_KEYS) {
        throw new Error(`${label} object exceeds ${MAX_OBJECT_KEYS} key limit`);
      }
      const rec = value as Record<string, unknown>;
      for (const k of keys) {
        const keyBytes = utf8ByteLength(k);
        totalStringBytes += keyBytes;
        if (totalStringBytes > MAX_PAYLOAD_BYTES) {
          throw new Error(`${label} payload exceeds ${MAX_PAYLOAD_BYTES} byte limit`);
        }
        stack.push({ value: rec[k], depth: depth + 1 });
      }
    }
  }

  return rawJson as Record<string, unknown>;
}

export type CoreCategory = 'commonsense' | 'knowledge' | 'language' | 'symbolic';
export type CoreMetricKind = 'acc' | 'acc_norm' | 'em';

export interface CoreTaskSpec {
  id: string;
  label: string;
  category: CoreCategory;
  metric: CoreMetricKind;
  random_baseline: number;
}

export const CORE_22_CATALOG: readonly CoreTaskSpec[] = [
  // Commonsense reasoning (9)
  { id: 'piqa', label: 'PIQA', category: 'commonsense', metric: 'acc', random_baseline: 0.5 },
  { id: 'winogrande', label: 'WinoGrande', category: 'commonsense', metric: 'acc', random_baseline: 0.5 },
  { id: 'hellaswag', label: 'HellaSwag', category: 'commonsense', metric: 'acc_norm', random_baseline: 0.25 },
  { id: 'arc_easy', label: 'ARC-Easy', category: 'commonsense', metric: 'acc', random_baseline: 0.25 },
  { id: 'arc_challenge', label: 'ARC-Challenge', category: 'commonsense', metric: 'acc_norm', random_baseline: 0.25 },
  { id: 'boolq', label: 'BoolQ', category: 'commonsense', metric: 'acc', random_baseline: 0.5 },
  { id: 'openbook_qa', label: 'OpenBookQA', category: 'commonsense', metric: 'acc_norm', random_baseline: 0.25 },
  { id: 'social_iqa', label: 'SocialIQA', category: 'commonsense', metric: 'acc', random_baseline: 1 / 3 },
  { id: 'commonsense_qa', label: 'CommonsenseQA', category: 'commonsense', metric: 'acc', random_baseline: 0.2 },
  // World & factual knowledge (4)
  { id: 'mmlu', label: 'MMLU', category: 'knowledge', metric: 'acc', random_baseline: 0.25 },
  { id: 'triviaqa', label: 'TriviaQA', category: 'knowledge', metric: 'em', random_baseline: 0.0 },
  { id: 'nq', label: 'NaturalQuestions', category: 'knowledge', metric: 'em', random_baseline: 0.0 },
  { id: 'jeopardy', label: 'Jeopardy', category: 'knowledge', metric: 'em', random_baseline: 0.0 },
  // Language understanding & reading (5)
  { id: 'lambada', label: 'LAMBADA', category: 'language', metric: 'acc', random_baseline: 0.0 },
  { id: 'squad', label: 'SQuAD', category: 'language', metric: 'em', random_baseline: 0.0 },
  { id: 'coqa', label: 'CoQA', category: 'language', metric: 'em', random_baseline: 0.0 },
  { id: 'copa', label: 'COPA', category: 'language', metric: 'acc', random_baseline: 0.5 },
  { id: 'winograd', label: 'Winograd', category: 'language', metric: 'acc', random_baseline: 0.5 },
  // Symbolic, math & structured comprehension (4)
  { id: 'gsm8k', label: 'GSM8K', category: 'symbolic', metric: 'em', random_baseline: 0.0 },
  { id: 'bbh', label: 'BIG-Bench Hard', category: 'symbolic', metric: 'acc', random_baseline: 0.25 },
  { id: 'agi_eval', label: 'AGIEval', category: 'symbolic', metric: 'acc', random_baseline: 0.25 },
  { id: 'race', label: 'RACE', category: 'symbolic', metric: 'acc', random_baseline: 0.25 },
];

export function centerCoreScore(rawAcc: number, randomBaseline: number): number {
  if (!Number.isFinite(rawAcc) || !Number.isFinite(randomBaseline)) {
    throw new Error('rawAcc and randomBaseline must be finite numbers');
  }
  if (randomBaseline < 0 || randomBaseline >= 1) {
    throw new Error('randomBaseline must lie in [0, 1)');
  }
  return (rawAcc - randomBaseline) / (1 - randomBaseline);
}

export interface ParsedCoreEval {
  preset: string;
  source: string;
  isSyntheticSmoke: boolean;
  coreIndex: number;
  tasks: Record<string, CoreTaskScore>;
}

export function parseCoreEvalPayload(rawJson: unknown, fallbackPreset = 'imported'): ParsedCoreEval {
  const obj = assertSafeObjectPayload(rawJson, 'CORE-22');
  const rawTasks = (obj.tasks ?? obj.core_tasks) as Record<string, unknown> | undefined;
  if (!rawTasks || typeof rawTasks !== 'object' || Array.isArray(rawTasks)) {
    throw new Error('Missing tasks or core_tasks mapping in CORE-22 JSON');
  }
  const byId = new Map(CORE_22_CATALOG.map((t) => [t.id, t]));
  const tasks: Record<string, CoreTaskScore> = {};
  const centeredVals: number[] = [];

  for (const [tid, entry] of Object.entries(rawTasks)) {
    const spec = byId.get(tid);
    if (!spec || !entry || typeof entry !== 'object' || Array.isArray(entry)) continue;
    const item = entry as Record<string, unknown>;
    const rawAcc = asFiniteNumber(item.raw_acc);
    if (rawAcc === null || rawAcc < 0 || rawAcc > 1) continue;
    const centeredParsed = asFiniteNumber(item.centered_score);
    const centered = centeredParsed !== null ? centeredParsed : centerCoreScore(rawAcc, spec.random_baseline);
    const examplesParsed = asFiniteNumber(item.examples);
    tasks[tid] = {
      raw_acc: rawAcc,
      centered_score: centered,
      metric: typeof item.metric === 'string' && item.metric.trim() ? item.metric.trim().slice(0, MAX_LABEL_CHARS) : spec.metric,
      examples: examplesParsed !== null && examplesParsed >= 0 ? examplesParsed : undefined,
    };
    centeredVals.push(centered);
  }

  if (centeredVals.length === 0) {
    throw new Error('No recognized CORE-22 task entries found in JSON');
  }

  const smokeDetected =
    obj.smoke === true ||
    obj.source === 'synthetic_smoke' ||
    obj.synthetic === true ||
    Object.values(rawTasks).some(
      (v) => v && typeof v === 'object' && (v as Record<string, unknown>).source === 'synthetic_smoke',
    );

  const parsedCoreScore = asFiniteNumber(obj.core_score);
  const coreIndex =
    parsedCoreScore !== null
      ? parsedCoreScore
      : centeredVals.reduce((a, b) => a + b, 0) / centeredVals.length;

  return {
    preset: capLabel(obj.preset, fallbackPreset),
    source: smokeDetected ? 'synthetic_smoke' : capLabel(obj.source, 'jsonl'),
    isSyntheticSmoke: smokeDetected,
    coreIndex,
    tasks,
  };
}

export interface ParsedMds6Report {
  kind: 'mds6';
  preset: string;
  schema: string;
  seed?: number;
  vocabSize?: number;
  seqLen?: number;
  elapsedMs?: number;
  allFinite: boolean;
  compositeScore: number;
  axesAboveNoiseFloor: string[];
  axes: Record<
    Mds6AxisKey,
    {
      score: number;
      aboveNoiseFloor: boolean | null;
      randomChanceFloor: number | null;
      ciLow: number | null;
      ciHigh: number | null;
      raw: Record<string, unknown>;
    }
  >;
  rawPayload: Mds6Diagnostics;
}

export function isMds6Payload(rawJson: unknown): boolean {
  if (!rawJson || typeof rawJson !== 'object' || Array.isArray(rawJson)) return false;
  const obj = rawJson as Record<string, unknown>;
  return obj.schema === 'tinyarch-lab-diag-v1' || (Boolean(obj.axes) && typeof obj.axes === 'object' && !obj.tasks && !obj.core_tasks);
}

export function parseMds6Payload(rawJson: unknown, fallbackPreset = 'imported'): ParsedMds6Report {
  const obj = assertSafeObjectPayload(rawJson, 'MDS-6');
  const diag = obj as Mds6Diagnostics;
  const extracted = extractMds6Scores(diag);
  if (!extracted || extracted.composite === null) {
    throw new Error('No recognized MDS-6 axis scores found in tinyarch-lab-diag-v1 JSON');
  }

  const rawAboveSource = Array.isArray(diag.axes_above_noise_floor)
    ? diag.axes_above_noise_floor
    : extracted.aboveList;
  const axesAboveNoiseFloor = Array.from(
    new Set(
      rawAboveSource.filter(
        (id): id is Mds6AxisKey => typeof id === 'string' && ALLOWED_MDS6_AXIS_IDS.has(id),
      ),
    ),
  );

  const axes = {} as ParsedMds6Report['axes'];
  const sanitizedAxes: Partial<Record<Mds6AxisKey, Mds6AxisResult>> = {};
  const sanitizedAxisScores: Partial<Record<Mds6AxisKey, number>> = {};

  for (const { key } of MDS6_AXES) {
    const score = extracted.axes[key];
    if (score === null || !Number.isFinite(score)) {
      throw new Error(`Missing or non-finite MDS-6 axis score: ${key}`);
    }
    const axisObj = diag.axes?.[key];
    const ciLow = asFiniteNumber(axisObj?.paired_stats?.ci_low);
    const ciHigh = asFiniteNumber(axisObj?.paired_stats?.ci_high);
    const floor = asFiniteNumber(axisObj?.random_chance_floor);
    const aboveNoiseFloor = typeof axisObj?.above_noise_floor === 'boolean'
      ? axisObj.above_noise_floor
      : axesAboveNoiseFloor.includes(key)
        ? true
        : null;
    axes[key] = {
      score,
      aboveNoiseFloor,
      randomChanceFloor: floor,
      ciLow,
      ciHigh,
      raw: {},
    };
    sanitizedAxisScores[key] = score;
    sanitizedAxes[key] = {
      score,
      ...(floor !== null ? { random_chance_floor: floor } : {}),
      ...(aboveNoiseFloor !== null ? { above_noise_floor: aboveNoiseFloor } : {}),
      ...(ciLow !== null || ciHigh !== null
        ? {
            paired_stats: {
              ...(ciLow !== null ? { ci_low: ciLow } : {}),
              ...(ciHigh !== null ? { ci_high: ciHigh } : {}),
            },
          }
        : {}),
    };
  }

  const preset = capLabel(obj.preset, fallbackPreset);
  const schema = capLabel(obj.schema, 'tinyarch-lab-diag-v1');
  const seed = asFiniteNumber(diag.seed) ?? undefined;
  const vocabSize = asFiniteNumber(diag.vocab_size) ?? undefined;
  const seqLen = asFiniteNumber(diag.seq_len) ?? undefined;
  const elapsedMs = asFiniteNumber(diag.elapsed_ms) ?? undefined;

  const rawPayload: Mds6Diagnostics = {
    schema,
    ...(seed !== undefined ? { seed } : {}),
    ...(vocabSize !== undefined ? { vocab_size: vocabSize } : {}),
    ...(seqLen !== undefined ? { seq_len: seqLen } : {}),
    ...(elapsedMs !== undefined ? { elapsed_ms: elapsedMs } : {}),
    axes: sanitizedAxes,
    axis_scores: sanitizedAxisScores,
    composite_score: extracted.composite,
    axes_above_noise_floor: axesAboveNoiseFloor,
    all_finite: extracted.allFinite,
  };

  return {
    kind: 'mds6',
    preset,
    schema,
    seed,
    vocabSize,
    seqLen,
    elapsedMs,
    allFinite: extracted.allFinite,
    compositeScore: extracted.composite,
    axesAboveNoiseFloor,
    axes,
    rawPayload,
  };
}

