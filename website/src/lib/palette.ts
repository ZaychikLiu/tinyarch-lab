import type { Theme } from './types';

export interface FamilyStyle {
  labelEn: string;
  labelZh: string;
  light: string;
  dark: string;
  tintLight: string;
  tintDark: string;
}

/**
 * Okabe-Ito inspired 10-family categorical palette keyed by canonical preset families
 * with WCAG AA >= 4.5:1 ink contrast on both Archival Instrument (#FAF8F4 / #FFFFFF)
 * and Observatory Slate (#0D1117 / #141A22).
 */
export const FAMILY_PALETTE: Record<string, FamilyStyle> = {
  baseline: {
    labelEn: 'Dense KV',
    labelZh: '稠密注意力基线',
    light: '#1C5B9E',
    dark: '#69B1F8',
    tintLight: 'rgba(28, 91, 158, 0.11)',
    tintDark: 'rgba(105, 177, 248, 0.14)',
  },
  linear: {
    labelEn: 'Linear / SSM',
    labelZh: '线性与状态空间',
    light: '#157056',
    dark: '#4CD4AA',
    tintLight: 'rgba(21, 112, 86, 0.11)',
    tintDark: 'rgba(76, 212, 170, 0.14)',
  },
  kv_friendly: {
    labelEn: 'KV-Compressed',
    labelZh: 'KV 压缩注意力',
    light: '#0E6B7B',
    dark: '#4BCBE0',
    tintLight: 'rgba(14, 107, 123, 0.11)',
    tintDark: 'rgba(75, 203, 224, 0.14)',
  },
  sparse: {
    labelEn: 'Sparse Attention',
    labelZh: '稀疏注意力',
    light: '#6448B5',
    dark: '#AD95FA',
    tintLight: 'rgba(100, 72, 181, 0.11)',
    tintDark: 'rgba(173, 149, 250, 0.14)',
  },
  hybrid: {
    labelEn: 'Hybrid',
    labelZh: '混合架构',
    light: '#9A4523',
    dark: '#F3946C',
    tintLight: 'rgba(154, 69, 35, 0.11)',
    tintDark: 'rgba(243, 148, 108, 0.14)',
  },
  moe: {
    labelEn: 'MoE Routing',
    labelZh: 'MoE 路由',
    light: '#A12E6C',
    dark: '#EB85BC',
    tintLight: 'rgba(161, 46, 108, 0.11)',
    tintDark: 'rgba(235, 133, 188, 0.14)',
  },
  looped: {
    labelEn: 'Looped / Depth',
    labelZh: '循环深度',
    light: '#8E4B0C',
    dark: '#E8A94E',
    tintLight: 'rgba(142, 75, 12, 0.11)',
    tintDark: 'rgba(232, 169, 78, 0.14)',
  },
  residual: {
    labelEn: 'Residual & Norm',
    labelZh: '残差与归一化',
    light: '#5A4A42',
    dark: '#C5B0A4',
    tintLight: 'rgba(90, 74, 66, 0.11)',
    tintDark: 'rgba(197, 176, 164, 0.14)',
  },
  memory: {
    labelEn: 'Memory & Readout',
    labelZh: '外挂记忆与解码',
    light: '#9E3149',
    dark: '#E97C93',
    tintLight: 'rgba(158, 49, 73, 0.11)',
    tintDark: 'rgba(233, 124, 147, 0.14)',
  },
  others: {
    labelEn: 'Positional & Activation',
    labelZh: '位置编码与激活',
    light: '#4F6314',
    dark: '#A9CE55',
    tintLight: 'rgba(79, 99, 20, 0.11)',
    tintDark: 'rgba(169, 206, 85, 0.14)',
  },
};

export const FAMILY_ORDER = [
  'baseline',
  'linear',
  'kv_friendly',
  'sparse',
  'hybrid',
  'moe',
  'looped',
  'residual',
  'memory',
  'others',
] as const;

export const CURVE_REPLAY_PALETTE_LIGHT = [
  '#1C5B9E', '#9A4523', '#157056', '#A12E6C',
  '#6448B5', '#0E6B7B', '#8E4B0C', '#4F6314',
  '#9E3149', '#3D4856', '#0A6E4D', '#75419D',
  '#027494', '#6E5400',
];

export const CURVE_REPLAY_PALETTE_DARK = [
  '#69B1F8', '#F3946C', '#4CD4AA', '#EB85BC',
  '#AD95FA', '#4BCBE0', '#E8A94E', '#A9CE55',
  '#E97C93', '#B4C0CE', '#5CE1B2', '#C599F5',
  '#38BDF8', '#D9C04A',
];

const FALLBACK_FAMILY: FamilyStyle = {
  labelEn: 'Positional & Activation',
  labelZh: '位置编码与激活',
  light: '#4F6314',
  dark: '#A9CE55',
  tintLight: 'rgba(79, 99, 20, 0.11)',
  tintDark: 'rgba(169, 206, 85, 0.14)',
};

export function toneForFamily(family: string, theme: Theme): string {
  const rec = FAMILY_PALETTE[family] ?? FAMILY_PALETTE.others ?? FALLBACK_FAMILY;
  return theme === 'dark' ? rec.dark : rec.light;
}

export function tintForFamily(family: string, theme: Theme): string {
  const rec = FAMILY_PALETTE[family] ?? FAMILY_PALETTE.others ?? FALLBACK_FAMILY;
  return theme === 'dark' ? rec.tintDark : rec.tintLight;
}

export function shadeHex(hex: string, idx: number): string {
  const shift = ((idx % 5) - 2) * 10;
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return hex;
  const r = Math.min(255, Math.max(0, parseInt(clean.slice(0, 2), 16) + shift));
  const g = Math.min(255, Math.max(0, parseInt(clean.slice(2, 4), 16) + shift));
  const b = Math.min(255, Math.max(0, parseInt(clean.slice(4, 6), 16) + shift));
  return `#${r.toString(16).padStart(2, '0')}${g.toString(16).padStart(2, '0')}${b.toString(16).padStart(2, '0')}`;
}
