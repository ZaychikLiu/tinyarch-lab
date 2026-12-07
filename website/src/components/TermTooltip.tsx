import React, { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import type { Lang } from '../lib/types';

export type GlossaryKey =
  | 'bpb'
  | 'tpp'
  | 'crn'
  | 'isoflop'
  | 'mqar'
  | 'mds6'
  | 'core22'
  | 'mup'
  | 'pion'
  | 'collapse';

const GLOSSARY: Record<GlossaryKey, { labelEn: string; labelZh: string; bodyEn: string; bodyZh: string }> = {
  bpb: {
    labelEn: 'BPB (Bits per Byte)',
    labelZh: 'BPB（每字节比特数）',
    bodyEn: 'Tokenizer-independent cross-entropy measured in bits per UTF-8 byte. Lower is better.',
    bodyZh: '与分词器词表大小无关的语言建模交叉熵（单位：比特/UTF-8 字节）。越低越好。',
  },
  tpp: {
    labelEn: 'TPP (Tokens per Parameter)',
    labelZh: 'TPP（单参数训练词元数）',
    bodyEn: 'Ratio of total training tokens to active non-embedding parameters (Chinchilla optimal dense ratio is ~20).',
    bodyZh: '总训练 token 数与非嵌入激活参数量之比（Chinchilla 稠密最优比约为 20）。',
  },
  crn: {
    labelEn: 'CRN (Common Random Numbers)',
    labelZh: 'CRN（共同随机数控制）',
    bodyEn: 'Paired multi-seed protocol where every arm sees identical data order and init seeds for paired bootstrap confidence intervals.',
    bodyZh: '各实验臂共享相同数据序列顺序与初始化种子，用于构造配对自助置信区间与准确标准误。',
  },
  isoflop: {
    labelEn: 'IsoFLOP Alignment',
    labelZh: 'IsoFLOP 等算力对齐',
    bodyEn: 'Width/FFN calibration locking every candidate within ±1% preflight and ±2% cumulative executed FLOPs of Dense GQA.',
    bodyZh: '自动调节模型宽度/隐藏层维度，使所有候选在预检 ±1% 与累计 ±2% 误差内对齐 Dense GQA 训练算力。',
  },
  mqar: {
    labelEn: 'MQAR (Multi-Query Associative Recall)',
    labelZh: 'MQAR（多查询联想记忆召回）',
    bodyEn: 'Synthetic associative recall accuracy measuring working-memory key-value retrieval under bounded state capacity.',
    bodyZh: '多查询键值联想召回准确率，用于检验受限状态容量下的上下文工作记忆检索能力。',
  },
  mds6: {
    labelEn: 'MDS-6 Suite',
    labelZh: 'MDS-6 六维机理诊断',
    bodyEn: 'Mechanistic Diagnostic Suite measuring needle recall, state tracking, induction copy, long-context slope, tokenizer BPB, and spike forensics.',
    bodyZh: '6 项客观机制探针：长程检索、状态跟踪、归纳复制、长上下文斜率、词表无关 BPB 与训练尖峰取证。',
  },
  core22: {
    labelEn: 'CORE-22',
    labelZh: 'CORE-22 下游评测基准',
    bodyEn: '22-task capability suite bound to T2-50B runs. T0 micro-CPU models explicitly keep CORE-22 OPEN instead of fabricating scale-extrapolated scores.',
    bodyZh: '面向 T2-50B 规模集群绑定的 22 项能力评测集。T0 微缩实验显式标注 OPEN，拒绝跨尺度虚报大尺度分数。',
  },
  mup: {
    labelEn: 'μP / CompleteP Transfer',
    labelZh: 'μP 与深度 CompleteP 迁移',
    bodyEn: 'Maximal Update Parameterization scaling init std and LR cleanly across widths/depths; matrix-only optimizers maintain O(1) spectral LR.',
    bodyZh: '最大更新参数化与深度完备缩放，使不同宽度/深度下的最优学习率与谱更新保持不变。',
  },
  pion: {
    labelEn: 'Pion Optimizer',
    labelZh: 'Pion 等谱正交优化器',
    bodyEn: 'Skew-symmetric Lie-algebra matrix-exponential update with zero weight decay on matrix weights to preserve exact orthogonality.',
    bodyZh: '在反对称矩阵李代数上执行矩阵指数（及 msign/Cayley）与零权重衰减更新，严格保持矩阵等谱性与高有效秩。',
  },
  collapse: {
    labelEn: 'Universal Scaling Collapse',
    labelZh: 'Universal Scaling 轨迹坍缩',
    bodyEn: 'Decay-normalized training trajectories (cosine / WSD) collapse onto a closed-form master curve Φ(x), enabling early-stop terminal extrapolation.',
    bodyZh: '带衰减调度（Cosine / WSD）的多尺度训练轨迹可坍缩至同一主曲线 Φ(x)，支持早期前缀预测终局损失。',
  },
};

export const TermTooltip: React.FC<{ term: GlossaryKey; lang: Lang; align?: 'left' | 'right'; children?: React.ReactNode }> = ({
  term,
  lang,
  align = 'left',
  children,
}) => {
  const [open, setOpen] = useState(false);
  const [flipRight, setFlipRight] = useState(align === 'right');
  const [placeBelow, setPlaceBelow] = useState(false);
  const wrapRef = useRef<HTMLSpanElement>(null);
  const id = useId();
  const entry = GLOSSARY[term];

  useLayoutEffect(() => {
    if (!open || !wrapRef.current || typeof window === 'undefined') {
      setFlipRight(align === 'right');
      setPlaceBelow(false);
      return;
    }
    const rect = wrapRef.current.getBoundingClientRect();
    setFlipRight(align === 'right' || rect.left + 296 > window.innerWidth);
    setPlaceBelow(rect.top < 170);
  }, [open, align]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  return (
    <span
      ref={wrapRef}
      className="term-wrap"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        className="term-trigger"
        aria-describedby={open ? id : undefined}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
      >
        {children ?? (lang === 'zh' ? entry.labelZh : entry.labelEn)}
      </button>
      {open && (
        <span
          role="tooltip"
          id={id}
          className={`term-popover ${flipRight ? 'align-right' : ''} ${placeBelow ? 'place-below' : ''}`.trim()}
        >
          <strong style={{ display: 'block', marginBottom: 3, color: 'var(--ink-strong)' }}>
            {lang === 'zh' ? entry.labelZh : entry.labelEn}
          </strong>
          {lang === 'zh' ? entry.bodyZh : entry.bodyEn}
        </span>
      )}
    </span>
  );
};
