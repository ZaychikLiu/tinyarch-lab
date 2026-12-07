import { useEffect, useMemo, useRef, useState } from 'react';
import { LM_LOSS_MODES, STABLE_GDN2_MODES, type ConfigSummary, type Lang, type PresetRecord } from '../lib/types';
import { configLabel, localizeTerm, t } from '../lib/i18n';
import { LINEAR_MIXERS, SPARSE_MIXERS, estimateArchitectureCost, fmtBytes, fmtCount, fmtFlops, fmtNum, fmtPct } from '../lib/math';
import { COMPOSER_OPTIMIZERS, CONFIG_MODE_DEFAULTS, createPresetConfig, normalizeComposerConfig, serializeComposerConfig, type ComposerConfig } from '../lib/composerConfig';
import { ArchDiagram } from './ArchDiagram';
import { LiveCompositionSimulator } from './LiveCompositionSimulator';

const DEFAULT_CFG: ComposerConfig = {
  ...CONFIG_MODE_DEFAULTS,
  d_model: 768,
  n_layers: 12,
  n_heads: 12,
  n_kv_heads: 4,
  head_dim: 64,
  d_ff: 2048,
  mixer: 'gqa',
  pe: 'rope',
  residual: 'prenorm',
  norm: 'rmsnorm',
  ffn: 'swiglu',
  loop_mode: 'none',
  memory_aug: 'none',
  moe_num_experts: 8,
  moe_top_k: 2,
  chunk_size: 16,
  seq_len: 2048,
  loop_repeats: 2,
  moe_balance: 'aux_loss',
};

const BASELINE_KV_MIXERS = [
  'mha', 'gqa', 'mqa', 'swa', 'mla', 'gva', 'tpa', 'yoco', 'yoco_pp',
  'fox', 'inkling_rel', 'wall_attn', 'multimax', 'entmax_attn', 'row_l2_attn',
  'mova', 'kv_mirror', 'nha', 'csa2', 'ksa', 'orthros', 'maglev',
  'stickbreaking_attn', 'parallax',
];

const LINEAR_MIXER_LIST = [
  'gdn', 'kda', 'deltanet', 'deltaproduct', 'deltaformer', 'gdn2', 'stable_gdn2',
  'precond_gdn', 'precond_kda', 'momentum_deltanet', 'gka', 'gla', 'simple_gla',
  'gsa', 'gsa2', 'retnet', 'abc', 'based', 'rebased', 'lightnet', 'hgrn', 'hgrn2',
  'mamba1', 'mamba2', 'mamba3', 'rwkv6', 'rwkv7', 'titans', 'ttt_linear', 'ttt_mlp',
  'lact', 'comba', 'mesanet', 'path', 'rodimus', 'log_linear', 'elu_linear',
  'elu_norm', 'elu_qknorm', 'mom', 'ham', 'cyfa', 'kla', 'eda', 'lightning',
  'mlstm', 'lfm2_conv', 'gau_relu2', 'raven', 'gated_oja', 'fix',
];

const SPARSE_MIXER_LIST = [
  'dsa', 'nsa', 'moba', 'qsa', 'seer', 'cobs', 'hysparse2',
  'cat_attn', 'dosa', 'infllm_v2', 'twilight', 'chunk_attn',
];

const HYBRID_MIXER_LIST = ['hymba', 'hybrid_3_1', 'hybrid_kda_mla'];

const CORE_MIXERS = [
  ...BASELINE_KV_MIXERS,
  ...LINEAR_MIXER_LIST,
  ...SPARSE_MIXER_LIST,
  ...HYBRID_MIXER_LIST,
];

const CORE_RESIDUALS = [
  'denseformer', 'laurel', 'mudd', 'prenorm', 'postnorm', 'deepnorm', 'perinorm',
  'value_residual', 'hc', 'mhc', 'mhc_lite', 'go_mhc', 'ihc', 'simple_hc',
  'xhc', 'attnres', 'block_attnres', 'moda', 'msar', 'dual_stream_norm',
  'ngpt', 'post_ln_revival', 'unet_skip', 'mhar', 'lr_attnres', 'whitematter',
  'sandwich', 'ddl',
];

const CORE_FFN_MODES = ['situ_glu', 'swiglu', 'conv_swiglu', 'relu2', 'powlu', 'moe', 'latent_moe'];
const CORE_LOOP_MODES = [
  'none', 'abcabc', 'aabbcc', 'prc', 'ouro', 'mor', 'deeploop', 'shift1_fbt',
  'ut_act', 'loopformer', 'circle', 'benice', 'yoco_u', 'plt', 'discoloop',
  'foil', 'huginn', 'fixed_recursive', 'fbt_shortcut', 'deq',
];
const CORE_MEMORY_AUGS = ['none', 'engram', 'xgram', 'memory_attn', 'pkm', 'ple_stem', 'cartridge', 'oe'];
const CORE_MOE_ROUTER_MODES = ['shared', 'per_step', 'step_conditioned'];
const CORE_PES = ['half_truncated_rope', 'rope', 'partial_rope', 'yarn', 'nope', 'fope', 'alibi', 'grape', 'drope', 'rope_2d', 'pope'];
const CORE_NORMS = ['rmsnorm', 'zero_centered_rmsnorm', 'gated_norm', 'dyt', 'layernorm', 'param_free_rmsnorm', 'seednorm', 'avnorm', 'derf'];

function NumericConfigInput({
  value,
  step,
  min,
  onCommit,
}: {
  value: number;
  step: number | 'any';
  min: number;
  onCommit: (next: number) => void;
}) {
  const [draft, setDraft] = useState(String(value));
  useEffect(() => {
    setDraft(String(value));
  }, [value]);

  return (
    <input
      type="number"
      step={step}
      min={min}
      value={draft}
      onChange={(e) => {
        const raw = e.target.value;
        setDraft(raw);
        if (raw.trim() === '') return;
        const parsed = Number(raw);
        if (Number.isFinite(parsed) && parsed >= min) {
          onCommit(parsed);
        }
      }}
      onBlur={() => {
        const parsed = Number(draft);
        if (draft.trim() === '' || !Number.isFinite(parsed)) {
          setDraft(String(value));
          return;
        }
        const clamped = Math.max(min, parsed);
        setDraft(String(clamped));
        onCommit(clamped);
      }}
    />
  );
}

const fmtTokens = (n: number): string => {
  if (!Number.isFinite(n) || n <= 0) return '—';
  if (n >= 1e12) return `${(n / 1e12).toFixed(1)}T`;
  return fmtCount(n);
};

export function FiveAxisComposer({
  presets,
  composerPreset,
  lang,
  embedded = false,
  focusAxis,
  onConfigChange,
}: {
  presets: PresetRecord[];
  composerPreset: PresetRecord | null;
  lang: Lang;
  embedded?: boolean;
  focusAxis?: string;
  onConfigChange?: (cfg: Partial<ConfigSummary>) => void;
}) {
  const axisFocusStyle = (axis: string): React.CSSProperties | undefined =>
    focusAxis === axis
      ? { outline: '1.5px solid var(--cta)', borderRadius: 6, padding: 4, background: 'var(--cta-tint)' }
      : undefined;
  const defaultPreset = useMemo(
    () => presets.find((p) => p.name === 'dense_gqa') ?? presets[0],
    [presets],
  );
  const [cfg, setRawCfg] = useState<ComposerConfig>(() =>
    composerPreset
      ? createPresetConfig(composerPreset, DEFAULT_CFG)
      : defaultPreset
        ? createPresetConfig(defaultPreset, DEFAULT_CFG)
        : DEFAULT_CFG,
  );
  const userEditedRef = useRef(false);
  const didInitDefaultRef = useRef(Boolean(composerPreset));
  const lastExternalPresetRef = useRef<string | null>(composerPreset?.name ?? null);
  const setCfg = (next: ComposerConfig) => {
    userEditedRef.current = true;
    const normalized = normalizeComposerConfig(next);
    setRawCfg(normalized);
    onConfigChange?.(normalized);
  };
  const [optimizer, setOptimizer] = useState<string>('adamw');
  const [copyStatus, setCopyStatus] = useState<{ kind: 'idle' | 'ok' | 'err'; text: string }>({
    kind: 'idle',
    text: '',
  });
  const [selectedPresetName, setSelectedPresetName] = useState<string>(
    composerPreset?.name ?? defaultPreset?.name ?? 'dense_gqa',
  );
  const estimate = useMemo(() => estimateArchitectureCost(cfg), [cfg]);

  const mixerGroups = useMemo(() => {
    const allMixers = Array.from(
      new Set([...CORE_MIXERS, ...presets.map((p) => p.config_summary.mixer).filter((v): v is string => typeof v === 'string'), cfg.mixer ?? 'gqa']),
    );
    const hybrid = allMixers.filter((m) => HYBRID_MIXER_LIST.includes(m) || m.startsWith('hybrid'));
    const linear = allMixers.filter((m) => !hybrid.includes(m) && (LINEAR_MIXERS.has(m) || LINEAR_MIXER_LIST.includes(m)));
    const sparse = allMixers.filter((m) => !hybrid.includes(m) && !linear.includes(m) && (SPARSE_MIXERS.has(m) || SPARSE_MIXER_LIST.includes(m)));
    const denseKv = allMixers.filter((m) => !hybrid.includes(m) && !linear.includes(m) && !sparse.includes(m));
    return [
      { label: lang === 'zh' ? '稠密与 KV 优化注意力' : 'Dense & KV-Friendly Attention', items: denseKv },
      { label: lang === 'zh' ? '线性注意力 / 状态空间 / 快权重' : 'Linear / SSM / Fast-Weight Mixers', items: linear },
      { label: lang === 'zh' ? '稀疏与自适应注意力' : 'Sparse & Adaptive Attention', items: sparse },
      { label: lang === 'zh' ? '混合架构' : 'Hybrid Layouts', items: hybrid },
    ].filter((g) => g.items.length > 0);
  }, [cfg.mixer, lang, presets]);

  const residualOptions = useMemo(
    () => Array.from(new Set([...CORE_RESIDUALS, ...presets.map((p) => p.config_summary.residual).filter((v): v is string => typeof v === 'string'), cfg.residual ?? 'prenorm'])),
    [cfg.residual, presets],
  );
  const ffnOptions = useMemo(
    () => Array.from(new Set([...CORE_FFN_MODES, ...presets.map((p) => p.config_summary.ffn).filter((v): v is string => typeof v === 'string'), cfg.ffn ?? 'swiglu'])),
    [cfg.ffn, presets],
  );
  const loopOptions = useMemo(
    () => Array.from(new Set([...CORE_LOOP_MODES, ...presets.map((p) => p.config_summary.loop_mode).filter((v): v is string => typeof v === 'string'), cfg.loop_mode ?? 'none'])),
    [cfg.loop_mode, presets],
  );
  const memoryOptions = useMemo(
    () => Array.from(new Set([...CORE_MEMORY_AUGS, ...presets.map((p) => p.config_summary.memory_aug).filter((v): v is string => typeof v === 'string'), cfg.memory_aug ?? 'none'])),
    [cfg.memory_aug, presets],
  );
  const widthLayerValue = `${cfg.d_model ?? 768}|${cfg.n_layers ?? 12}`;
  const widthLayerOptions = useMemo(
    () =>
      Array.from(
        new Set([
          '32|4',
          '128|4',
          '512|12',
          '768|12',
          '1024|24',
          '2048|28',
          ...presets.map((p) => `${p.config_summary.d_model}|${p.config_summary.n_layers}`),
          widthLayerValue,
        ]),
      ),
    [widthLayerValue, presets],
  );

  const handlePresetLoad = (name: string) => {
    setSelectedPresetName(name);
    const found = presets.find((p) => p.name === name);
    if (found) {
      userEditedRef.current = true;
      const next = createPresetConfig(found, DEFAULT_CFG);
      setRawCfg(next);
      onConfigChange?.(next);
    }
  };

  const handleWidthLayersChange = (val: string) => {
    const [d = 768, L = 12] = val.split('|').map(Number);
    const prevD = Math.max(1, cfg.d_model ?? 768);
    const ratio = d / prevD;
    const heads = [16, 12, 8, 4, 2, 1].find((n) => d % n === 0 && d / n >= 8) ?? 1;
    const kvHeads = Math.max(1, Math.floor(heads / 2));
    const hd = Math.max(8, Math.floor(d / heads));
    const scaleDim = (v: number | undefined, fallback: number, min = 8) =>
      typeof v === 'number' && Number.isFinite(v) ? Math.max(min, Math.round(v * ratio)) : fallback;
    setCfg({
      ...cfg,
      d_model: d,
      n_layers: L,
      n_heads: heads,
      n_kv_heads: kvHeads,
      head_dim: hd,
      d_ff: Math.round((d * 8) / 3),
      kv_lora_rank: scaleDim(cfg.kv_lora_rank, Math.max(16, Math.floor(d / 4))),
      q_lora_rank: scaleDim(cfg.q_lora_rank, Math.max(16, Math.floor(d / 4))),
      rope_head_dim: Math.min(hd, scaleDim(cfg.rope_head_dim, Math.min(32, hd), 8)),
      moe_expert_dim: scaleDim(cfg.moe_expert_dim, Math.round((d * 8) / 3)),
      moe_latent_dim: scaleDim(cfg.moe_latent_dim, Math.max(16, Math.floor(d / 2))),
    });
  };

  const copyConfigJson = async () => {
    try {
      await navigator.clipboard.writeText(serializeComposerConfig(cfg));
      setCopyStatus({ kind: 'ok', text: lang === 'zh' ? '已复制配置 JSON' : 'Copied Config JSON' });
    } catch {
      setCopyStatus({ kind: 'err', text: lang === 'zh' ? '复制失败' : 'Copy failed' });
    }
  };

  useEffect(() => {
    if (composerPreset && composerPreset.name !== lastExternalPresetRef.current) {
      lastExternalPresetRef.current = composerPreset.name;
      didInitDefaultRef.current = true;
      userEditedRef.current = false;
      setSelectedPresetName(composerPreset.name);
      const next = createPresetConfig(composerPreset, DEFAULT_CFG);
      setRawCfg(next);
      onConfigChange?.(next);
      return;
    }
    if (!composerPreset && !didInitDefaultRef.current && !userEditedRef.current && defaultPreset) {
      didInitDefaultRef.current = true;
      setSelectedPresetName(defaultPreset.name);
      const next = createPresetConfig(defaultPreset, DEFAULT_CFG);
      setRawCfg(next);
      onConfigChange?.(next);
    }
  }, [composerPreset, defaultPreset, onConfigChange]);

  // Compact HBM & T3 token feasibility estimates (weightBytes applies 0.25B only to ternary hidden matrices)
  const weightBytes = estimate.weightBytes;
  const cacheAtSeq = estimate.kvOrStateBytesPerToken * cfg.seq_len + estimate.fixedStateBytes;
  const t3TokenHorizon = estimate.flopsPerToken > 0 ? 1e20 / estimate.flopsPerToken : 0;

  const composerHeader = (
    <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: embedded ? 'flex-end' : 'space-between', alignItems: 'center', gap: 12, marginBottom: 14 }}>
      {!embedded && (
        <h2 className="card-title">
          {t(lang, 'composerHeading')}
        </h2>
      )}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
          <label className="composer-preset-label">
            <span style={{ color: 'var(--muted)' }}>{t(lang, 'loadPresetLabel')}:</span>
            <select
              className="composer-preset-select"
              value={selectedPresetName}
              onChange={(e) => handlePresetLoad(e.target.value)}
            >
              {presets.map((p) => (
                <option key={p.name} value={p.name}>
                  {p.title} ({p.name})
                </option>
              ))}
            </select>
          </label>
          <button type="button" className="btn-secondary" onClick={() => void copyConfigJson()}>
            {lang === 'zh' ? '复制配置 JSON' : 'Copy Config JSON'}
          </button>
          {copyStatus.text && (
            <span
              role="status"
              className="mono"
              style={{ fontSize: 12, color: copyStatus.kind === 'err' ? 'var(--err)' : 'var(--ok)' }}
            >
              {copyStatus.text}
            </span>
          )}
        </div>
      </div>
  );

  const fieldStyle: React.CSSProperties = {
    display: 'flex',
    flexDirection: 'column',
    gap: 4,
    minWidth: 0,
  };
  const fieldLabelStyle: React.CSSProperties = {
    fontSize: 11.5,
    color: 'var(--muted)',
    fontWeight: 550,
    whiteSpace: 'nowrap',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
  };

  const inner = (
    <>
      {composerHeader}
      <div className="two-col">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="surface-inset">
            <div style={{ fontSize: 12.5, fontWeight: 650, color: 'var(--ink-strong)', marginBottom: 10 }}>
              {lang === 'zh' ? '五轴核心结构' : 'Architecture Axes'}
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: '10px 12px' }}>
              <label style={{ ...fieldStyle, ...axisFocusStyle('mixer') }}>
                <span style={fieldLabelStyle}>{lang === 'zh' ? '序列混合器' : 'Sequence Mixer'}</span>
                <select
                  value={cfg.mixer}
                  onChange={(e) => setCfg({ ...cfg, mixer: e.target.value, layer_mixers: [], hybrid_global_every: 0 })}
                  style={{ width: '100%' }}
                >
                  {mixerGroups.map((grp) => (
                    <optgroup key={grp.label} label={grp.label}>
                      {grp.items.map((m) => (
                        <option key={m} value={m}>{configLabel(m, lang)}</option>
                      ))}
                    </optgroup>
                  ))}
                </select>
              </label>

              <label style={{ ...fieldStyle, ...axisFocusStyle('pe') }}>
                <span style={fieldLabelStyle}>{lang === 'zh' ? '位置编码' : 'Position Encoding'}</span>
                <select value={cfg.pe} onChange={(e) => setCfg({ ...cfg, pe: e.target.value })} style={{ width: '100%' }}>
                  {Array.from(new Set([cfg.pe ?? '', ...CORE_PES, ...presets.map((p) => p.config_summary.pe)])).filter(Boolean).map((value) => (
                    <option key={value} value={value}>{configLabel(value, lang)}</option>
                  ))}
                </select>
              </label>

              <label style={{ ...fieldStyle, ...axisFocusStyle('residual') }}>
                <span style={fieldLabelStyle}>{lang === 'zh' ? '残差通路' : 'Residual Highway'}</span>
                <select
                  value={cfg.residual}
                  onChange={(e) => setCfg({ ...cfg, residual: e.target.value })}
                  style={{ width: '100%' }}
                >
                  {residualOptions.map((r) => (
                    <option key={r} value={r}>{configLabel(r, lang)}</option>
                  ))}
                </select>
              </label>

              <label style={{ ...fieldStyle, ...axisFocusStyle('norm') }}>
                <span style={fieldLabelStyle}>{lang === 'zh' ? '归一化' : 'Normalization'}</span>
                <select value={cfg.norm} onChange={(e) => setCfg({ ...cfg, norm: e.target.value })} style={{ width: '100%' }}>
                  {Array.from(new Set([cfg.norm ?? '', ...CORE_NORMS, ...presets.map((p) => p.config_summary.norm)])).filter(Boolean).map((value) => (
                    <option key={value} value={value}>{configLabel(value, lang)}</option>
                  ))}
                </select>
              </label>

              <label style={{ ...fieldStyle, ...axisFocusStyle('ffn') }}>
                <span style={fieldLabelStyle}>{lang === 'zh' ? '前馈 / MoE' : 'FFN / MoE'}</span>
                <select
                  value={cfg.ffn ?? 'swiglu'}
                  onChange={(e) => setCfg({ ...cfg, ffn: e.target.value })}
                  style={{ width: '100%' }}
                >
                  {ffnOptions.map((val) => (
                    <option key={val} value={val}>{configLabel(val, lang)}</option>
                  ))}
                </select>
              </label>

              <label style={{ ...fieldStyle, ...axisFocusStyle('loop_mode') }}>
                <span style={fieldLabelStyle}>{lang === 'zh' ? '循环模式' : 'Loop Mode'}</span>
                <select
                  value={cfg.loop_mode ?? 'none'}
                  onChange={(e) => setCfg({ ...cfg, loop_mode: e.target.value })}
                  style={{ width: '100%' }}
                >
                  {loopOptions.map((val) => (
                    <option key={val} value={val}>{configLabel(val, lang)}</option>
                  ))}
                </select>
              </label>

              <label style={{ ...fieldStyle, ...axisFocusStyle('loop_mode') }}>
                <span style={fieldLabelStyle}>{lang === 'zh' ? '记忆增强' : 'Memory Aug'}</span>
                <select
                  value={cfg.memory_aug ?? 'none'}
                  onChange={(e) => setCfg({ ...cfg, memory_aug: e.target.value })}
                  style={{ width: '100%' }}
                >
                  {memoryOptions.map((val) => (
                    <option key={val} value={val}>{configLabel(val, lang)}</option>
                  ))}
                </select>
              </label>

              {(cfg.ffn === 'moe' || cfg.ffn === 'latent_moe') && (
                <label style={{ ...fieldStyle, ...axisFocusStyle('ffn') }}>
                  <span style={fieldLabelStyle}>{lang === 'zh' ? 'MoE 路由平衡' : 'MoE routing balance'}</span>
                  <select value={cfg.moe_balance ?? 'aux_loss'} onChange={(e) => setCfg({ ...cfg, moe_balance: e.target.value })} style={{ width: '100%' }}>
                    {Array.from(new Set(['relu_routing', 'aux_loss', 'aux_free', 'quantile', 'mqb', 'hash', 'expert_choice', 'zero_expert_top_p', ...presets.map((preset) => preset.config_summary.moe_balance).filter((v): v is string => !!v)])).map((mode) => (
                      <option key={mode}>{mode}</option>
                    ))}
                  </select>
                </label>
              )}

              {(cfg.loop_mode ?? 'none') !== 'none' && (
                <>
                  <label style={fieldStyle}>
                    <span style={fieldLabelStyle}>{lang === 'zh' ? '循环次数 (R)' : 'Loop Repeats (R)'}</span>
                    <select
                      value={String(cfg.loop_repeats ?? 2)}
                      onChange={(e) => setCfg({ ...cfg, loop_repeats: Number(e.target.value) })}
                      style={{ width: '100%' }}
                    >
                      {[1, 2, 3, 4, 6, 8].map((r) => (
                        <option key={r} value={String(r)}>{r}×</option>
                      ))}
                    </select>
                  </label>

                  <label style={fieldStyle}>
                    <span style={fieldLabelStyle}>{lang === 'zh' ? '跨循环共享 KV' : 'Share Global KV'}</span>
                    <select
                      value={cfg.loop_share_global_kv ? 'true' : 'false'}
                      onChange={(e) => setCfg({ ...cfg, loop_share_global_kv: e.target.value === 'true' })}
                      style={{ width: '100%' }}
                    >
                      <option value="false">{lang === 'zh' ? '不共享 (R× KV)' : 'Unshared (R× KV)'}</option>
                      <option value="true">{lang === 'zh' ? '共享 (1× KV)' : 'Shared (1× KV)'}</option>
                    </select>
                  </label>
                </>
              )}

              {(cfg.loop_mode ?? 'none') !== 'none' && (cfg.ffn === 'moe' || cfg.ffn === 'latent_moe') && (
                <label style={fieldStyle}>
                  <span style={fieldLabelStyle}>{lang === 'zh' ? '循环 MoE 路由' : 'MoE Loop Router'}</span>
                  <select
                    value={cfg.moe_loop_router_mode ?? 'shared'}
                    onChange={(e) => setCfg({ ...cfg, moe_loop_router_mode: e.target.value })}
                    style={{ width: '100%' }}
                  >
                    {CORE_MOE_ROUTER_MODES.map((rm) => (
                      <option key={rm} value={rm}>{localizeTerm(rm, lang)}</option>
                    ))}
                  </select>
                </label>
              )}
            </div>
          </div>

          <div className="surface-inset">
            <div style={{ fontSize: 12.5, fontWeight: 650, color: 'var(--ink-strong)', marginBottom: 10 }}>
              {lang === 'zh' ? '维度与训练配置' : 'Dimensions & Training'}
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: '10px 12px' }}>
              <label style={fieldStyle}>
                <span style={fieldLabelStyle}>{lang === 'zh' ? '宽度 / 层数' : 'd_model / Layers'}</span>
                <select
                  value={widthLayerValue}
                  onChange={(e) => handleWidthLayersChange(e.target.value)}
                  style={{ width: '100%' }}
                >
                  {widthLayerOptions.map((wl) => {
                    const [d, L] = wl.split('|');
                    return (
                      <option key={wl} value={wl}>
                        d={d} · L={L}
                      </option>
                    );
                  })}
                </select>
              </label>

              <label style={fieldStyle}>
                <span style={fieldLabelStyle}>{configLabel('kv_share_mode', lang)}</span>
                <select
                  value={cfg.kv_share_mode ?? 'none'}
                  disabled={(cfg.n_layers ?? 12) < 2}
                  onChange={(e) => setCfg({ ...cfg, kv_share_mode: e.target.value as 'none' | 'cla' | 'ced' })}
                  style={{ width: '100%' }}
                >
                  {(['none', 'cla', 'ced'] as const).map((mode) => (
                    <option key={mode} value={mode}>{configLabel(mode, lang)}</option>
                  ))}
                </select>
              </label>

              <label style={fieldStyle}>
                <span style={fieldLabelStyle}>{configLabel('attn_temp_mode', lang)}</span>
                <select
                  value={cfg.attn_temp_mode ?? 'none'}
                  onChange={(e) => setCfg({ ...cfg, attn_temp_mode: e.target.value as 'none' | 'irope' | 'ssmax' | 'yarn_mscale' })}
                  style={{ width: '100%' }}
                >
                  {(['none', 'irope', 'ssmax', 'yarn_mscale'] as const).map((mode) => (
                    <option key={mode} value={mode}>{configLabel(mode, lang)}</option>
                  ))}
                </select>
              </label>

              <label style={fieldStyle}>
                <span style={fieldLabelStyle}>{lang === 'zh' ? `优化器（${COMPOSER_OPTIMIZERS.length} 种）` : `Optimizer (${COMPOSER_OPTIMIZERS.length})`}</span>
                <select
                  value={optimizer}
                  onChange={(e) => setOptimizer(e.target.value)}
                  style={{ width: '100%' }}
                >
                  {COMPOSER_OPTIMIZERS.map((mode) => (
                    <option key={mode} value={mode}>{configLabel(mode, lang)}</option>
                  ))}
                </select>
              </label>

              {([
                ['softcap_mode', ['tanh', 'isru']],
                ['lm_loss_mode', LM_LOSS_MODES],
                ...(cfg.mixer === 'stable_gdn2' ? [['stable_gdn2_mode', STABLE_GDN2_MODES]] : []),
                ...(cfg.use_value_embed ? [['value_embed_pattern', ['all', 'ends']]] : []),
                ...(['moe', 'latent_moe'].includes(cfg.ffn ?? '') ? [['moe_expert_ffn', ['swiglu', 'relu2', 'conv_swiglu', 'situ_glu']]] : []),
              ] as Array<[string, readonly string[]]>).map(([key, modes]) => (
                <label style={fieldStyle} key={key}>
                  <span style={fieldLabelStyle}>{configLabel(key, lang)}</span>
                  <select value={String(cfg[key as keyof ConfigSummary] ?? modes[0])} onChange={(e) => setCfg({ ...cfg, [key]: e.target.value })} style={{ width: '100%' }}>
                    {modes.map((mode) => <option key={mode} value={mode}>{configLabel(mode, lang)}</option>)}
                  </select>
                </label>
              ))}

              {([
                'logit_softcap',
                ...(cfg.ffn === 'powlu' ? ['powlu_degree'] : []),
                ...(cfg.lm_loss_mode !== 'cross_entropy' ? ['lm_loss_alpha'] : []),
                ...((cfg.ffn === 'situ_glu' || cfg.moe_expert_ffn === 'situ_glu') ? ['situ_beta1', 'situ_beta2'] : []),
              ] as const).map((key) => (
                <label style={fieldStyle} key={key}>
                  <span style={fieldLabelStyle}>{configLabel(key, lang)}</span>
                  <NumericConfigInput
                    value={Number(cfg[key as keyof ConfigSummary] ?? 0)}
                    step={key === 'powlu_degree' ? 1 : 'any'}
                    min={key === 'powlu_degree' ? 2 : key === 'logit_softcap' ? 0 : 0.01}
                    onCommit={(nextVal) => setCfg({ ...cfg, [key]: nextVal })}
                  />
                </label>
              ))}
            </div>

            <div className="chip-list" style={{ marginTop: 12, paddingTop: 10, borderTop: '1px solid var(--line)', gap: '8px 14px' }}>
              {([
                'talking_heads',
                'bitnet_ternary',
                'qk_norm',
                'paired_heads',
                'key_offset',
                'use_value_embed',
                ...(['moe', 'latent_moe'].includes(cfg.ffn ?? '') ? ['moe_renorm'] : []),
                ...(cfg.ffn === 'latent_moe' ? ['moe_bottleneck_norm'] : []),
              ] as const).map((key) => (
                <label
                  key={key}
                  style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--ink-soft)', cursor: 'pointer' }}
                >
                  <input
                    type="checkbox"
                    checked={Boolean(cfg[key as keyof ConfigSummary])}
                    disabled={key === 'paired_heads' && (cfg.n_heads ?? 4) % 2 !== 0}
                    style={{ accentColor: 'var(--cta)' }}
                    onChange={(e) => setCfg({ ...cfg, [key]: e.target.checked })}
                  />
                  <span>{configLabel(key, lang)}</span>
                </label>
              ))}
            </div>

            <div style={{ marginTop: 12, paddingTop: 10, borderTop: '1px solid var(--line)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
                <span>{lang === 'zh' ? '序列长度' : 'Sequence Length'}: <strong className="mono">{cfg.seq_len}</strong></span>
                <span>{lang === 'zh' ? '注意力核占比' : 'Attn Kernel Share'}: <strong className="mono">{fmtPct(estimate.attnSharePct, 1)}</strong></span>
              </div>
              <input
                type="range"
                aria-label={lang === 'zh' ? '序列长度' : 'Sequence Length'}
                min={128}
                max={32768}
                step={128}
                value={cfg.seq_len}
                onChange={(e) => setCfg({ ...cfg, seq_len: Number(e.target.value) })}
                style={{ width: '100%', marginTop: 6, accentColor: 'var(--cta)' }}
              />
            </div>
          </div>
        </div>

        <div>
          <ArchDiagram config={cfg} accent="var(--blue)" lang={lang} />
          <p style={{ color: 'var(--muted)', fontSize: 12 }}>
            {lang === 'zh'
              ? '解析估算：用于比较结构，不等同于图谱中的后端成本审计或实测吞吐。逐元素算子与损失计算为近似值。'
              : 'Analytical estimates for structural comparison; distinct from backend cost audits and measured throughput. Elementwise operations and loss computation are approximate.'}
          </p>
          <div className="kv-grid" style={{ marginTop: 10 }}>
            <div className="kv-item">
              <span>{t(lang, 'paramsTotal')} / {t(lang, 'paramsActive')}</span>
              <strong>{fmtCount(estimate.paramsTotal)} · {fmtCount(estimate.paramsActive)}</strong>
            </div>
            <div className="kv-item">
              <span>{lang === 'zh' ? '等效稠密参数 / 有效深度' : 'Dense-Equiv / Eff Depth'}</span>
              <strong>{fmtCount(estimate.paramsDenseEquiv)} · L={estimate.effectiveDepth}</strong>
            </div>
            <div className="kv-item">
              <span>{t(lang, 'flopsPerTok')} (6N+Attn)</span>
              <strong>{fmtFlops(estimate.flopsPerToken)}</strong>
            </div>
            <div className="kv-item">
              <span>{t(lang, 'kvPerTok')} / {t(lang, 'fixedState')}</span>
              <strong>{fmtBytes(estimate.kvOrStateBytesPerToken)} · {fmtBytes(estimate.fixedStateBytes)}</strong>
            </div>
            <div className="kv-item">
              <span>{lang === 'zh' ? '解码访存流量 · 算术强度' : 'Decode Weight Traffic · AI'}</span>
              <strong>{fmtBytes(estimate.decodeWeightReadBytes)} · {fmtNum(estimate.decodeArithmeticIntensity, 1)} FLOP/B</strong>
            </div>
            <div className="kv-item">
              <span>{lang === 'zh' ? '权重+缓存占用 · 10²⁰ Token' : 'HBM Footprint · T3 10²⁰ Horizon'}</span>
              <strong>{fmtBytes(weightBytes + cacheAtSeq)} · ~{fmtTokens(t3TokenHorizon)} tok</strong>
            </div>
          </div>

          <LiveCompositionSimulator cfg={cfg} estimate={estimate} lang={lang} />
        </div>
      </div>
    </>
  );

  return embedded ? inner : <div className="card">{inner}</div>;
}
