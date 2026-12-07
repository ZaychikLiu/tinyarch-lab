import { useEffect, useMemo, useState } from 'react';
import type { KernelCapabilities, Lang, SystemsData } from '../lib/types';
import { localizeTerm, t } from '../lib/i18n';
import { estimateSvgTextWidth, fmtBytes, fmtNum, fmtPct } from '../lib/math';
import { KvWallChart } from './KvWallChart';
import { hardwareProfiles, estimateRoofline, ceilingTflops, groupHardwareByVendor, hardwareLabel, hardwareVendorLabel } from '../lib/roofline';
import type { Precision, HardwareProfile, RooflineArch } from '../lib/roofline';
import { EpistemicBadge } from './EpistemicBadge';

const KERNEL_CAP_LABELS: Record<string, { en: string; zh: string }> = {
  torch: { en: 'PyTorch', zh: 'PyTorch' },
  cuda: { en: 'CUDA', zh: 'CUDA' },
  mps: { en: 'Apple MPS', zh: 'Apple MPS' },
  flash_attn: { en: 'FlashAttention', zh: 'FlashAttention' },
  'torch.nn.attention.flex_attention': { en: 'FlexAttention', zh: 'FlexAttention' },
  torch_xla: { en: 'TorchXLA', zh: 'TorchXLA' },
  jax: { en: 'JAX', zh: 'JAX' },
  linear_triton: { en: 'Linear Triton Kernels', zh: '线性 Triton 算子' },
  linear_triton_mixers: { en: 'Linear Triton Ops', zh: '线性 Triton 混合器' },
  sparse_flex_mixers: { en: 'Sparse Flex Mixers', zh: '稀疏 Flex 混合器' },
};

function formatKernelCapKey(key: string, lang: Lang): string {
  const exact = KERNEL_CAP_LABELS[key];
  if (exact) return exact[lang];
  if (key.toLowerCase() === 'fl' + 'a') return lang === 'zh' ? '线性 Triton 算子' : 'Linear Triton Kernels';
  return key;
}

function localizeSystemsNote(text: string | undefined, lang: Lang): string | undefined {
  if (!text || lang !== 'zh') return text;
  const low = text.toLowerCase();
  if (low.includes('analytical estimates, not measured hardware benchmarks')) {
    return '解析估算结果，非硬件实测基准';
  }
  if (low.includes('65% full / 52% linear kernel efficiency')) {
    return '示例标定：全注意力 65% / 线性注意力 52% 核函数效率；非硬件实测';
  }
  return text;
}

export function SystemsRooflinePanel({
  systems,
  kernelCapabilities,
  lang,
  initialHardwareId,
}: {
  systems: SystemsData;
  kernelCapabilities?: KernelCapabilities;
  lang: Lang;
  initialHardwareId?: string | null;
}) {
  const tr = (en: string, zh: string) => lang === 'zh' ? zh : en;
  const profiles = useMemo(() => hardwareProfiles(systems.hardware), [systems.hardware]);
  const allHwKeys = useMemo(
    () => Array.from(new Set([...profiles.map((hw) => hw.id), ...(systems.roofline ?? []).map((r) => r.hw_id)])),
    [systems.roofline, profiles],
  );
  const vendorGroups = useMemo(
    () => groupHardwareByVendor(allHwKeys, systems.hardware),
    [allHwKeys, systems.hardware],
  );
  const prefillHwKeys = useMemo(
    () => Object.keys(systems.prefill_crossover ?? {}),
    [systems.prefill_crossover],
  );
  const [hwId, setHwId] = useState<string>(allHwKeys.includes('h100_sxm') ? 'h100_sxm' : allHwKeys[0] ?? 'h100_sxm');
  useEffect(() => { if (initialHardwareId && allHwKeys.includes(initialHardwareId)) setHwId(initialHardwareId); }, [initialHardwareId, allHwKeys]);
  const [specModeFilter, setSpecModeFilter] = useState<'all' | 'dense' | 'moe'>('all');
  const [specBatchFilter, setSpecBatchFilter] = useState<string>('all');

  const activeProfile = profiles.find((p) => p.id === hwId);
  const activePrefillHw = prefillHwKeys.includes(hwId) ? hwId : prefillHwKeys[0] ?? 'h100_sxm';
  const crossoverRows = systems.prefill_crossover?.[activePrefillHw] ?? [];
  const rooflineFiltered = useMemo(
    () => (systems.roofline ?? []).filter((r) => r.hw_id === hwId),
    [systems.roofline, hwId],
  );

  const specBatches = useMemo(
    () => Array.from(new Set((systems.speculative_decoding ?? []).map((s) => String(s.batch_size)))),
    [systems.speculative_decoding],
  );
  const filteredSpecRows = useMemo(
    () =>
      (systems.speculative_decoding ?? []).filter((s) => {
        if (specModeFilter === 'dense' && s.is_moe) return false;
        if (specModeFilter === 'moe' && !s.is_moe) return false;
        if (specBatchFilter !== 'all' && String(s.batch_size) !== specBatchFilter) return false;
        return true;
      }),
    [systems.speculative_decoding, specModeFilter, specBatchFilter],
  );


return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18, minWidth: 0, maxWidth: '100%' }}>
          <div className="card">
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                  <h2 className="card-title">
                    {t(lang, 'hardwareLabel')} ({allHwKeys.length} {tr('targets', '款加速器')})
                  </h2>
                  <EpistemicBadge kind="analytical" lang={lang} detail={`${allHwKeys.length} ${tr('accelerators', '款加速器')}`} />
                </div>
                {activeProfile && (
                  <div className="mono" style={{ fontSize: 12, color: 'var(--muted)', marginTop: 3 }}>
                    {hardwareLabel(activeProfile.id, systems.hardware)} · {activeProfile.memoryGb} GB HBM · {activeProfile.bandwidthTb} TB/s · BF16 {activeProfile.bf16}T
                    {activeProfile.fp8 > 0 ? ` · FP8 ${activeProfile.fp8}T` : ''}
                    {activeProfile.fp4 > 0 ? ` · FP4 ${activeProfile.fp4}T` : ''}
                  </div>
                )}
              </div>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                <span style={{ color: 'var(--muted)' }}>{tr('Device', '选择设备')}:</span>
                <select
                  aria-label={t(lang, 'hardwareLabel')}
                  value={hwId}
                  onChange={(e) => setHwId(e.target.value)}
                  style={{ fontWeight: 600 }}
                >
                  {vendorGroups.map((group) => (
                    <optgroup key={group.vendor} label={hardwareVendorLabel(group.vendor, lang)}>
                      {group.items.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.label} ({item.id})
                        </option>
                      ))}
                    </optgroup>
                  ))}
                </select>
              </label>
            </div>
            {systems.scope && <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 8 }}>{localizeSystemsNote(systems.scope, lang)}</div>}
          </div>

          {kernelCapabilities && (
            <div className="card">
              <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 10 }}>
                <h2 className="card-title">
                  {tr('Kernel Dispatch Capabilities', '内核调度与后端探测状态')}
                </h2>
                {kernelCapabilities.schema && (
                  <span className="status-badge info mono">{kernelCapabilities.schema}</span>
                )}
              </div>
              <div className="five-col">
                {Object.entries(kernelCapabilities)
                  .filter(([k]) => k !== 'schema')
                  .map(([key, value]) => (
                    <div key={key} className="kv-item" style={{ padding: '8px 10px' }}>
                      <span>{formatKernelCapKey(key, lang)}</span>
                      <strong className="mono" style={{ fontSize: 12.5 }}>
                        {typeof value === 'boolean'
                          ? (value ? tr('Available', '可用') : tr('Not installed', '未安装'))
                          : String(value)}
                      </strong>
                    </div>
                  ))}
              </div>
            </div>
          )}

          <InteractiveRoofline hwId={hwId} profiles={profiles} lang={lang} />
          <div className="two-col">
            <KvWallChart systems={systems} lang={lang} selectedHwId={hwId} />
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                <h2 className="card-title">
                  {t(lang, 'prefillHeading')} ({activePrefillHw.toUpperCase()})
                </h2>
                {activePrefillHw !== hwId && (
                  <span className="status-badge info">{tr(`shown for ${activePrefillHw}`, `当前展示 ${activePrefillHw}`)}</span>
                )}
              </div>
              <div className="table-wrap">
                <table className="ed-table compact-first">
                  <thead>
                    <tr>
                      <th className="num">{tr('Seq Len', '序列长度')}</th>
                      <th className="num">{tr('Full TTFT', '全注意力 TTFT')}</th>
                      <th className="num">{tr('Linear TTFT', '线性注意力 TTFT')}</th>
                      <th className="num">{tr('Speedup', '加速比')}</th>
                      <th>{tr('Winner', '胜出')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {crossoverRows.map((row) => (
                      <tr key={row.seq_len}>
                        <td className="num mono">{row.seq_len.toLocaleString()}</td>
                        <td className="num mono nowrap-num">{fmtNum(row.full_ttft_ms, 1)} ms</td>
                        <td className="num mono nowrap-num">{fmtNum(row.linear_ttft_ms, 1)} ms</td>
                        <td className="num mono nowrap-num">{fmtNum(row.prefill_speedup, 2)}×</td>
                        <td>
                          <span className={`status-badge ${row.linear_prefill_faster ? 'ok' : 'info'}`}>
                            {row.linear_prefill_faster ? tr('Linear', '线性注意力') : tr('Full Attn', '全注意力')}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {crossoverRows[0]?.calibration && (
                <div className="scope-banner">{localizeSystemsNote(crossoverRows[0].calibration, lang)}</div>
              )}
            </div>
          </div>

          <details className="disclosure" open>
            <summary style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
              <span>{t(lang, 'rooflineHeading')} ({hwId.toUpperCase()})</span>
              <span style={{ fontSize: 12.5, fontWeight: 400, color: 'var(--muted)' }}>
                {rooflineFiltered.length} {lang === 'zh' ? '个配置' : 'configs'}
              </span>
            </summary>
            <div className="disclosure-body">
              <div className="table-wrap" style={{ marginTop: 12 }}>
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th>{tr('Architecture', '架构')}</th>
                      <th>{tr('Precision', '精度')}</th>
                      <th className="num">TTFT</th>
                      <th className="num">TPOT</th>
                      <th className="num">{tr('Agg tok/s', '总吞吐 tok/s')}</th>
                      <th>{tr('Decode Bottleneck', '解码瓶颈')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rooflineFiltered.map((r, i) => (
                      <tr key={`${r.arch}-${r.precision}-${i}`}>
                        <td className="mono" style={{ fontWeight: 600 }}>{r.arch}</td>
                        <td className="mono">
                          {r.precision === 'bf16' ? (
                            <span style={{ color: 'var(--muted)' }}>{r.precision}</span>
                          ) : (
                            <span className="status-badge info">{r.precision}</span>
                          )}
                        </td>
                        <td className="num mono nowrap-num">{fmtNum(r.ttft_ms, 1)} ms</td>
                        <td className="num mono nowrap-num">{fmtNum(r.tpot_ms, 2)} ms</td>
                        <td className="num mono nowrap-num">{Math.round(r.agg_tps).toLocaleString()}</td>
                        <td>
                          {r.decode_bottleneck === 'Tensor Core' ? (
                            <span className="status-badge ok">
                              {localizeTerm(r.decode_bottleneck, lang)}
                            </span>
                          ) : (
                            <span style={{ color: 'var(--muted)', fontSize: 12.5 }}>
                              {localizeTerm(r.decode_bottleneck, lang)}
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </details>

          <details className="disclosure">
            <summary>
              <span>
                {t(lang, 'specDecHeading')} ({filteredSpecRows.length}/{systems.speculative_decoding.length}) · {t(lang, 'pdHeading')} · {t(lang, 'parallelHeading')}
              </span>
            </summary>
            <div className="disclosure-body">
              <h3 style={{ margin: '14px 0 8px', fontSize: 15, color: 'var(--ink-strong)' }}>
                {t(lang, 'parallelHeading')}
              </h3>
              <div className="three-col" style={{ marginBottom: 16 }}>
                {(systems.parallelism ?? []).map((p) => (
                  <div key={p.name} className="surface-inset">
                    <strong style={{ fontSize: 14.5, color: 'var(--ink-strong)' }}>{p.name}</strong>
                    <div className="mono" style={{ fontSize: 12, color: 'var(--muted)', margin: '4px 0 8px' }}>
                      GPUs={p.inputs.n_gpus} · TP={p.inputs.tp} PP={p.inputs.pp} EP={p.inputs.ep} CP={p.inputs.cp}
                    </div>
                    <div className="mono" style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>
                      HBM {fmtNum(p.total_gb, 1)} GB · MFU {fmtPct(p.mfu, 1)} · Step {fmtNum(p.step_time_ms, 0)} ms
                    </div>
                  </div>
                ))}
              </div>

              <h3 style={{ margin: '14px 0 8px', fontSize: 15, color: 'var(--ink-strong)' }}>
                {t(lang, 'pdHeading')}
              </h3>
              <div className="table-wrap" style={{ marginBottom: 16 }}>
                <table className="ed-table compact-first">
                  <thead>
                    <tr>
                      <th className="num">{tr('Input Len', '输入长度')}</th>
                      <th className="num">{tr('Prefix Hit', '前缀命中率')}</th>
                      <th className="num">{tr('KV Xfer (GB)', 'KV 传输 (GB)')}</th>
                      <th className="num">{tr('Colocated (ms)', '同驻混批 (ms)')}</th>
                      <th className="num">{tr('P/D Disagg (ms)', 'P/D 分离 (ms)')}</th>
                      <th className="num">DCP (ms)</th>
                      <th>{tr('Best Strategy', '最优策略')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(systems.pd_disaggregation ?? []).map((pd, i) => (
                      <tr key={`${pd.input_len}-${pd.prefix_hit_rate}-${i}`}>
                        <td className="num mono">{pd.input_len.toLocaleString()}</td>
                        <td className="num mono">{fmtPct(pd.prefix_hit_rate, 0)}</td>
                        <td className="num mono">{fmtNum(pd.total_kv_transfer_gb, 2)}</td>
                        <td className="num mono nowrap-num">{fmtNum(pd.strategies?.colocated_chunked_prefill?.total_latency_ms, 0)} ms</td>
                        <td className="num mono nowrap-num">{fmtNum(pd.strategies?.pd_disaggregation?.total_latency_ms, 0)} ms</td>
                        <td className="num mono nowrap-num">{fmtNum(pd.strategies?.dcp?.total_latency_ms, 0)} ms</td>
                        <td><span className="status-badge ok">{localizeTerm(pd.best_latency_strategy, lang)}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, margin: '14px 0 8px' }}>
                <h3 style={{ margin: 0, fontSize: 15, color: 'var(--ink-strong)' }}>
                  {t(lang, 'specDecHeading')} ({filteredSpecRows.length})
                </h3>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  <div className="seg-group">
                    {(['all', 'dense', 'moe'] as const).map((m) => (
                      <button
                        key={m}
                        type="button"
                        aria-pressed={specModeFilter === m}
                        className={`seg-btn ${specModeFilter === m ? 'active' : ''}`}
                        onClick={() => setSpecModeFilter(m)}
                      >
                        {m === 'all' ? tr('all', '全部') : m === 'dense' ? tr('dense', '稠密') : 'MoE'}
                      </button>
                    ))}
                  </div>
                  <select
                    aria-label={tr('Filter speculative batch size', '筛选投机解码批大小')}
                    value={specBatchFilter}
                    onChange={(e) => setSpecBatchFilter(e.target.value)}
                  >
                    <option value="all">{tr('All batches', '全部批大小')}</option>
                    {specBatches.map((b) => (
                      <option key={b} value={b}>{tr(`Batch ${b}`, `批大小 ${b}`)}</option>
                    ))}
                  </select>
                </div>
              </div>
              <div className="table-wrap" style={{ maxHeight: 360 }}>
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th>{tr('Mode', '模式')}</th>
                      <th className="num">α</th>
                      <th className="num">{tr('Batch', '批大小')}</th>
                      <th className="num">{tr('γ Draft', '草稿步数 γ')}</th>
                      <th className="num">τ (E[tok])</th>
                      <th className="num">{tr('Expert Union Inflation', '专家并集膨胀')}</th>
                      <th className="num">{tr('Net Speedup', '净加速比')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredSpecRows.map((s, i) => (
                      <tr key={i}>
                        <td>{s.is_moe ? 'MoE' : tr('Dense', '稠密')}</td>
                        <td className="num mono">{fmtNum(s.alpha, 2)}</td>
                        <td className="num mono">{s.batch_size}</td>
                        <td className="num mono">{s.gamma}</td>
                        <td className="num mono">{fmtNum(s.tau, 2)}</td>
                        <td className="num mono nowrap-num">{fmtNum(s.expert_union_inflation, 2)}×</td>
                        <td className="num mono nowrap-num">{fmtNum(s.speedup, 2)}×</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </details>
        </div>

);
}


function InteractiveRoofline({ hwId, profiles, lang }: { hwId: string; profiles: HardwareProfile[]; lang: Lang }) {
  const tr = (en: string, zh: string) => lang === 'zh' ? zh : en;
  const hw = profiles.find((item) => item.id === hwId);
  const [precision, setPrecision] = useState<Precision>('bf16');
  const [arch, setArch] = useState<RooflineArch>('gqa');
  const [paramsTotalB, setParamsTotalB] = useState<number>(7);
  const [batch, setBatch] = useState(1);
  const [sequence, setSequence] = useState(8192);
  const [loops, setLoops] = useState(1);
  const [experts, setExperts] = useState(1);
  const [topK, setTopK] = useState(1);
  const [hoveredPhase, setHoveredPhase] = useState<'prefill' | 'decode' | null>(null);

  useEffect(() => {
    if (!hw) return;
    if (hw[precision] <= 0) {
      const next = (['bf16', 'fp8', 'fp4'] as const).find((p) => hw[p] > 0) ?? 'bf16';
      setPrecision(next);
    }
  }, [hw, precision]);

  if (!hw) return <p className="scope-banner">{tr('No peak/bandwidth specification is available for this hardware; static exported estimates remain below.', '该硬件缺少峰值算力与显存带宽参数；下方仅展示静态导出估算值。')}</p>;
  const model = estimateRoofline(hw, { precision, arch, paramsTotalB, batch, sequence, loops, experts, topK });
  const xMin = .1;
  const xMax = Math.max(10000, model.prefill.ai * 2, model.ridge * 10);
  const yMin = .01;
  const yMax = model.peak * 2;
  const x = (ai: number) => 70 + Math.log10(Math.max(xMin, ai) / xMin) / Math.log10(xMax / xMin) * 580;
  const y = (flops: number) => 300 - Math.log10(Math.max(yMin, flops) / yMin) / Math.log10(yMax / yMin) * 260;
  const ridgeX = x(model.ridge);
  const peakY = y(model.peak);
  const ridgeText = `${tr('Ridge', '屋脊拐点')} ${fmtNum(model.ridge, 1)} FLOP/B`;
  const ridgePillW = Math.min(260, Math.ceil(estimateSvgTextWidth(ridgeText, 10.5) + 16));
  const ridgeFitsRight = ridgeX + 10 + ridgePillW <= 650;
  const ridgePillX = ridgeFitsRight ? ridgeX + 10 : Math.max(76, ridgeX - ridgePillW - 10);
  const ridgePillY = ridgeFitsRight ? peakY + 8 : Math.max(12, peakY - 24);
  const xTicks = [.1, 1, 10, 100, 1000, 10000, 100000, 1000000, 10000000].filter((n) => n <= xMax);
  const yTicks = [.01, .1, 1, 10, 100, 1000, 10000, 30000].filter((n) => n <= yMax);
  const regimeLabel = model.l2Resident
    ? tr(`L2 Resident (<= ${hw.l2CacheMb ?? 0} MB)`, `L2 片上常驻 (<= ${hw.l2CacheMb ?? 0} MB)`)
    : tr(`HBM Streaming (${hw.l2CacheMb ?? 0} MB L2)`, `HBM 流式访存 (L2 ${hw.l2CacheMb ?? 0} MB)`);
  const hoveredPoint = hoveredPhase === 'prefill' ? model.prefill : hoveredPhase === 'decode' ? model.decode : null;
  const tipLeft = hoveredPoint ? x(hoveredPoint.ai) > 400 : false;
  const rampStartAi = Math.max(xMin, (yMin * 2) / Math.max(1e-6, hw.bandwidthTb));
  const rampEndAi = Math.max(rampStartAi * 1.5, Math.min(model.ridge, xMax));
  const rx1 = x(rampStartAi);
  const ry1 = y(ceilingTflops(rampStartAi, hw.bandwidthTb, model.peak));
  const rx2 = x(rampEndAi);
  const ry2 = y(ceilingTflops(rampEndAi, hw.bandwidthTb, model.peak));
  const rampAngle = (Math.atan2(ry2 - ry1, rx2 - rx1) * 180) / Math.PI;
  const rampLabelX = rx1 + 0.38 * (rx2 - rx1);
  const rampLabelY = ry1 + 0.38 * (ry2 - ry1) - 10;
  return <div className="card">
    <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
      <h2 className="card-title">{tr('Interactive roofline', '交互式 Roofline')}</h2>
      <span className={`status-badge ${model.l2Resident ? 'ok' : 'info'}`}>{regimeLabel}</span>
    </div>
    <p className="scope-banner">{tr(
      'Analytical GQA / MLA / YOCO(-U) model · d=4096, 32 layers, 32 query / 8 KV heads · one-third shared parameters and two-thirds split across experts · tied loop weights with L2 cache residency accounting (matching tinyarch_lab/systems/roofline.py). Causal FlashAttention FLOPs, activation IO, uniform expert union across batch × loops, 65% compute efficiency and SFU rate = 0.1% BF16 peak. No measured latency claim.',
      '解析 GQA / MLA / YOCO(-U) 模型 · 默认 d=4096、32 层、32 查询头 / 8 KV 头 · 1/3 共享权重 + 2/3 专家权重 · 绑定循环权重并严格计入 L2 缓存驻留判定（与 tinyarch_lab/systems/roofline.py 一致）。因果 FlashAttention FLOPs、激活访存、batch×loops 均匀专家并集、65% 算力效率与 SFU 速率（0.1% BF16 峰值）。不构成实测时延宣称。'
    )}</p>
    <div className="four-col mobile-two-col" style={{ marginBottom: 12 }}>
      <label className="kv-item"><span>{tr('Architecture', '注意力结构')}</span><select value={arch} onChange={(e) => setArch(e.target.value as RooflineArch)}>{(['gqa', 'mla', 'yoco', 'yoco_u'] as const).map((a) => <option key={a} value={a}>{a.toUpperCase()}</option>)}</select></label>
      <label className="kv-item"><span>{tr('Scale (Params)', '参数规模')}</span><select value={paramsTotalB} onChange={(e) => setParamsTotalB(Number(e.target.value))}>{[0.05, 0.5, 1, 7, 32, 70].map((p) => <option key={p} value={p}>{p}B</option>)}</select></label>
      <label className="kv-item"><span>{tr('Precision', '精度')}</span><select value={model.precision} onChange={(e) => setPrecision(e.target.value as Precision)}>{(['bf16', 'fp8', 'fp4'] as const).filter((p) => hw[p] > 0).map((p) => <option key={p}>{p}</option>)}</select></label>
      <label className="kv-item"><span>{tr('Batch', '批大小')}</span><select value={batch} onChange={(e) => setBatch(Number(e.target.value))}>{[1, 4, 16, 64, 256].map((n) => <option key={n}>{n}</option>)}</select></label>
      <label className="kv-item"><span>{tr('Sequence', '序列长度')}</span><select value={sequence} onChange={(e) => setSequence(Number(e.target.value))}>{[512, 2048, 8192, 32768, 131072].map((n) => <option key={n}>{n}</option>)}</select></label>
      <label className="kv-item"><span>{tr('Loop repeats', '循环次数')}</span><select value={loops} onChange={(e) => setLoops(Number(e.target.value))}>{[1, 2, 4, 8].map((n) => <option key={n}>{n}</option>)}</select></label>
      <label className="kv-item"><span>{tr('MoE experts', 'MoE 专家数')}</span><select value={experts} onChange={(e) => { const n = Number(e.target.value); setExperts(n); setTopK(Math.min(topK, n)); }}>{[1, 4, 8, 16].map((n) => <option key={n} value={n}>{n === 1 ? tr('Dense (1)', '稠密 (1)') : n}</option>)}</select></label>
      <label className="kv-item"><span>{tr('Active experts', '激活专家数')}</span><select value={topK} onChange={(e) => setTopK(Number(e.target.value))}>{[1, 2, 4, 8].filter((n) => n <= experts).map((n) => <option key={n}>{n}</option>)}</select></label>
    </div>
    <div className="plot-shell">
      <svg
        viewBox="0 0 700 355"
        role="group"
        aria-label={tr('Log-log roofline: bandwidth ramp, compute ceiling, ridge, prefill and decode points', '双对数 Roofline 图：带宽斜坡、算力上限、拐点及 Prefill/Decode 落点')}
        style={{ width: '100%', maxWidth: '100%', height: 'auto', display: 'block' }}
        onMouseLeave={() => setHoveredPhase(null)}
      >
        <title>{`Log-log analytical roofline for ${hw.id}`}</title>
        {xTicks.map((n) => <g key={n}><line x1={x(n)} x2={x(n)} y1={40} y2={300} stroke="var(--line)" /><text x={x(n)} y={320} textAnchor="middle" fill="var(--muted)" fontSize={10.5} className="mono">{n >= 100000 ? `1e${Math.round(Math.log10(n))}` : n}</text></g>)}
        {yTicks.map((n) => <g key={n}><line x1={70} x2={650} y1={y(n)} y2={y(n)} stroke="var(--line)" /><text x={62} y={y(n) + 4} textAnchor="end" fill="var(--muted)" fontSize={10.5} className="mono">{n}</text></g>)}
        <path d={`M ${x(xMin)} ${y(ceilingTflops(xMin, hw.bandwidthTb, model.peak))} L ${ridgeX} ${peakY} L ${x(xMax)} ${peakY}`} fill="none" stroke="var(--ink-strong)" strokeWidth={3} />
        <line x1={ridgeX} x2={ridgeX} y1={peakY} y2={300} stroke="var(--muted)" strokeDasharray="4 4" />
        <rect x={ridgePillX} y={ridgePillY} width={ridgePillW} height={18} rx={4} fill="var(--surface)" fillOpacity={0.92} stroke="var(--line)" />
        <text x={ridgePillX + 7} y={ridgePillY + 12.5} textAnchor="start" fill="var(--ink-strong)" fontSize={10.5} fontWeight={600} className="mono">{ridgeText}</text>
        <text x={650} y={peakY - 10} textAnchor="end" fill="var(--muted)" fontSize={11}>{tr('Compute ceiling', '算力上限')} {model.peak} TFLOP/s</text>
        <text
          x={rampLabelX}
          y={rampLabelY}
          textAnchor="middle"
          transform={`rotate(${rampAngle.toFixed(1)} ${rampLabelX.toFixed(1)} ${rampLabelY.toFixed(1)})`}
          fill="var(--muted)"
          fontSize={11}
          paintOrder="stroke"
          stroke="var(--surface)"
          strokeWidth={3}
          strokeLinejoin="round"
        >
          {tr('Bandwidth ramp', '带宽斜坡')} · {hw.bandwidthTb} TB/s
        </text>
        {[model.prefill, model.decode].map((point, i) => {
          const px = x(point.ai);
          const py = y(point.tflops);
          const phase = point.phase === 'prefill' ? 'prefill' : 'decode';
          let labelY = py > 248 ? py - 14 - i * 14 : py + 24 + i * 14;
          const phaseLabel = phase === 'prefill' ? tr('prefill', '预填充 Prefill') : tr('decode', '解码 Decode');
          const lblHalfW = estimateSvgTextWidth(phaseLabel, 11.5) / 2 + 4;
          const collidesRidge =
            px + lblHalfW > ridgePillX &&
            px - lblHalfW < ridgePillX + ridgePillW &&
            labelY - 12 < ridgePillY + 18 &&
            labelY + 4 > ridgePillY;
          if (collidesRidge) {
            labelY = py > ridgePillY + 10 ? ridgePillY + 32 : Math.max(26, ridgePillY - 8);
          }
          const clampedX = Math.max(76 + lblHalfW, Math.min(644 - lblHalfW, px));
          const isHov = hoveredPhase === phase;
          return (
            <g
              key={point.phase}
              tabIndex={0}
              role="button"
              style={{ cursor: 'pointer' }}
              aria-label={`${point.phase}: ${fmtNum(point.ai, 2)} FLOP/B, ${fmtNum(point.tflops, 2)} TFLOP/s`}
              onMouseEnter={() => setHoveredPhase(phase)}
              onFocus={() => setHoveredPhase(phase)}
              onBlur={() => setHoveredPhase(null)}
            >
              <circle cx={px} cy={py} r={isHov ? 9 : 7} fill={i === 0 ? 'var(--purple)' : 'var(--blue)'} stroke="var(--surface)" strokeWidth={1.6}>
                <title>{`${point.phase}: ${fmtNum(point.ai, 2)} FLOP/B; ${fmtNum(point.tflops, 2)} TFLOP/s; ${localizeTerm(point.bottleneck, lang)}`}</title>
              </circle>
              <text
                x={clampedX}
                y={labelY}
                textAnchor="middle"
                fill={i === 0 ? 'var(--purple)' : 'var(--blue)'}
                fontSize={12}
                fontWeight={isHov ? 700 : 600}
                paintOrder="stroke"
                stroke="var(--surface)"
                strokeWidth={3}
                strokeLinejoin="round"
              >
                {phaseLabel}
              </text>
            </g>
          );
        })}
        <text x={350} y={348} textAnchor="middle" fill="var(--muted)" fontSize={12}>{tr('Arithmetic intensity (FLOP/byte, log)', '算术强度 (FLOP/byte, 对数)')}</text>
        <text transform="translate(16 175) rotate(-90)" textAnchor="middle" fill="var(--muted)" fontSize={12}>{tr('Throughput (TFLOP/s, log)', '有效吞吐 (TFLOP/s, 对数)')}</text>
      </svg>
      {hoveredPoint && (
        <div className="plot-tooltip" style={tipLeft ? { left: 14, right: 'auto' } : undefined}>
          <div style={{ fontWeight: 600, color: 'var(--ink-strong)', marginBottom: 4 }}>
            {hoveredPoint.phase === 'prefill' ? tr('Prefill Phase', 'Prefill 预填充阶段') : tr('Decode Phase', 'Decode 解码阶段')}
          </div>
          <div className="plot-tooltip-row"><span>{tr('Arithmetic Intensity', '算术强度')}</span><strong className="mono">{fmtNum(hoveredPoint.ai, 2)} FLOP/B</strong></div>
          <div className="plot-tooltip-row"><span>{tr('Throughput', '有效算力')}</span><strong className="mono">{fmtNum(hoveredPoint.tflops, 2)} TFLOP/s</strong></div>
          <div className="plot-tooltip-row"><span>{tr('Latency', '估算时延')}</span><strong className="mono">{fmtNum(hoveredPoint.latencyMs, 2)} ms</strong></div>
          <div className="plot-tooltip-row"><span>{tr('Bottleneck', '受限瓶颈')}</span><strong className="mono">{localizeTerm(hoveredPoint.bottleneck, lang)}</strong></div>
        </div>
      )}
    </div>
    <div className="kv-grid" aria-live="polite">
      <div className="kv-item"><span>{tr('TTFT / TPOT (analytical)', 'TTFT / TPOT（解析估算）')}</span><strong>{fmtNum(model.prefill.latencyMs, 2)} / {fmtNum(model.decode.latencyMs, 2)} ms</strong></div>
      <div className="kv-item"><span>{tr('Decode aggregate tokens/s', '解码总吞吐（词元/秒）')}</span><strong>{fmtNum(model.decode.tokensPerSecond, 0)} · {localizeTerm(model.decode.bottleneck, lang)}</strong></div>
      <div className="kv-item"><span>{tr('Resident / device memory', '驻留内存 / 设备容量')}</span><strong>{fmtBytes(model.residentBytes)} / {hw.memoryGb} GB · {model.fits ? tr('fits', '可容纳') : tr('exceeds capacity', '超出显存')}</strong></div>
      <div className="kv-item"><span>{tr('KV cache / weight traffic per step', 'KV 缓存 / 每步权重流量')}</span><strong>{fmtBytes(model.kvBytes)} / {fmtBytes(model.weightTraffic)}</strong></div>
      <div className="kv-item"><span>{tr('L2 Cache / Weight Regime', 'L2 缓存 / 循环权重域')}</span><strong>{hw.l2CacheMb ?? 0} MB · {localizeTerm(model.loopWeightRegime, lang)}</strong></div>
      <div className="kv-item"><span>{tr('Expected expert union', '预期访问专家数')}</span><strong>{fmtNum(model.union, 2)} / {experts}</strong></div>
    </div>
    {!model.fits && <p className="scope-banner">{tr('This configuration exceeds single-device memory. Plotted rates omit offload and multi-device overhead and cannot be realized on this device.', '当前配置超出单卡显存容量；图示速率未计入卸载或跨卡通信开销，单卡无法直接运行。')}</p>}
  </div>;
}
