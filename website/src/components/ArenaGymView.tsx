import React, { useMemo, useState } from 'react';
import { docsUrl } from '../lib/routes';
import type { ArenaCard, ArenaTrajectory, Lang, VerticalTracks } from '../lib/types';
import { t, localizeTerm } from '../lib/i18n';
import { fmtCount, fmtFlops, fmtNum, fmtPct } from '../lib/math';

interface ArenaGymViewProps {
  cards: ArenaCard[];
  trajectories?: ArenaTrajectory[];
  verticalTracks: VerticalTracks;
  lang: Lang;
  embedded?: boolean;
  onSelectCard: (card: ArenaCard) => void;
  onOpenDrawer: (presetName: string) => void;
}

const GYM_TOOLS = [
  {
    name: 'describe_space',
    summaryEn: 'Inspect active protocol hash, execution profiles (CPU / GPU / Cloud TPU), workflow order, and idempotency rules.',
    summaryZh: '查看当前协议指纹、执行档位（CPU / GPU / Cloud TPU）、标准实验流程与幂等要求。',
    sample: '{"name":"describe_space","arguments":{}}',
  },
  {
    name: 'get_resources',
    summaryEn: 'Inspect sandbox isolation capabilities (Docker / bwrap / rlimit), concurrency slots, and GPU/TPU manifests.',
    summaryZh: '读取当前环境沙箱隔离能力、并发执行槽位与 GPU/TPU 资源清单。',
    sample: '{"name":"get_resources","arguments":{}}',
  },
  {
    name: 'read_reference',
    summaryEn: 'Read whitelisted task instructions, protocol details, or built-in preset default configs.',
    summaryZh: '读取受白名单保护的任务指令、协议详情或内置架构默认配置。',
    sample: '{"name":"read_reference","arguments":{"topic":"instruction"}}',
  },
  {
    name: 'list_methods',
    summaryEn: 'Enumerate canonical presets + discovered external TINYARCH_LAB_METHOD_PATHS plugins without importing plugin code.',
    summaryZh: '列出全部规范预设与外部 TINYARCH_LAB_METHOD_PATHS 插件，且发现阶段不执行任何插件代码。',
    sample: '{"name":"list_methods","arguments":{}}',
  },
  {
    name: 'audit_candidate',
    summaryEn: 'Verify unknown_ops == {}, causal suffix invariance (tol <= 1e-5), gradient finiteness, and exact FLOPs/tok.',
    summaryZh: '审计 unknown_ops == {}、因果后缀无关性（<= 1e-5）、梯度有限性与精确每 token FLOPs。',
    sample: '{"name":"audit_candidate","arguments":{"preset":"attnres_canon_abcd"}}',
  },
  {
    name: 'calibrate_candidate',
    summaryEn: 'Adjust width / d_ff to match the protocol anchor within 1% preflight FLOPs error across supported optimizers.',
    summaryZh: '在支持的优化器核算下校准模型宽度/d_ff，使预检 FLOPs 偏差控制在 1% 以内。',
    sample: '{"name":"calibrate_candidate","arguments":{"preset":"kda"}}',
  },
  {
    name: 'quote_experiment',
    summaryEn: 'Calibrate candidate against dense_gqa and quote integer FLOPs for a target step without spending BudgetLedger.',
    summaryZh: '按指定执行档位与步数校准候选架构并计算精确整数 FLOPs 报价，不预先扣减预算。',
    sample: '{"name":"quote_experiment","arguments":{"preset":"gdn","profile":"tpu_xla_host","target_step":200}}',
  },
  {
    name: 'run_experiment',
    summaryEn: 'Idempotently reserve FLOPs, run sandboxed CPU or GPU/TPU trial (sync or async), score held-out dev_bpb, and sign receipt.',
    summaryZh: '以幂等键预留 FLOPs 并运行沙箱或真机（GPU/TPU）训练，评估开发集 BPB 并生成签名收据。',
    sample: '{"name":"run_experiment","arguments":{"idempotency_key":"round-3-gdn","preset":"gdn","profile":"tpu_xla_host","target_step":200,"hypothesis":"Test Gated DeltaNet at matched FLOPs"}}',
  },
  {
    name: 'get_job',
    summaryEn: 'Poll status (queued / running / completed / failed / cancelled), step progress, and FLOPs reservation for an Arena job.',
    summaryZh: '查询异步或已结束实验任务的运行状态、步数进度与算力预留情况。',
    sample: '{"name":"get_job","arguments":{"job_id":"job-a1b2c3d4"}}',
  },
  {
    name: 'get_result',
    summaryEn: 'Fetch finished metrics (dev_bpb, val_loss, tok/s, achieved_mfu) and HMAC-SHA256 evidence bundle for a completed job.',
    summaryZh: '获取已完成任务的开发集指标（dev_bpb、val_loss、吞吐、MFU）与签名证据载荷。',
    sample: '{"name":"get_result","arguments":{"job_id":"job-a1b2c3d4"}}',
  },
  {
    name: 'cancel_job',
    summaryEn: 'Terminate an active queued/running job subprocess cleanly and conservatively settle its FLOPs reservation.',
    summaryZh: '安全终止正在排队的或运行中的实验子进程并按保守原则结算算力预算。',
    sample: '{"name":"cancel_job","arguments":{"job_id":"job-a1b2c3d4"}}',
  },
  {
    name: 'finalize',
    summaryEn: 'Freeze winner_job_id, baseline anchors, noise-floor stats, and L0–L3 disclosure into a signed submission + trajectory replay.',
    summaryZh: '冻结优胜任务、基线锚点、噪声统计与 L0–L3 披露信息，生成可验签提交包与轨迹回放。',
    sample: '{"name":"finalize","arguments":{"winner_job_id":"job-a1b2c3d4","human_involvement":"L1","llms":["Autonomous Explorer"]}}',
  },
  {
    name: 'get_submission',
    summaryEn: 'Retrieve the finalized Arena submission card, trajectory JSON, and signed bundle.',
    summaryZh: '读取已定稿的竞技场提交卡、完整搜索轨迹 JSON 与签名打包文件。',
    sample: '{"name":"get_submission","arguments":{}}',
  },
  {
    name: 'submit_candidate_run',
    summaryEn: 'Legacy direct 1–8 step bounded AdamW CPU sandbox submission with immediate BudgetLedger settlement.',
    summaryZh: '兼容旧版直接提交：在隔离沙箱内执行 1–8 步有界训练并即时结算 BudgetLedger。',
    sample: '{"name":"submit_candidate_run","arguments":{"preset":"dense_gqa","steps":2}}',
  },
  {
    name: 'get_budget',
    summaryEn: 'Inspect remaining compute FLOPs and run slots reserved in BudgetLedger.',
    summaryZh: '查询当前 BudgetLedger 剩余可用算力 FLOPs 与最大运行次数配额。',
    sample: '{"name":"get_budget","arguments":{}}',
  },
  {
    name: 'list_runs',
    summaryEn: 'List recorded candidate runs from the SQLite campaign ledger with optional status filter.',
    summaryZh: '从 SQLite 实验账本查询已记录候选运行列表，支持按状态与数量筛选。',
    sample: '{"name":"list_runs","arguments":{"status":"completed","limit":10}}',
  },
  {
    name: 'compare_against_noise_floor',
    summaryEn: 'Test whether candidate scores clear the baseline run noise floor at a configured z-threshold.',
    summaryZh: '按给定 z 阈值检验候选分数是否显著高于（或低于）基线噪声基底。',
    sample: '{"name":"compare_against_noise_floor","arguments":{"candidate_scores":[1.81],"baseline_scores":[1.92,1.93],"z_threshold":2.0}}',
  },
  {
    name: 'verify_evidence',
    summaryEn: 'Cryptographically verify tinyarch-lab-gym-evidence-v1 or arena-submission-v1 HMAC-SHA256 signatures.',
    summaryZh: '密码学校验 tinyarch-lab-gym-evidence-v1 或提交包的 HMAC-SHA256 签名。',
    sample: '{"name":"verify_evidence","arguments":{"signed_bundle":{"schema":"tinyarch-lab-gym-evidence-v1"}}}',
  },
] as const;

const AGENT_QUICKSTARTS = [
  {
    id: 'reference',
    labelEn: 'Local Trial (No API Key)',
    labelZh: '本地零密钥冒烟',
    cmd: 'python3 -m tinyarch_lab gym-trial --config tinyarch_lab/gym/examples/openai_compatible.toml --agent-cmd "python3 tinyarch_lab/gym/examples/run_reference_agent.py"',
  },
  {
    id: 'claude',
    labelEn: 'Claude Code / MCP',
    labelZh: 'Claude Code / MCP',
    cmd: 'python3 -m tinyarch_lab gym-serve --transport stdio --profile micro_synthetic\n# or point ~/.claude.json at tinyarch_lab/gym/examples/mcp_config.json',
  },
  {
    id: 'codex',
    labelEn: 'Codex CLI',
    labelZh: 'Codex CLI',
    cmd: 'python3 -m tinyarch_lab gym-trial --config tinyarch_lab/gym/examples/codex_cli.toml',
  },
  {
    id: 'tpu',
    labelEn: 'Cloud TPU / GPU Host',
    labelZh: 'Cloud TPU / GPU 真机',
    cmd: 'python3 -m tinyarch_lab gym-serve --transport http --profile tpu_xla_host --resources tinyarch_lab/gym/examples/resources.tpu.json --data-dir /path/to/shards',
  },
] as const;

const PRINCIPLES = [
  ['01', 'One training contract', '一视同仁的训练契约', 'Identical dataset revision, tokenizer, seed, and ±1%/±2% compute admission for humans and agents.', '人类研究者与 Coding Agent 共用同一数据版本、词表、种子与 ±1%/±2% 算力准入红线。'],
  ['02', 'Free search, disclosed', '自由探索，完整披露', 'Any search budget and LLM tooling allowed on training/dev splits, fully disclosed on the entry card.', '允许使用任意搜索工具与大模型迭代架构，但必须在披露卡中完整说明过程与信号。'],
  ['03', 'Validation reserved', '验证集与基准隔离', 'Candidates must be selected strictly on train loss or dev BPB; final benchmarks stay reserved.', '搜索过程仅允许参考 train loss 或 dev BPB，禁止在候选迭代期直接刷验证集/基准。'],
  ['04', 'Signed & auditable', '密码学签名可审计', 'Submissions include config/source fingerprints, cost proofs, trajectory logs, and HMAC/digest seals.', '提交记录附带配置与源码指纹、完整探索轨迹、成本凭证与密码学签章。'],
] as const;

const LEVELS = [
  ['L0', 'No intervention', 'Fully autonomous exploration, implementation & self-verification after prompt', '仅给任务后零人工干预，全自主探索与校验'],
  ['L1', 'Task specification', 'Human sets task scope & constraints; architecture proposed by autonomous agent', '人类仅撰写任务与约束说明，模型结构由 Agent 独立提出'],
  ['L2', 'Guided iteration', 'Human-agent collaboration on hypotheses, hyperparameters, or debugging', '人机协同多轮审查思路、修改超参或调试错误'],
  ['L3', 'Direct implementation', 'Human authored code directly or historical run without full agent trace', '人工直接编写代码，或历史工作未能完整记录过程'],
] as const;

const ISOLATION_TIERS = [
  ['subprocess_rlimit', 'Cross-platform limits', '跨平台资源限额', 'CPU, FSIZE, NOFILE & RLIMIT_AS bounds for trusted local execution.', '面向可信本地代码的 CPU、FSIZE、NOFILE 与 RLIMIT_AS 资源限额。'],
  ['bwrap / Docker', 'Namespace / Container', 'Linux 隔离 / 容器沙箱', 'Unprivileged Bubblewrap or non-root UID 65532 Docker (--network=none, --read-only).', '非特权 Bubblewrap 命名空间或禁网只读 Docker 容器隔离。'],
  ['gpu_host', 'CUDA DDP / FSDP2', '多卡 CUDA 调度', 'Validated via resources.gpu.json placement slots with exclusive GPU locks.', '通过 resources.gpu.json 校验单机多卡资源槽位并独占运行。'],
  ['tpu_xla_host', 'PyTorch/XLA GSPMD', 'Cloud TPU 主机扩展', 'Validated via resources.tpu.json (2D data × FSDP mesh, persistent XLA compile cache).', '基于 resources.tpu.json 的 2D GSPMD 网格与持久化 XLA 编译缓存。'],
] as const;

export const ArenaGymView: React.FC<ArenaGymViewProps> = ({
  cards,
  trajectories = [],
  verticalTracks,
  lang,
  embedded = false,
  onSelectCard,
  onOpenDrawer,
}) => {
  const [selectedTool, setSelectedTool] = useState<string>(GYM_TOOLS[7].name);
  const [selectedAgentTab, setSelectedAgentTab] = useState<string>(AGENT_QUICKSTARTS[0].id);
  const [selectedTrajIdx, setSelectedTrajIdx] = useState<number>(0);
  const [selectedRoundNum, setSelectedRoundNum] = useState<number | null>(null);

  const activeTool = GYM_TOOLS.find((g) => g.name === selectedTool) ?? GYM_TOOLS[0];
  const activeAgentQuickstart = AGENT_QUICKSTARTS.find((q) => q.id === selectedAgentTab) ?? AGENT_QUICKSTARTS[0];
  const activeTraj = trajectories[selectedTrajIdx] ?? trajectories[0] ?? null;

  const activeRound = useMemo(() => {
    if (!activeTraj || !activeTraj.rounds.length) return null;
    if (selectedRoundNum !== null) {
      const found = activeTraj.rounds.find((r) => r.round === selectedRoundNum);
      if (found) return found;
    }
    return activeTraj.rounds.find((r) => r.job_id === activeTraj.winner_job_id) ?? activeTraj.rounds[0];
  }, [activeTraj, selectedRoundNum]);

  const gymDemo = verticalTracks.gym_demo;
  const beforeObj = (gymDemo.budget_before ?? {}) as Record<string, unknown>;
  const afterObj = (gymDemo.budget_after ?? {}) as Record<string, unknown>;
  const beforeFlops = Number(beforeObj.total_flops ?? 1e12);
  const spentFlops = Number(afterObj.spent_flops ?? NaN);
  const rawAvail = afterObj.available_flops ?? afterObj.remaining_flops;
  const remainingFlops = Number.isFinite(Number(rawAvail))
    ? Number(rawAvail)
    : Number.isFinite(spentFlops)
      ? Math.max(0, beforeFlops - spentFlops)
      : beforeFlops;
  const usedPct = beforeFlops > 0 ? Math.min(100, Math.max(0, ((beforeFlops - remainingFlops) / beforeFlops) * 100)) : 0;

  const chartGeometry = useMemo(() => {
    if (!activeTraj) return null;
    const validRounds = activeTraj.rounds.filter((r) => typeof r.dev_bpb === 'number' && Number.isFinite(r.dev_bpb));
    if (!validRounds.length) return null;
    const W = 640;
    const H = 220;
    const padL = 52;
    const padR = 20;
    const padT = 18;
    const padB = 34;
    const maxFlops = Math.max(1, ...validRounds.map((r) => r.cumulative_flops));
    const minFlops = Math.min(0, ...validRounds.map((r) => r.cumulative_flops));
    const bpbs = validRounds.map((r) => r.dev_bpb as number);
    const minBpbRaw = Math.min(...bpbs);
    const maxBpbRaw = Math.max(...bpbs);
    const bpbSpan = Math.max(0.02, maxBpbRaw - minBpbRaw);
    const minBpb = Math.max(0, minBpbRaw - bpbSpan * 0.18);
    const maxBpb = maxBpbRaw + bpbSpan * 0.18;

    const toX = (f: number) => padL + ((f - minFlops) / Math.max(1, maxFlops - minFlops)) * (W - padL - padR);
    const toY = (b: number) => padT + ((maxBpb - b) / Math.max(1e-6, maxBpb - minBpb)) * (H - padT - padB);

    let runningBest = Infinity;
    const bestPts: string[] = [];
    for (const r of validRounds) {
      runningBest = Math.min(runningBest, r.dev_bpb as number);
      bestPts.push(`${toX(r.cumulative_flops).toFixed(1)},${toY(runningBest).toFixed(1)}`);
    }
    const anchorBpbs = validRounds.filter((r) => r.preset === 'dense_gqa').map((r) => r.dev_bpb as number);
    const anchorMean = anchorBpbs.length ? anchorBpbs.reduce((a, b) => a + b, 0) / anchorBpbs.length : null;
    return {
      W,
      H,
      padL,
      padR,
      padT,
      padB,
      minBpb,
      maxBpb,
      maxFlops,
      anchorY: anchorMean !== null ? toY(anchorMean) : null,
      anchorMean,
      bestPath: bestPts.join(' '),
      points: validRounds.map((r) => ({
        round: r,
        x: toX(r.cumulative_flops),
        y: toY(r.dev_bpb as number),
      })),
    };
  }, [activeTraj]);

  const content = (
    <>
      {!embedded && (
        <div className="section-head">
          <div>
            <div className="section-eyebrow">{t(lang, 'arenaEyebrow')}</div>
            <h1>
              {t(lang, 'arenaTitlePrefix')}
              <em>{t(lang, 'arenaTitleEm')}</em>
            </h1>
            <p className="section-desc">{t(lang, 'arenaDesc')}</p>
          </div>
          <a
            className="btn-secondary"
            href={docsUrl(lang, "arena/overview/")}
          >
            {t(lang, 'ctaDocs')}
          </a>
        </div>
      )}

      {/* 4 Governance Principles */}
      <div className="four-col" style={{ marginBottom: 18 }}>
        {PRINCIPLES.map(([num, enTitle, zhTitle, enText, zhText]) => (
          <div key={num} className="card" style={{ padding: 15 }}>
            <div className="mono" style={{ fontSize: 12, fontWeight: 700, color: 'var(--purple)', marginBottom: 4 }}>
              {num}
            </div>
            <strong style={{ fontSize: 14.5, color: 'var(--ink-strong)', display: 'block', marginBottom: 5 }}>
              {lang === 'zh' ? zhTitle : enTitle}
            </strong>
            <p style={{ margin: 0, fontSize: 12.5, color: 'var(--ink-soft)' }}>
              {lang === 'zh' ? zhText : enText}
            </p>
          </div>
        ))}
      </div>

      {/* Live Accelerator Arena Trajectory Replay */}
      {activeTraj && chartGeometry && (
        <div className="card" style={{ marginBottom: 18 }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12, marginBottom: 12 }}>
            <div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 6 }}>
                <span className="status-badge ok">{activeTraj.tier}</span>
                <span className="status-badge info">{activeTraj.profile}</span>
                <span className="status-badge open">{activeTraj.human_involvement}</span>
              </div>
              <h2 className="card-title" style={{ marginBottom: 4 }}>
                {lang === 'zh' ? `Agent Arena 探索轨迹回放 · ${activeTraj.title}` : `Agent Arena Trajectory Replay · ${activeTraj.title}`}
              </h2>
              <div style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                {activeTraj.hardware} · {activeTraj.dataset} · {activeTraj.completed_jobs}/{activeTraj.total_jobs}{' '}
                {lang === 'zh' ? '轮已验证完成' : 'verified rounds'}
              </div>
            </div>
            {trajectories.length > 1 && (
              <div className="chip-list">
                {trajectories.map((tr, i) => (
                  <button
                    key={tr.id}
                    type="button"
                    className={`suite-chip mono ${i === selectedTrajIdx ? 'active' : ''}`}
                    onClick={() => {
                      setSelectedTrajIdx(i);
                      setSelectedRoundNum(null);
                    }}
                  >
                    {tr.id}
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="two-col" style={{ alignItems: 'stretch' }}>
            {/* Trajectory Scatter / Frontier Curve */}
            <div className="surface-inset" style={{ padding: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12, color: 'var(--muted)', marginBottom: 8 }}>
                <span>{lang === 'zh' ? '累计搜索 FLOPs vs 开发集 BPB（越低越好）' : 'Cumulative Search FLOPs vs Dev BPB (lower is better)'}</span>
                <span className="mono">{lang === 'zh' ? '总消耗：' : 'Total: '}{fmtFlops(activeTraj.total_search_flops)}</span>
              </div>
              <svg
                viewBox={`0 0 ${chartGeometry.W} ${chartGeometry.H}`}
                style={{ width: '100%', height: 'auto', display: 'block' }}
                role="img"
                aria-label="Agent Arena Trajectory Chart"
              >
                <line
                  x1={chartGeometry.padL}
                  y1={chartGeometry.padT}
                  x2={chartGeometry.padL}
                  y2={chartGeometry.H - chartGeometry.padB}
                  stroke="var(--line-strong, var(--line))"
                  strokeWidth={1}
                />
                <line
                  x1={chartGeometry.padL}
                  y1={chartGeometry.H - chartGeometry.padB}
                  x2={chartGeometry.W - chartGeometry.padR}
                  y2={chartGeometry.H - chartGeometry.padB}
                  stroke="var(--line-strong, var(--line))"
                  strokeWidth={1}
                />
                {[0, 0.5, 1].map((frac) => {
                  const yVal = chartGeometry.minBpb + frac * (chartGeometry.maxBpb - chartGeometry.minBpb);
                  const yPos =
                    chartGeometry.padT +
                    ((chartGeometry.maxBpb - yVal) / Math.max(1e-6, chartGeometry.maxBpb - chartGeometry.minBpb)) *
                      (chartGeometry.H - chartGeometry.padT - chartGeometry.padB);
                  return (
                    <g key={frac}>
                      <line
                        x1={chartGeometry.padL}
                        y1={yPos}
                        x2={chartGeometry.W - chartGeometry.padR}
                        y2={yPos}
                        stroke="var(--line)"
                        strokeDasharray="3 3"
                        strokeWidth={1}
                      />
                      <text x={chartGeometry.padL - 6} y={yPos + 4} textAnchor="end" fontSize={10} fill="var(--muted)" className="mono">
                        {yVal.toFixed(3)}
                      </text>
                    </g>
                  );
                })}
                {chartGeometry.anchorY !== null && chartGeometry.anchorMean !== null && (
                  <g>
                    <line
                      x1={chartGeometry.padL}
                      y1={chartGeometry.anchorY}
                      x2={chartGeometry.W - chartGeometry.padR}
                      y2={chartGeometry.anchorY}
                      stroke="var(--amber)"
                      strokeDasharray="5 4"
                      strokeWidth={1.5}
                    />
                    <text
                      x={chartGeometry.W - chartGeometry.padR - 4}
                      y={chartGeometry.anchorY - 5}
                      textAnchor="end"
                      fontSize={10}
                      fill="var(--amber)"
                      className="mono"
                    >
                      {lang === 'zh' ? '基线锚点均值 ' : 'Anchor mean '}
                      {chartGeometry.anchorMean.toFixed(4)}
                    </text>
                  </g>
                )}
                <polyline
                  fill="none"
                  stroke="var(--sage)"
                  strokeWidth={2}
                  points={chartGeometry.bestPath}
                />
                {chartGeometry.points.map(({ round, x, y }) => {
                  const isWinner = round.job_id === activeTraj.winner_job_id;
                  const isActive = activeRound?.round === round.round;
                  const fill = isWinner ? 'var(--purple)' : round.kept_best ? 'var(--sage)' : 'var(--ink-soft)';
                  return (
                    <g
                      key={round.job_id}
                      style={{ cursor: 'pointer' }}
                      onClick={() => setSelectedRoundNum(round.round)}
                    >
                      {isActive && <circle cx={x} cy={y} r={10} fill="none" stroke="var(--purple)" strokeWidth={1.8} />}
                      <circle cx={x} cy={y} r={isWinner ? 6 : 4.5} fill={fill} stroke="var(--surface)" strokeWidth={1.5} />
                      <text x={x} y={y - 9} textAnchor="middle" fontSize={10} fill="var(--ink-strong)" className="mono">
                        R{round.round}
                      </text>
                    </g>
                  );
                })}
                <text
                  x={(chartGeometry.padL + chartGeometry.W - chartGeometry.padR) / 2}
                  y={chartGeometry.H - 8}
                  textAnchor="middle"
                  fontSize={10.5}
                  fill="var(--muted)"
                >
                  {lang === 'zh' ? '点击圆点切换查看各轮候选详情' : 'Click any round node to inspect hypothesis & TPU metrics'}
                </text>
              </svg>
            </div>

            {activeRound && (
              <div className="surface-inset" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <div>
                    <div className="mono" style={{ fontSize: 11.5, color: 'var(--purple)', fontWeight: 700 }}>
                      {lang === 'zh' ? `第 ${activeRound.round} 轮` : `Round ${activeRound.round}`} · {activeRound.job_id}
                    </div>
                    <strong style={{ fontSize: 16, color: 'var(--ink-strong)' }}>{activeRound.preset}</strong>
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    {activeRound.job_id === activeTraj.winner_job_id && (
                      <span className="status-badge ok">{lang === 'zh' ? '优胜候选' : 'Winner'}</span>
                    )}
                    <span className={`status-badge ${activeRound.status === 'completed' ? 'info' : 'warn'}`}>
                      {activeRound.status}
                    </span>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => onOpenDrawer(activeRound.preset)}
                    >
                      {t(lang, 'detailsWord')}
                    </button>
                  </div>
                </div>

                <p style={{ margin: 0, fontSize: 13, color: 'var(--ink-soft)' }}>
                  {activeRound.hypothesis ?? (lang === 'zh' ? '无假设摘要' : 'No hypothesis recorded.')}
                </p>

                <div className="kv-grid">
                  <div className="kv-item">
                    <span>{lang === 'zh' ? '开发集 BPB' : 'Dev BPB'}</span>
                    <strong className="mono">{activeRound.dev_bpb !== null ? fmtNum(activeRound.dev_bpb, 4) : '—'}</strong>
                  </div>
                  <div className="kv-item">
                    <span>{lang === 'zh' ? '验证集 Loss' : 'Val Loss'}</span>
                    <strong className="mono">{activeRound.val_loss !== null ? fmtNum(activeRound.val_loss, 4) : '—'}</strong>
                  </div>
                  <div className="kv-item">
                    <span>{lang === 'zh' ? '本轮算力' : 'Run FLOPs'}</span>
                    <strong className="mono">{fmtFlops(activeRound.charged_flops)}</strong>
                  </div>
                  <div className="kv-item">
                    <span>{lang === 'zh' ? '训练吞吐' : 'Throughput'}</span>
                    <strong className="mono">
                      {typeof activeRound.tok_per_sec === 'number' ? `${fmtCount(Math.round(activeRound.tok_per_sec))} tok/s` : '—'}
                    </strong>
                  </div>
                </div>

                <div className="chip-list" style={{ marginTop: 2 }}>
                  {activeTraj.rounds.map((r) => (
                    <button
                      key={r.job_id}
                      type="button"
                      className={`suite-chip mono ${activeRound.round === r.round ? 'active' : ''}`}
                      onClick={() => setSelectedRoundNum(r.round)}
                    >
                      R{r.round} · {r.preset}{r.status !== 'completed' ? ` (${r.status})` : ''}
                    </button>
                  ))}
                </div>

                {activeRound.evidence_sha256 && (
                  <div className="mono" style={{ fontSize: 11, color: 'var(--muted)', wordBreak: 'break-all' }}>
                    {lang === 'zh' ? '证据指纹: ' : 'receipt sha256: '}
                    {activeRound.evidence_sha256.slice(0, 24)}…
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Live Arena Disclosure Cards */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
          <div>
            <h2 className="card-title">
              {lang === 'zh' ? '公开竞技场披露条目' : 'Arena Entries & Disclosure Ledger'} ({cards.length})
            </h2>
            <div style={{ fontSize: 12.5, color: 'var(--muted)' }}>
              {lang === 'zh'
                ? '所有条目来自 results/arena/*.json；当前展示 T0 成本审计基准与介入等级。'
                : 'Backed by immutable files under results/arena/*.json with config/protocol hashes & honest verification tier.'}
            </div>
          </div>
          <span className="status-badge info">
            {lang === 'zh' ? '数据结构' : 'schema'}: {cards[0]?.schema ?? 'tinyarch-lab-arena-card-v2'}
          </span>
        </div>

        <div className="two-col">
          {cards.map((card) => {
            const vm = card.verificationMetrics as Record<string, unknown>;
            const devBpb = typeof vm.dev_bpb === 'number' ? vm.dev_bpb : null;
            const mqar = typeof vm.mqar_acc === 'number' ? vm.mqar_acc : null;
            return (
              <article key={card.id} className="surface-inset" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ flex: 1 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10, marginBottom: 8 }}>
                    <div>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 6 }}>
                        <span className="status-badge open">{card.tier}</span>
                        <span className="status-badge ok">{localizeTerm(card.status, lang)}</span>
                        <span className="status-badge info">{card.humanInvolvement}</span>
                      </div>
                      <h3 style={{ margin: 0, fontSize: 16, color: 'var(--ink-strong)' }}>{card.title}</h3>
                      <div className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
                        {card.methodId} · #{card.modelHash.slice(0, 10)}
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => onSelectCard(card)}
                    >
                      {t(lang, 'arenaOpenDisclosure')} ↗
                    </button>
                  </div>

                  <p style={{ margin: '6px 0 10px', fontSize: 13, color: 'var(--ink-soft)' }}>
                    {card.noveltySummary}
                  </p>

                  <div className="kv-grid">
                    <div className="kv-item">
                      <span>{t(lang, 'flopsPerTok')}</span>
                      <strong>{fmtFlops(card.verificationMetrics.flops_per_token)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'paramsTotal')}</span>
                      <strong>{fmtCount(card.verificationMetrics.params_total)}</strong>
                    </div>
                    {devBpb !== null && (
                      <div className="kv-item">
                        <span>{lang === 'zh' ? '开发集 BPB' : 'Dev BPB'}</span>
                        <strong className="mono">{fmtNum(devBpb, 4)}</strong>
                      </div>
                    )}
                    {mqar !== null && (
                      <div className="kv-item">
                        <span>{t(lang, 'mqarAcc')}</span>
                        <strong className="mono">{fmtPct(mqar, 1)}</strong>
                      </div>
                    )}
                  </div>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap', paddingTop: 4, borderTop: '1px solid var(--line)' }}>
                  <span style={{ fontSize: 12, color: 'var(--muted)' }}>
                    {lang === 'zh' ? '验证：' : 'verification:'} <span className="mono">{localizeTerm(card.verification, lang)}</span>
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => onOpenDrawer(card.methodId)}
                  >
                    {t(lang, 'detailsWord')}
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      </div>

      {/* L0-L3 Human Involvement + Multi-Agent Quickstart + Signed Gym Explorer */}
      <div className="two-col">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 10 }}>
              {lang === 'zh' ? '人工介入等级（L0–L3）' : 'Human Involvement Taxonomy (L0–L3)'}
            </h2>
            <div style={{ display: 'grid', gap: 8 }}>
              {LEVELS.map(([code, en, enDesc, zhDesc]) => (
                <div key={code} className="kv-item" style={{ flexDirection: 'row', gap: 10, alignItems: 'flex-start' }}>
                  <span className="status-badge info" style={{ minWidth: 36, justifyContent: 'center' }}>{code}</span>
                  <div>
                    <strong style={{ marginTop: 0, fontSize: 13 }}>{lang === 'zh' ? ({ L0: '无人工介入', L1: '任务设定', L2: '引导迭代', L3: '直接实现' }[code]) : en}</strong>
                    <div style={{ fontSize: 12, color: 'var(--muted)' }}>
                      {lang === 'zh' ? zhDesc : cards[0]?.humanInvolvementLevels?.[code] ?? enDesc}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 10 }}>
              {lang === 'zh' ? '多后端 Agent 接入指南' : 'Multi-Backend Agent Quickstart'}
            </h2>
            <div className="chip-list" style={{ marginBottom: 10 }}>
              {AGENT_QUICKSTARTS.map((q) => (
                <button
                  key={q.id}
                  type="button"
                  className={`suite-chip ${selectedAgentTab === q.id ? 'active' : ''}`}
                  onClick={() => setSelectedAgentTab(q.id)}
                >
                  {lang === 'zh' ? q.labelZh : q.labelEn}
                </button>
              ))}
            </div>
            <pre className="code-block" style={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>{activeAgentQuickstart.cmd}</pre>
          </div>
        </div>

        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 10 }}>
            <h2 className="card-title">
              {t(lang, 'arenaGymHeading')}
            </h2>
            <span className={`status-badge ${gymDemo.evidence_verified ? 'ok' : 'warn'}`}>
              {gymDemo.evidence_verified
                ? (lang === 'zh' ? 'HMAC 验签已通过' : 'HMAC Verified')
                : (lang === 'zh' ? 'HMAC 待验签' : 'HMAC Unverified')}
            </span>
          </div>

          <div className="chip-list" style={{ marginBottom: 10 }}>
            {GYM_TOOLS.map((g) => (
              <button
                key={g.name}
                type="button"
                className={`suite-chip mono ${selectedTool === g.name ? 'active' : ''}`}
                onClick={() => setSelectedTool(g.name)}
              >
                {g.name}()
              </button>
            ))}
          </div>

          <p style={{ margin: '0 0 10px', fontSize: 13, color: 'var(--ink-soft)' }}>
            {lang === 'zh' ? activeTool.summaryZh : activeTool.summaryEn}
          </p>

          <pre className="code-block" style={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>{activeTool.sample}</pre>

          <div style={{ marginTop: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: 'var(--muted)', marginBottom: 4 }}>
              <span>{lang === 'zh' ? 'BudgetLedger 冒烟记录' : 'BudgetLedger smoke trace'}</span>
              <span className="mono">{usedPct.toFixed(4)}% {lang === 'zh' ? '已消耗' : 'consumed'} ({localizeTerm(gymDemo.status, lang)})</span>
            </div>
            <div style={{ width: '100%', height: 8, borderRadius: 999, background: 'var(--surface-subtle)', overflow: 'hidden' }}>
              <div style={{ width: `${Math.max(3, usedPct)}%`, height: '100%', background: 'var(--sage)' }} />
            </div>
          </div>

          <div className="two-col" style={{ marginTop: 14, gap: 8 }}>
            {ISOLATION_TIERS.map(([tier, enTitle, zhTitle, enDesc, zhDesc]) => (
              <div key={tier} className="kv-item" style={{ padding: '8px 10px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                  <span className="mono" style={{ fontSize: 12, fontWeight: 700, color: 'var(--purple)' }}>{tier}</span>
                  <span style={{ fontSize: 11, color: 'var(--muted)' }}>{lang === 'zh' ? zhTitle : enTitle}</span>
                </div>
                <div style={{ fontSize: 11.5, color: 'var(--ink-soft)', marginTop: 3 }}>
                  {lang === 'zh' ? zhDesc : enDesc}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </>
  );

  return embedded ? <div>{content}</div> : <section className="section-block">{content}</section>;
};
