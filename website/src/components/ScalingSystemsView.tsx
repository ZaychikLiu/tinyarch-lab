import React, { useEffect, useState } from 'react';
import type {
  FixedTppLadderManifest,
  KernelCapabilities,
  Lang,
  MuPData,
  ScalingModel,
  SystemsData,
  T1BridgeManifest,
  T2WeightsManifest,
  T3ScalingManifest,
  UniversalScalingReference,
} from '../lib/types';
import { t } from '../lib/i18n';
import { TabList } from './TabList';
import { EpistemicLegend } from './EpistemicBadge';
import { OpenClusterRegistry } from './OpenClusterRegistry';
import { UniversalScalingPanel } from './UniversalScalingPanel';
import { IsoWidthMupPanel } from './IsoWidthMupPanel';
import { SystemsRooflinePanel } from './SystemsRooflinePanel';
import { TermTooltip } from './TermTooltip';

interface ScalingSystemsViewProps {
  scaling: ScalingModel[];
  scalingScope?: string;
  mup: MuPData;
  systems: SystemsData;
  t1?: T1BridgeManifest | null;
  t2?: T2WeightsManifest | null;
  t3?: T3ScalingManifest | null;
  universalRef?: UniversalScalingReference | null;
  fixedTpp?: FixedTppLadderManifest | null;
  kernelCapabilities?: KernelCapabilities;
  initialHardwareId?: string | null;
  initialSubTab?: string;
  lang: Lang;
  onRequestClusterManifests?: () => void;
  onSubChange?: (sub: string) => void;
}

type ScalingSub = 'registry' | 'universal' | 'mup' | 'systems';

export const ScalingSystemsView: React.FC<ScalingSystemsViewProps> = ({
  scaling,
  scalingScope,
  mup,
  systems,
  t1,
  t2,
  t3,
  universalRef,
  fixedTpp,
  kernelCapabilities,
  initialHardwareId,
  initialSubTab,
  lang,
  onRequestClusterManifests,
  onSubChange,
}) => {
  const resolveSub = (raw?: string): ScalingSub => {
    if (raw === 'registry') return 'registry';
    if (raw === 'universal') return 'universal';
    if (raw === 'mup' || raw === 'width') return 'mup';
    return 'systems';
  };

  const [sub, setSub] = useState<ScalingSub>(() => resolveSub(initialSubTab));

  useEffect(() => {
    if (initialSubTab) setSub(resolveSub(initialSubTab));
  }, [initialSubTab]);

  useEffect(() => {
    if (sub === 'registry' && !t2 && !t3 && !fixedTpp) {
      onRequestClusterManifests?.();
    }
  }, [sub, t2, t3, fixedTpp, onRequestClusterManifests]);

  const allCells = [
    ...(t1?.cells ?? []),
    ...(t2?.cells ?? []),
    ...(t3?.cells ?? []),
    ...(fixedTpp?.cells ?? []),
  ];
  const cellTotal = allCells.length;
  const openCount = allCells.filter((c) => c.status === 'open').length;

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">03 / {t(lang, 'scaleEyebrow')}</div>
          <h1>{lang === 'zh' ? '规模扩展律、集群注册表与系统边界' : 'Scaling Laws, Open Cluster Registry & Systems'}</h1>
          <p className="section-desc">
            {lang === 'zh'
              ? `严格区分实测 T0 μP 宽度迁移、确定性合成 Universal Scaling 求解器与 ${openCount} 项待认领集群规模单元（16 张加速器解析 Roofline）。`
              : `Separates measured T0 μP width transfer from synthetic Universal Scaling trajectories, ${openCount} open cluster cells, and 16-accelerator analytical rooflines.`}{' '}
            <span style={{ fontSize: 12, color: 'var(--muted)', whiteSpace: 'nowrap' }}>
              <TermTooltip term="tpp" lang={lang}>TPP / Fixed-TPP</TermTooltip>
            </span>
          </p>
        </div>
        <EpistemicLegend lang={lang} />
      </div>

      <div className="sub-toolbar">
        <TabList
          ariaLabel={lang === 'zh' ? '缩放与系统视图' : 'Scaling and Systems Views'}
          value={sub}
          onChange={(next) => {
            setSub(next);
            onSubChange?.(next);
          }}
          options={[
            { id: 'systems', label: t(lang, 'subSystemsRoofline') },
            { id: 'registry', label: lang === 'zh' ? '开放集群注册表' : 'Open Cluster Registry', count: cellTotal },
            { id: 'universal', label: lang === 'zh' ? 'Universal Scaling 轨迹预测' : 'Universal Scaling Forecast' },
            { id: 'mup', label: lang === 'zh' ? '宽度缩放与 μP' : 'Width & μP Transfer' },
          ]}
        />
      </div>

      {sub === 'registry' && (
        <OpenClusterRegistry t1={t1} t2={t2} t3={t3} fixedTpp={fixedTpp} lang={lang} />
      )}

      {sub === 'universal' && (
        <UniversalScalingPanel universalRef={universalRef} lang={lang} />
      )}

      {sub === 'mup' && (
        <IsoWidthMupPanel scaling={scaling} scalingScope={scalingScope} mup={mup} lang={lang} />
      )}

      {sub === 'systems' && (
        <SystemsRooflinePanel
          systems={systems}
          kernelCapabilities={kernelCapabilities}
          initialHardwareId={initialHardwareId}
          lang={lang}
        />
      )}
    </section>
  );
};
