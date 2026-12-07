import { useEffect, useState } from 'react';
export function useStepReplay(count: number, interval = 850, enabled = true, loop = false, initial = -1) {
  const [stepIdx, setStepIdx] = useState(initial);
  const [playing, setPlaying] = useState(false);
  const activeStepIdx = stepIdx >= 0 && stepIdx < count ? stepIdx : Math.max(0, count - 1);
  useEffect(() => {
    if (!playing) return;
    const media = window.matchMedia?.('(prefers-reduced-motion: reduce)');
    if (!enabled || count < 2 || media?.matches) { setPlaying(false); return; }
    const stop = () => { if (media?.matches) setPlaying(false); };
    media?.addEventListener('change', stop);
    // A single cancellable tick avoids nested state updates and stale interval callbacks.
    const timer = window.setTimeout(() => {
      if (activeStepIdx >= count - 1) {
        if (loop) setStepIdx(0);
        else setPlaying(false);
      } else {
        setStepIdx(activeStepIdx + 1);
      }
    }, Math.max(1, interval));
    return () => { window.clearTimeout(timer); media?.removeEventListener('change', stop); };
  }, [playing, count, interval, enabled, loop, activeStepIdx]);
  return { stepIdx, setStepIdx, activeStepIdx, playing, setPlaying };
}
