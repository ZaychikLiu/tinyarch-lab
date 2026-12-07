import React, { useRef } from 'react';

export interface TabOption<T extends string> {
  id: T;
  label: string;
  count?: number | string;
}

interface TabListProps<T extends string> {
  ariaLabel: string;
  options: Array<TabOption<T>>;
  value: T;
  onChange: (next: T) => void;
  variant?: 'workspace' | 'segmented';
}

export function TabList<T extends string>({
  ariaLabel,
  options,
  value,
  onChange,
  variant = 'segmented',
}: TabListProps<T>) {
  const btnRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const handleKeyDown = (e: React.KeyboardEvent, idx: number) => {
    let nextIdx = idx;
    if (e.key === 'ArrowRight') nextIdx = (idx + 1) % options.length;
    else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + options.length) % options.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = options.length - 1;
    else return;

    e.preventDefault();
    const target = options[nextIdx];
    if (target) {
      onChange(target.id);
      btnRefs.current[nextIdx]?.focus();
    }
  };

  if (variant === 'workspace') {
    return (
      <div className="workspace-tablist" role="tablist" aria-label={ariaLabel}>
        {options.map((opt, idx) => {
          const selected = opt.id === value;
          return (
            <button
              key={opt.id}
              ref={(el) => {
                btnRefs.current[idx] = el;
              }}
              type="button"
              role="tab"
              aria-selected={selected}
              tabIndex={selected ? 0 : -1}
              className="workspace-tab"
              onClick={() => onChange(opt.id)}
              onKeyDown={(e) => handleKeyDown(e, idx)}
            >
              <span>{opt.label}</span>
              {opt.count !== undefined && <span className="tab-count">{opt.count}</span>}
            </button>
          );
        })}
      </div>
    );
  }

  return (
    <div className="seg-group" role="tablist" aria-label={ariaLabel}>
      {options.map((opt, idx) => {
        const selected = opt.id === value;
        return (
          <button
            key={opt.id}
            ref={(el) => {
              btnRefs.current[idx] = el;
            }}
            type="button"
            role="tab"
            aria-selected={selected}
            tabIndex={selected ? 0 : -1}
            className={selected ? 'active' : undefined}
            onClick={() => onChange(opt.id)}
            onKeyDown={(e) => handleKeyDown(e, idx)}
          >
            {opt.label}
            {opt.count !== undefined ? ` (${opt.count})` : ''}
          </button>
        );
      })}
    </div>
  );
}
