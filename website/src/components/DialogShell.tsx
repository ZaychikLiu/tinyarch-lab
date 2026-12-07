import React, { useEffect, useRef } from 'react';
import { createPortal } from 'react-dom';
import type { Lang } from '../lib/types';

interface DialogShellProps {
  open: boolean;
  onClose: () => void;
  ariaLabel?: string;
  ariaLabelledBy?: string;
  lang?: Lang;
  children: React.ReactNode;
  dialogClassName?: string;
  backdropClassName?: string;
}

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])';

const modalStack: symbol[] = [];
let rootSavedOverflow: string | null = null;

export const DialogShell: React.FC<DialogShellProps> = ({
  open,
  onClose,
  ariaLabel,
  ariaLabelledBy,
  lang,
  children,
  dialogClassName = 'dialog-card',
  backdropClassName = 'dialog-backdrop',
}) => {
  const cardRef = useRef<HTMLDivElement>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    const token = Symbol('dialog');
    const prev = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const appRoot = document.getElementById('obs-app-root');

    if (modalStack.length === 0) {
      rootSavedOverflow = document.body.style.overflow;
      document.body.style.overflow = 'hidden';
      if (appRoot) appRoot.setAttribute('inert', '');
    }
    modalStack.push(token);

    const focusTimer = window.setTimeout(() => {
      const card = cardRef.current;
      if (!card) return;
      const first = card.querySelector<HTMLElement>(FOCUSABLE_SELECTOR);
      (first ?? card).focus();
    }, 0);

    const handleKeyDown = (e: KeyboardEvent) => {
      const top = modalStack[modalStack.length - 1];
      if (top !== token) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onCloseRef.current();
        return;
      }
      if (e.key !== 'Tab' || !cardRef.current) return;
      const card = cardRef.current;
      const nodes = Array.from(card.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(
        (el) =>
          el === document.activeElement ||
          el.offsetParent !== null ||
          (typeof window !== 'undefined' && window.getComputedStyle(el).position === 'fixed'),
      );
      if (nodes.length === 0) {
        e.preventDefault();
        return;
      }
      const first = nodes[0]!;
      const last = nodes[nodes.length - 1]!;
      if (e.shiftKey && (document.activeElement === first || document.activeElement === card)) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.clearTimeout(focusTimer);
      window.removeEventListener('keydown', handleKeyDown);
      const idx = modalStack.lastIndexOf(token);
      if (idx >= 0) modalStack.splice(idx, 1);
      if (modalStack.length === 0) {
        document.body.style.overflow = rootSavedOverflow ?? '';
        rootSavedOverflow = null;
        if (appRoot) appRoot.removeAttribute('inert');
      }
      if (prev && prev.isConnected && typeof prev.focus === 'function') {
        const restore = () => {
          if (prev.isConnected && typeof prev.focus === 'function') prev.focus();
        };
        if (typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function') {
          window.requestAnimationFrame(restore);
        } else {
          restore();
        }
      }
    };
  }, [open]);

  if (!open) return null;

  const defaultLabel =
    (lang ?? (typeof document !== 'undefined' && document.documentElement.lang?.toLowerCase().startsWith('zh') ? 'zh' : 'en')) === 'zh'
      ? '对话框'
      : 'Dialog';

  const dialogTree = (
    <div
      className={backdropClassName}
      onClick={(e) => {
        if (e.target === e.currentTarget) onCloseRef.current();
      }}
    >
      <div
        ref={cardRef}
        role="dialog"
        aria-modal="true"
        aria-label={ariaLabelledBy ? undefined : (ariaLabel || defaultLabel)}
        aria-labelledby={ariaLabelledBy}
        tabIndex={-1}
        className={dialogClassName}
      >
        {children}
      </div>
    </div>
  );

  return typeof document !== 'undefined' && document.body
    ? createPortal(dialogTree, document.body)
    : dialogTree;
};
