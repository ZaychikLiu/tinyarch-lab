import React from 'react';
import { getLang } from '../lib/i18n';

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, ErrorBoundaryState> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, message: error?.message || 'Unexpected rendering error' };
  }

  componentDidCatch(error: Error) {
    if (typeof console !== 'undefined' && console.error) {
      console.error('[Workbench ErrorBoundary]', error);
    }
  }

  render() {
    if (!this.state.hasError) return this.props.children;
    const isZh = typeof window !== 'undefined' && getLang() === 'zh';
    return (
      <div className="wrap" style={{ maxWidth: 680, paddingTop: 48 }}>
        <div className="card" role="alert">
          <h2 style={{ margin: '0 0 8px', fontSize: 18, color: 'var(--ink-strong)' }}>
            {isZh ? '实验台渲染异常' : 'Workbench View Interrupted'}
          </h2>
          <p style={{ margin: '0 0 12px', fontSize: 13.5, color: 'var(--muted)' }}>
            {isZh
              ? '当前视图遇到未捕获的渲染状态异常。你可以重试恢复或重置筛选条件：'
              : 'The current view encountered an unexpected state error. You can recover or reset URL filters:'}
          </p>
          <pre className="code-block" style={{ marginBottom: 14 }}>{this.state.message}</pre>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn-primary"
              onClick={() => this.setState({ hasError: false, message: '' })}
            >
              {isZh ? '重试当前视图' : 'Retry View'}
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                if (typeof window !== 'undefined') {
                  window.location.hash = '#benchmarks';
                  window.location.reload();
                }
              }}
            >
              {isZh ? '回到对照矩阵并重载' : 'Reset to Reference Matrix'}
            </button>
          </div>
        </div>
      </div>
    );
  }
}
