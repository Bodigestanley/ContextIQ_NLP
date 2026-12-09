import React from 'react'
import '../../styles/workspaceErrors.css'

export default class WorkspaceErrorBoundary extends React.Component {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error, info) {
    if (import.meta.env.DEV) {
      console.error('[ContextIQ] Workspace route rendering failed', error, info.componentStack)
    }
  }

  render() {
    if (!this.state.failed) return this.props.children

    return <section className="ws-render-error" role="alert" aria-live="assertive">
      <div className="ws-render-error-mark" aria-hidden="true">!</div>
      <p className="ws-render-error-eyebrow">WORKSPACE PAGE ERROR</p>
      <h2>This page could not be displayed</h2>
      <p>The rest of the workspace is still available. Reload this page or return to the overview.</p>
      <div className="ws-render-error-actions">
        <button type="button" className="ws-button ws-button-primary" onClick={() => window.location.reload()}>Reload page</button>
        <a className="ws-button ws-button-ghost" href="/app">Return to overview</a>
      </div>
    </section>
  }
}
