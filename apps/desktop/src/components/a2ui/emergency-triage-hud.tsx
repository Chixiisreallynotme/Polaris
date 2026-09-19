import React, { type ReactNode } from 'react'

export interface EmergencyTriageProps {
  threatLevel?: number
  stateVelocity?: number
  errorSummary?: string
  stackTrace?: string
  coldIronTripped?: boolean
  onDisengage?: () => void
  onDismiss?: () => void
  className?: string
  children?: ReactNode
}

export function EmergencyTriageHUD({
  threatLevel = 0.85,
  stateVelocity = 0.18,
  errorSummary = 'Allostatic shock threshold exceeded: state velocity delta > 0.15 limit.',
  stackTrace,
  coldIronTripped = true,
  onDisengage,
  onDismiss,
  className = '',
  children
}: EmergencyTriageProps) {
  return (
    <div
      className={`relative flex flex-col overflow-hidden rounded-2xl border border-rose-500/40 bg-gradient-to-b from-rose-950/40 to-[#0B0D13]/95 p-6 shadow-[0_0_50px_rgba(244,63,94,0.15)] backdrop-blur-2xl select-none ${className}`}
      data-testid="emergency-triage-hud"
    >
      {/* Top Banner Alert */}
      <div className="flex items-center justify-between border-b border-rose-500/20 pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-rose-500/50 bg-rose-500/20 text-rose-300 shadow-inner">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
              <path d="M12 9v4m0 4h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z" />
            </svg>
          </div>
          <div className="flex flex-col">
            <div className="flex items-center gap-2">
              <span className="font-mono text-sm font-bold tracking-wider text-rose-200 uppercase">
                Emergency Triage HUD
              </span>
              <span className="animate-pulse rounded-full bg-rose-500/30 px-2 py-0.5 font-mono text-[9px] font-bold text-rose-300 border border-rose-500/50">
                CRITICAL INTERRUPT
              </span>
            </div>
            <span className="text-[11px] font-mono text-rose-300/70">
              INV-IIT-01 Autonomous Protective Clamp Engaged
            </span>
          </div>
        </div>

        {/* Emergency Kill Switch / Disengage Action */}
        <div className="flex items-center gap-3">
          {onDisengage && (
            <button
              type="button"
              onClick={onDisengage}
              className="flex items-center gap-2 rounded-xl border border-rose-400/60 bg-rose-500 px-4 py-2 font-mono text-xs font-bold text-white shadow-[0_0_20px_rgba(244,63,94,0.5)] transition-all hover:bg-rose-600 active:scale-95"
              data-testid="kill-switch-btn"
            >
              <span className="inline-block h-2 w-2 rounded-full bg-white animate-ping" />
              <span>EMERGENCY KILL SWITCH</span>
            </button>
          )}
          {onDismiss && (
            <button
              type="button"
              onClick={onDismiss}
              aria-label="Dismiss Triage HUD"
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-zinc-400 hover:bg-white/10 hover:text-white transition-colors"
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <line x1="18" y1="6" x2="6" y2="18" />
                <line x1="6" y1="6" x2="18" y2="18" />
              </svg>
            </button>
          )}
        </div>
      </div>

      {/* Metrics Row */}
      <div className="my-5 grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="flex flex-col rounded-xl border border-rose-500/20 bg-black/40 p-3">
          <span className="font-mono text-[10px] uppercase text-zinc-400">Threat Sensitivity</span>
          <span className="my-0.5 font-mono text-lg font-bold text-rose-400">
            {(threatLevel * 100).toFixed(1)}%
          </span>
          <span className="text-[9px] font-mono text-rose-300/60">Threshold: 80.0%</span>
        </div>

        <div className="flex flex-col rounded-xl border border-rose-500/20 bg-black/40 p-3">
          <span className="font-mono text-[10px] uppercase text-zinc-400">State Velocity Disruption</span>
          <span className="my-0.5 font-mono text-lg font-bold text-amber-400">
            {stateVelocity.toFixed(3)}
          </span>
          <span className="text-[9px] font-mono text-amber-300/60">Max Permitted Slew: 0.150</span>
        </div>

        <div className="flex flex-col rounded-xl border border-rose-500/20 bg-black/40 p-3">
          <span className="font-mono text-[10px] uppercase text-zinc-400">Cold Iron Isolation</span>
          <span className="my-0.5 font-mono text-lg font-bold text-rose-300">
            {coldIronTripped ? 'SEVERED / STOIC' : 'ARMED'}
          </span>
          <span className="text-[9px] font-mono text-zinc-400">System 1 Tags Suppressed</span>
        </div>
      </div>

      {/* Error Summary & Diagnostics */}
      <div className="flex flex-col gap-2 rounded-xl border border-rose-500/20 bg-black/60 p-4">
        <div className="flex items-center justify-between text-[10px] font-mono uppercase text-zinc-400">
          <span>Blast Radius Diagnostics</span>
          <span className="text-rose-400 font-semibold">Tripped Condition</span>
        </div>
        <p className="font-mono text-xs text-rose-200" data-testid="error-summary">
          {errorSummary}
        </p>
        {stackTrace && (
          <pre className="mt-2 max-h-40 overflow-y-auto rounded-lg border border-white/6 bg-black/80 p-3 font-mono text-[10px] text-zinc-400 select-text">
            {stackTrace}
          </pre>
        )}
      </div>

      {children && <div className="mt-4">{children}</div>}
    </div>
  )
}
