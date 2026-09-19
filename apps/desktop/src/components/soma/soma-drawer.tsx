import { useStore } from '@nanostores/react'
import React, { useEffect } from 'react'

import { PolarisStar } from '../brand/polaris-star'
import { NeuromodulatorGauges } from './neuromodulator-gauges'
import { PadVectorReadout } from './pad-vector-readout'
import { SomaRadarChart } from './soma-radar-chart'
import {
  $somaDrawerOpen,
  $somaTelemetry,
  closeSomaDrawer,
  resetColdIron,
  toggleSomaDrawer
} from '@/store/soma-telemetry'

export function SomaDrawer() {
  const isOpen = useStore($somaDrawerOpen)
  const telemetry = useStore($somaTelemetry)

  // Close drawer on ESC key
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isOpen) {
        closeSomaDrawer()
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [isOpen])

  if (!isOpen) {
    return null
  }

  const isTripped = Boolean(telemetry.cold_iron_tripped || telemetry.allostatic_load >= 0.85)

  return (
    <div
      className="fixed inset-x-0 top-0 z-50 flex flex-col border-b border-white/12 bg-[#0B0D13]/92 shadow-[0_24px_60px_rgba(0,0,0,0.85)] backdrop-blur-2xl transition-all duration-300 ease-out animate-in slide-in-from-top select-none"
      data-testid="soma-drawer"
    >
      {/* Top Header Bar */}
      <div className="flex items-center justify-between border-b border-white/8 px-6 py-3">
        <div className="flex items-center gap-3">
          <PolarisStar size={24} className="text-[#F8E9D4] animate-pulse" />
          <div className="flex flex-col">
            <div className="flex items-center gap-2">
              <span className="font-mono text-xs font-bold tracking-wider text-[#F8E9D4] uppercase">
                Polaris SOMA Cockpit
              </span>
              <span className="rounded bg-sky-500/20 px-1.5 py-0.2 font-mono text-[9px] font-semibold text-sky-300 border border-sky-500/30">
                SYSTEM 1 INTEROCEPTION
              </span>
            </div>
            <span className="text-[10px] text-zinc-400 font-mono">
              Continuous 5D SDE • Euler-Maruyama @ {telemetry.tick_hz.toFixed(1)} Hz
            </span>
          </div>
        </div>

        {/* Status Pills & Close Action */}
        <div className="flex items-center gap-3">
          {isTripped ? (
            <div className="flex items-center gap-2 rounded-full bg-rose-500/20 border border-rose-500/40 px-3 py-1 text-xs text-rose-300">
              <span className="inline-block h-2 w-2 rounded-full bg-rose-500 animate-ping" />
              <span className="font-mono font-bold text-[10px]">COLD IRON TRIPPED</span>
              <button
                type="button"
                onClick={() => resetColdIron()}
                className="ml-1 rounded bg-rose-500/30 px-2 py-0.5 text-[9px] font-bold text-rose-100 hover:bg-rose-500/50 transition-colors"
                data-testid="reset-cold-iron-btn"
              >
                Recalibrate
              </button>
            </div>
          ) : (
            <div className="flex items-center gap-2 rounded-full bg-emerald-500/10 border border-emerald-500/30 px-3 py-1 text-xs text-emerald-400">
              <span className="inline-block h-1.5 w-1.5 rounded-full bg-emerald-400" />
              <span className="font-mono text-[10px]">Watchdog Nominal</span>
            </div>
          )}

          <button
            type="button"
            onClick={() => closeSomaDrawer()}
            aria-label="Close SOMA Telemetry Drawer"
            className="flex h-7 w-7 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-zinc-400 hover:bg-white/10 hover:text-white transition-colors"
            data-testid="close-soma-drawer-btn"
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <line x1="18" y1="6" x2="6" y2="18" />
              <line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        </div>
      </div>

      {/* Main 3-Column Grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 p-6 max-h-[80vh] overflow-y-auto">
        {/* Left Column: 5D Radar HUD */}
        <div className="flex flex-col items-center justify-center rounded-xl border border-white/8 bg-white/[0.02] p-4">
          <div className="mb-2 self-start text-[10px] font-mono uppercase tracking-wider text-zinc-400">
            5D Homeostatic Equilibrium
          </div>
          <SomaRadarChart
            data={{
              epistemic_hunger: telemetry.epistemic_hunger,
              computational_fatigue: telemetry.computational_fatigue,
              coherence_strain: telemetry.coherence_strain,
              goal_tension: telemetry.goal_tension,
              threat_sensitivity: telemetry.threat_sensitivity
            }}
            size={260}
          />
        </div>

        {/* Middle Column: 3D PAD Space & Allostatic Load */}
        <div className="flex flex-col rounded-xl border border-white/8 bg-white/[0.02] p-4">
          <PadVectorReadout
            valence={telemetry.valence}
            arousal={telemetry.arousal}
            dominance={telemetry.dominance}
            allostaticLoad={telemetry.allostatic_load}
            activeMode={telemetry.active_mode}
          />
        </div>

        {/* Right Column: Neuromodulator Gauges & LLM Hyperparameters */}
        <div className="flex flex-col rounded-xl border border-white/8 bg-white/[0.02] p-4">
          <NeuromodulatorGauges
            data={{
              dopamine: telemetry.dopamine,
              serotonin: telemetry.serotonin,
              noradrenaline: telemetry.noradrenaline,
              acetylcholine: telemetry.acetylcholine,
              cortisol: telemetry.cortisol,
              temperature: telemetry.temperature,
              top_p: telemetry.top_p,
              min_p: telemetry.min_p,
              repetition_penalty: telemetry.repetition_penalty,
              reasoning_budget: telemetry.reasoning_budget
            }}
          />
        </div>
      </div>

      {/* Bottom Context Tag & Invariant Bar */}
      <div className="flex flex-wrap items-center justify-between border-t border-white/8 bg-black/40 px-6 py-2.5 text-[10px] font-mono text-zinc-400">
        <div className="flex items-center gap-2">
          <span className="text-zinc-500 uppercase">Context Tag:</span>
          <code className="rounded bg-white/5 px-2 py-0.5 text-zinc-300 select-all" data-testid="soma-tag">
            {telemetry.soma_tag}
          </code>
        </div>
        <div className="flex items-center gap-4 text-zinc-500 text-[9px]">
          <span>INV-CORE-01: Zero Prompt Invalidation</span>
          <span>•</span>
          <span>INV-IIT-01: Cold Iron Tripwire (v &gt; 0.15 | L &gt; 0.85)</span>
        </div>
      </div>
    </div>
  )
}
