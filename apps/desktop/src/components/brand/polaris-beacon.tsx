import { useStore } from '@nanostores/react'
import { type ComponentProps } from 'react'

import { Tip } from '@/components/ui/tooltip'
import { cn } from '@/lib/utils'
import { $somaDrawerOpen, $somaTelemetry, toggleSomaDrawer } from '@/store/soma-telemetry'

import { PolarisStar } from './polaris-star'

export interface PolarisBeaconProps extends ComponentProps<'button'> {
  size?: number
}

export function PolarisBeacon({ size = 20, className, ...props }: PolarisBeaconProps) {
  const telem = useStore($somaTelemetry)
  const isDrawerOpen = useStore($somaDrawerOpen)

  // Mode-dependent styling and glow
  const mode = telem.active_mode || 'DEFAULT'
  const isCrisis = mode === 'CRISIS' || telem.cold_iron_tripped
  const isSeek = mode === 'SEEK'
  const isFatigue = mode === 'FATIGUE'

  let glowColor = '#00F0FF'
  let ringColor = 'border-cyan-400/30'
  let pulseDuration = '3s'

  if (isCrisis) {
    glowColor = '#EF4444'
    ringColor = 'border-red-500/60'
    pulseDuration = '1.2s'
  } else if (isSeek) {
    glowColor = '#F59E0B'
    ringColor = 'border-amber-400/40'
    pulseDuration = '2s'
  } else if (isFatigue) {
    glowColor = '#94A3B8'
    ringColor = 'border-slate-500/30'
    pulseDuration = '4s'
  }

  const tooltipText = `Polaris (PAUL) • ${mode} • SOMA Interoception [V: ${(telem.valence >= 0 ? '+' : '') + telem.valence.toFixed(2)} | A: ${telem.arousal.toFixed(2)}]`

  return (
    <Tip label={tooltipText}>
      <button
        aria-label="Toggle Polaris Interoceptive Cockpit"
        className={cn(
          'group relative inline-flex items-center justify-center rounded-full p-1.5 transition-all duration-300 focus:outline-none app-region-no-drag',
          isDrawerOpen ? 'bg-cyan-950/40 ring-1 ring-cyan-400/50' : 'hover:bg-white/5',
          className
        )}
        onClick={() => toggleSomaDrawer()}
        style={{ '--beacon-pulse-duration': pulseDuration } as React.CSSProperties}
        type="button"
        {...props}
      >
        {/* Breathing aura ring */}
        <span
          className={cn(
            'absolute inset-0 rounded-full border animate-pulse opacity-40 transition-colors duration-500',
            ringColor
          )}
          style={{ animationDuration: pulseDuration }}
        />

        {/* 8-Point Rounded Star */}
        <PolarisStar
          className="relative z-10 transition-transform duration-300 group-hover:scale-110 group-active:scale-95"
          fill="#F8E9D4"
          glow
          glowColor={glowColor}
          size={size}
        />
      </button>
    </Tip>
  )
}
