import { useStore } from '@nanostores/react'
import type { ComponentProps } from 'react'

import { Tip } from '@/components/ui/tooltip'
import { cn } from '@/lib/utils'
import { $somaTelemetry, toggleSomaDrawer } from '@/store/soma-telemetry'

export interface ProfilePillProps extends ComponentProps<'button'> {
  name?: string
}

export function ProfilePill({ name = 'PAUL', className, ...props }: ProfilePillProps) {
  const telem = useStore($somaTelemetry)
  const mode = telem.active_mode || 'DEFAULT'

  let dotColor = 'bg-emerald-400'

  if (telem.cold_iron_tripped || mode === 'CRISIS') {
    dotColor = 'bg-red-500 animate-ping'
  } else if (mode === 'SEEK') {
    dotColor = 'bg-cyan-400'
  } else if (mode === 'FATIGUE') {
    dotColor = 'bg-amber-400'
  }

  return (
    <Tip label={`Sovereign Companion: ${name} • Mode: ${mode}`}>
      <button
        className={cn(
          'inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.04] px-2.5 py-1 text-xs font-medium text-[#F8E9D4] backdrop-blur-md transition-all duration-200 hover:border-white/[0.16] hover:bg-white/[0.08] focus:outline-none app-region-no-drag',
          className
        )}
        onClick={() => toggleSomaDrawer()}
        type="button"
        {...props}
      >
        <span className={cn('size-1.5 rounded-full shadow-[0_0_6px_currentColor]', dotColor)} />
        <span className="tracking-wide font-mono text-[11px]">{name}</span>
        <span className="text-[10px] text-white/40 uppercase font-sans">({mode.toLowerCase()})</span>
      </button>
    </Tip>
  )
}
