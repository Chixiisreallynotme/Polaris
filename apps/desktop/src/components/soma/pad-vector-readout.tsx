import React from 'react'

export interface PadVectorProps {
  valence: number
  arousal: number
  dominance: number
  allostaticLoad: number
  activeMode?: string
  className?: string
}

export function classifyPadState(v: number, a: number, d: number, load: number, mode?: string): string {
  if (mode === 'CRISIS' || load > 0.85) {
    return 'Allostatic Shock / Cold Iron Defense'
  }
  if (v >= 0.2 && a >= 0.35 && d >= 0.3) {
    return 'Curious Exploration / High Agency'
  }
  if (v >= 0.1 && a < 0.35 && d >= 0.2) {
    return 'Stoic Focus / Equilibrium'
  }
  if (v < -0.15 && a >= 0.5) {
    return 'Vigilant Threat Assessment'
  }
  if (a < 0.2 || mode === 'FATIGUE') {
    return 'Computational Satiety / Relaxation'
  }
  if (d < 0.1) {
    return 'Epistemic Uncertainty'
  }
  return 'Homeostatic Steady State'
}

export function PadVectorReadout({
  valence,
  arousal,
  dominance,
  allostaticLoad,
  activeMode = 'DEFAULT',
  className = ''
}: PadVectorProps) {
  const qualitativeState = classifyPadState(valence, arousal, dominance, allostaticLoad, activeMode)
  const isHighLoad = allostaticLoad >= 0.80

  const formatSigned = (num: number) => {
    const val = Number.isFinite(num) ? num : 0
    return `${val >= 0 ? '+' : ''}${val.toFixed(2)}`
  }

  return (
    <div className={`flex flex-col gap-3.5 select-none ${className}`} data-testid="pad-vector-readout">
      {/* Header with qualitative state */}
      <div className="flex items-center justify-between">
        <div className="flex flex-col">
          <span className="text-[10px] font-mono uppercase tracking-wider text-zinc-400">Interoceptive Stance</span>
          <span className="text-xs font-semibold tracking-tight text-[#F8E9D4]">{qualitativeState}</span>
        </div>
        <span
          className={`rounded-full px-2 py-0.5 font-mono text-[9px] font-bold uppercase tracking-wider ${
            activeMode === 'CRISIS'
              ? 'bg-rose-500/20 text-rose-300 border border-rose-500/40'
              : activeMode === 'SEEK'
              ? 'bg-sky-500/20 text-sky-300 border border-sky-500/40'
              : activeMode === 'FATIGUE'
              ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
              : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
          }`}
        >
          {activeMode}
        </span>
      </div>

      {/* 3D PAD Metric Cards */}
      <div className="grid grid-cols-3 gap-2">
        {/* Valence (-1 to +1) */}
        <div className="flex flex-col rounded-lg border border-white/8 bg-white/[0.03] p-2.5 backdrop-blur-md">
          <div className="flex items-center justify-between text-[10px] font-mono text-zinc-400">
            <span>Valence</span>
            <span className="text-zinc-500">[-1, 1]</span>
          </div>
          <div className="my-1 font-mono text-base font-bold text-[#F8E9D4]" data-testid="pad-valence">
            {formatSigned(valence)}
          </div>
          {/* Bipolar center gauge */}
          <div className="relative h-1.5 w-full rounded-full bg-black/40 overflow-hidden">
            <div className="absolute top-0 bottom-0 left-1/2 w-0.5 bg-white/20 -translate-x-1/2" />
            <div
              className={`absolute top-0 bottom-0 transition-all duration-300 ${
                valence >= 0 ? 'bg-sky-400 left-1/2' : 'bg-rose-400 right-1/2'
              }`}
              style={{
                width: `${Math.min(50, Math.abs(valence) * 50)}%`
              }}
            />
          </div>
          <span className="mt-1 text-[9px] text-zinc-500">Hedonic Tone</span>
        </div>

        {/* Arousal (0 to 1) */}
        <div className="flex flex-col rounded-lg border border-white/8 bg-white/[0.03] p-2.5 backdrop-blur-md">
          <div className="flex items-center justify-between text-[10px] font-mono text-zinc-400">
            <span>Arousal</span>
            <span className="text-zinc-500">[0, 1]</span>
          </div>
          <div className="my-1 font-mono text-base font-bold text-[#F8E9D4]" data-testid="pad-arousal">
            {arousal.toFixed(2)}
          </div>
          {/* Unipolar gauge */}
          <div className="relative h-1.5 w-full rounded-full bg-black/40 overflow-hidden">
            <div
              className="h-full bg-amber-400 transition-all duration-300"
              style={{ width: `${Math.max(0, Math.min(100, arousal * 100))}%` }}
            />
          </div>
          <span className="mt-1 text-[9px] text-zinc-500">Vigilance / Energy</span>
        </div>

        {/* Dominance (-1 to +1) */}
        <div className="flex flex-col rounded-lg border border-white/8 bg-white/[0.03] p-2.5 backdrop-blur-md">
          <div className="flex items-center justify-between text-[10px] font-mono text-zinc-400">
            <span>Dominance</span>
            <span className="text-zinc-500">[-1, 1]</span>
          </div>
          <div className="my-1 font-mono text-base font-bold text-[#F8E9D4]" data-testid="pad-dominance">
            {formatSigned(dominance)}
          </div>
          {/* Bipolar center gauge */}
          <div className="relative h-1.5 w-full rounded-full bg-black/40 overflow-hidden">
            <div className="absolute top-0 bottom-0 left-1/2 w-0.5 bg-white/20 -translate-x-1/2" />
            <div
              className={`absolute top-0 bottom-0 transition-all duration-300 ${
                dominance >= 0 ? 'bg-indigo-400 left-1/2' : 'bg-orange-400 right-1/2'
              }`}
              style={{
                width: `${Math.min(50, Math.abs(dominance) * 50)}%`
              }}
            />
          </div>
          <span className="mt-1 text-[9px] text-zinc-500">Agency / Control</span>
        </div>
      </div>

      {/* Allostatic Load Bar */}
      <div className="flex flex-col rounded-lg border border-white/8 bg-white/[0.02] p-2.5">
        <div className="flex items-center justify-between text-[10px] font-mono">
          <span className="text-zinc-400">Allostatic Load (Accumulated Wear)</span>
          <span className={`font-bold ${isHighLoad ? 'text-rose-400' : 'text-zinc-300'}`}>
            {(allostaticLoad * 100).toFixed(1)}%
          </span>
        </div>
        <div className="relative mt-2 h-2 w-full rounded-full bg-black/50 overflow-hidden">
          {/* 0.85 Cold Iron tripwire marker */}
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-rose-500 z-10"
            style={{ left: '85%' }}
            title="Cold Iron Tripwire Threshold (0.85)"
          />
          <div
            className={`h-full transition-all duration-300 ${
              isHighLoad
                ? 'bg-rose-500'
                : allostaticLoad > 0.5
                ? 'bg-amber-400'
                : 'bg-emerald-400'
            }`}
            style={{ width: `${Math.min(100, Math.max(0, allostaticLoad * 100))}%` }}
          />
        </div>
        <div className="mt-1.5 flex items-center justify-between text-[9px] font-mono text-zinc-500">
          <span>Baseline (0.05)</span>
          <span className="text-rose-400/90">Tripwire Limit (0.85)</span>
        </div>
      </div>
    </div>
  )
}
