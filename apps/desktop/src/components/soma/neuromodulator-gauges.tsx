import React from 'react'

export interface NeuromodulatorData {
  dopamine: number
  serotonin: number
  noradrenaline: number
  acetylcholine: number
  cortisol: number
  temperature: number
  top_p: number
  min_p: number
  repetition_penalty: number
  reasoning_budget: number
}

interface NeuromodulatorGaugesProps {
  data: NeuromodulatorData
  className?: string
}

const NEURO_CONFIG = [
  {
    key: 'dopamine',
    symbol: 'DA',
    name: 'Dopamine',
    desc: 'Exploration / Reward Drive',
    color: '#38bdf8',
    baseline: 0.55
  },
  {
    key: 'serotonin',
    symbol: '5-HT',
    name: 'Serotonin',
    desc: 'Behavioral Inhibition',
    color: '#34d399',
    baseline: 0.55
  },
  {
    key: 'noradrenaline',
    symbol: 'NA',
    name: 'Noradrenaline',
    desc: 'Vigilance / Arousal Gain',
    color: '#fbbf24',
    baseline: 0.3
  },
  {
    key: 'acetylcholine',
    symbol: 'ACh',
    name: 'Acetylcholine',
    desc: 'Epistemic Precision Weight',
    color: '#818cf8',
    baseline: 0.6
  },
  {
    key: 'cortisol',
    symbol: 'CORT',
    name: 'Cortisol',
    desc: 'Allostatic Strain / Threat',
    color: '#f43f5e',
    baseline: 0.12
  }
] as const

export function NeuromodulatorGauges({ data, className = '' }: NeuromodulatorGaugesProps) {
  return (
    <div className={`flex flex-col gap-4 select-none ${className}`} data-testid="neuromodulator-gauges">
      {/* 5 Neuromodulators */}
      <div className="flex flex-col gap-2.5">
        <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-zinc-400">
          <span>Monoaminergic Kinetics</span>
          <span className="text-zinc-500">18-ODE Biophysical</span>
        </div>

        <div className="flex flex-col gap-2 rounded-lg border border-white/8 bg-white/[0.02] p-2.5">
          {NEURO_CONFIG.map(item => {
            const rawVal = data[item.key as keyof NeuromodulatorData] ?? item.baseline
            const pct = Math.max(0, Math.min(100, rawVal * 100))
            const baselinePct = item.baseline * 100

            return (
              <div className="flex flex-col gap-1" key={item.key}>
                <div className="flex items-center justify-between text-[10px] font-mono">
                  <div className="flex items-center gap-1.5">
                    <span className="font-bold text-zinc-200" style={{ color: item.color }}>
                      {item.symbol}
                    </span>
                    <span className="text-zinc-400">{item.name}</span>
                  </div>
                  <span className="font-bold text-[#F8E9D4]">{rawVal.toFixed(2)}</span>
                </div>
                <div className="relative h-1.5 w-full rounded-full bg-black/40 overflow-hidden">
                  {/* Baseline tick */}
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-white/30 z-10"
                    style={{ left: `${baselinePct}%` }}
                    title={`Baseline (${item.baseline})`}
                  />
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${pct}%`,
                      backgroundColor: item.color
                    }}
                  />
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {/* Hyperparameter Steering Readout */}
      <div className="flex flex-col gap-2">
        <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-zinc-400">
          <span>LLM Hyperparameter Steering</span>
          <span className="text-emerald-400/90 font-semibold">Continuous</span>
        </div>

        <div className="grid grid-cols-2 gap-2 text-xs font-mono">
          <div className="flex flex-col rounded-lg border border-white/8 bg-white/[0.03] p-2">
            <span className="text-[9px] text-zinc-500 uppercase">Temperature</span>
            <span className="font-bold text-[#F8E9D4] text-sm" data-testid="param-temperature">
              {data.temperature.toFixed(2)}
            </span>
            <span className="text-[8px] text-zinc-500">[0.10, 1.20] Yerkes-Dodson</span>
          </div>

          <div className="flex flex-col rounded-lg border border-white/8 bg-white/[0.03] p-2">
            <span className="text-[9px] text-zinc-500 uppercase">Top-P / Min-P</span>
            <div className="flex items-baseline gap-1.5">
              <span className="font-bold text-[#F8E9D4] text-sm">{data.top_p.toFixed(2)}</span>
              <span className="text-zinc-500 text-[10px]">/</span>
              <span className="font-bold text-sky-300 text-sm">{data.min_p.toFixed(2)}</span>
            </div>
            <span className="text-[8px] text-zinc-500">Precision truncation</span>
          </div>

          <div className="flex flex-col rounded-lg border border-white/8 bg-white/[0.03] p-2">
            <span className="text-[9px] text-zinc-500 uppercase">Rep. Penalty</span>
            <span className="font-bold text-[#F8E9D4] text-sm">{data.repetition_penalty.toFixed(2)}</span>
            <span className="text-[8px] text-zinc-500">[1.00, 1.60] Striatal D2</span>
          </div>

          <div className="flex flex-col rounded-lg border border-white/8 bg-white/[0.03] p-2">
            <span className="text-[9px] text-zinc-500 uppercase">Thinking Budget</span>
            <span className="font-bold text-amber-300 text-sm">
              {data.reasoning_budget.toLocaleString()} <span className="text-[9px] font-normal text-zinc-400">tok</span>
            </span>
            <span className="text-[8px] text-zinc-500">Allostatic test-compute</span>
          </div>
        </div>
      </div>
    </div>
  )
}
