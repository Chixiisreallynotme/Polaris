import React from 'react'

export interface SomaRadarData {
  epistemic_hunger: number
  computational_fatigue: number
  coherence_strain: number
  goal_tension: number
  threat_sensitivity: number
}

interface SomaRadarChartProps {
  data: SomaRadarData
  size?: number
  className?: string
}

const AXIS_CONFIG = [
  { key: 'epistemic_hunger', label: 'Epistemic Hunger', shortLabel: 'Hunger', angle: -Math.PI / 2 },
  { key: 'computational_fatigue', label: 'Comp. Fatigue', shortLabel: 'Fatigue', angle: -Math.PI / 2 + (2 * Math.PI) / 5 },
  { key: 'coherence_strain', label: 'Coherence Strain', shortLabel: 'Strain', angle: -Math.PI / 2 + (4 * Math.PI) / 5 },
  { key: 'goal_tension', label: 'Goal Tension', shortLabel: 'Tension', angle: -Math.PI / 2 + (6 * Math.PI) / 5 },
  { key: 'threat_sensitivity', label: 'Threat Sens.', shortLabel: 'Threat', angle: -Math.PI / 2 + (8 * Math.PI) / 5 }
] as const

export function SomaRadarChart({ data, size = 280, className = '' }: SomaRadarChartProps) {
  const cx = size / 2
  const cy = size / 2
  const r = size * 0.36

  // Detect if any axis exceeds the 0.80 safety threshold
  const isTripwireNear = Object.values(data).some(val => typeof val === 'number' && val >= 0.80)

  // Compute polygon points for concentric guide rings
  const getRingPoints = (fraction: number) => {
    return AXIS_CONFIG.map(axis => {
      const x = cx + r * fraction * Math.cos(axis.angle)
      const y = cy + r * fraction * Math.sin(axis.angle)
      return `${x.toFixed(1)},${y.toFixed(1)}`
    }).join(' ')
  }

  // Compute active data polygon points
  const dataPoints = AXIS_CONFIG.map(axis => {
    const rawVal = data[axis.key as keyof SomaRadarData] ?? 0
    const clampedVal = Math.max(0.02, Math.min(1.0, rawVal))
    const x = cx + r * clampedVal * Math.cos(axis.angle)
    const y = cy + r * clampedVal * Math.sin(axis.angle)
    return { x, y, val: clampedVal }
  })

  const polygonPath = dataPoints.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')

  const fillColor = isTripwireNear
    ? 'rgba(244, 63, 94, 0.22)'
    : 'rgba(248, 233, 212, 0.16)'

  const strokeColor = isTripwireNear ? '#f43f5e' : '#F8E9D4'

  return (
    <div className={`relative flex flex-col items-center select-none ${className}`} data-testid="soma-radar-chart">
      <svg
        width={size}
        height={size}
        viewBox={`0 0 ${size} ${size}`}
        className="overflow-visible"
        aria-label="5D SOMA Homeostatic Radar HUD"
      >
        <defs>
          <filter id="radar-glow" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="3" result="blur" />
            <feComposite in="SourceGraphic" in2="blur" operator="over" />
          </filter>
        </defs>

        {/* Concentric grid rings */}
        {[0.25, 0.50, 0.75, 1.0].map(fraction => (
          <polygon
            key={fraction}
            points={getRingPoints(fraction)}
            fill="none"
            stroke="rgba(255, 255, 255, 0.08)"
            strokeWidth="1"
          />
        ))}

        {/* 0.80 Cold Iron Tripwire Perimeter Ring */}
        <polygon
          points={getRingPoints(0.80)}
          fill="none"
          stroke={isTripwireNear ? 'rgba(244, 63, 94, 0.6)' : 'rgba(245, 158, 11, 0.4)'}
          strokeWidth="1.2"
          strokeDasharray="3 3"
          data-testid="tripwire-ring"
        />

        {/* Axes lines from center */}
        {AXIS_CONFIG.map(axis => {
          const x = cx + r * Math.cos(axis.angle)
          const y = cy + r * Math.sin(axis.angle)
          return (
            <line
              key={axis.key}
              x1={cx}
              y1={cy}
              x2={x}
              y2={y}
              stroke="rgba(255, 255, 255, 0.12)"
              strokeWidth="1"
            />
          )
        })}

        {/* Active Data Polygon */}
        <polygon
          points={polygonPath}
          fill={fillColor}
          stroke={strokeColor}
          strokeWidth="1.8"
          filter="url(#radar-glow)"
          className="transition-all duration-300 ease-out"
        />

        {/* Vertices dots */}
        {dataPoints.map((p, idx) => (
          <circle
            key={idx}
            cx={p.x}
            cy={p.y}
            r="3"
            fill={strokeColor}
            stroke="#0B0D13"
            strokeWidth="1.5"
            className="transition-all duration-300 ease-out"
          />
        ))}

        {/* Perimeter Axis Labels */}
        {AXIS_CONFIG.map(axis => {
          const labelDist = r * 1.28
          const lx = cx + labelDist * Math.cos(axis.angle)
          const ly = cy + labelDist * Math.sin(axis.angle)
          const rawVal = data[axis.key as keyof SomaRadarData] ?? 0
          const pct = Math.round(rawVal * 100)

          let textAnchor: 'middle' | 'start' | 'end' = 'middle'
          if (Math.cos(axis.angle) > 0.3) textAnchor = 'start'
          else if (Math.cos(axis.angle) < -0.3) textAnchor = 'end'

          return (
            <g key={axis.key} transform={`translate(${lx.toFixed(1)}, ${ly.toFixed(1)})`}>
              <text
                textAnchor={textAnchor}
                dominantBaseline="central"
                className="fill-zinc-400 font-mono text-[10px] font-medium tracking-tight"
              >
                {axis.shortLabel}
                <tspan className={rawVal >= 0.8 ? 'fill-rose-400 font-bold' : 'fill-zinc-300'}>
                  {` ${pct}%`}
                </tspan>
              </text>
            </g>
          )
        })}
      </svg>
      <div className="mt-1 flex items-center gap-1.5 text-[9px] font-mono text-zinc-500">
        <span className="inline-block h-1.5 w-1.5 rounded-full bg-amber-400/80" />
        <span>0.80 Cold Iron boundary</span>
      </div>
    </div>
  )
}
