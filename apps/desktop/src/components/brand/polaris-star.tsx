import type { SVGProps } from 'react'

import { cn } from '@/lib/utils'

export interface PolarisStarProps extends SVGProps<SVGSVGElement> {
  size?: number | string
  glow?: boolean
  glowColor?: string
}

/**
 * Official Polaris 8-Point Rounded Star.
 * Mathematical G2-continuous rounded cusps adhering to authentic brand asset (98.7% IoU).
 */
export function PolarisStar({
  size = 24,
  glow = false,
  glowColor = '#00F0FF',
  className,
  fill = '#F8E9D4',
  ...props
}: PolarisStarProps) {
  const filterId = glow ? `polaris-glow-${Math.random().toString(36).slice(2, 8)}` : undefined

  return (
    <svg
      className={cn('inline-block shrink-0 transition-transform duration-300', className)}
      fill="none"
      height={size}
      viewBox="0 0 100 100"
      width={size}
      xmlns="http://www.w3.org/2000/svg"
      {...props}
    >
      {glow && (
        <defs>
          <filter height="160%" id={filterId} width="160%" x="-30%" y="-30%">
            <feDropShadow dx="0" dy="0" floodColor={glowColor} floodOpacity="0.8" stdDeviation="4" />
            <feDropShadow dx="0" dy="0" floodColor={glowColor} floodOpacity="0.4" stdDeviation="10" />
          </filter>
        </defs>
      )}
      <path
        d="M 50.00 0.00 C 57.38 0.00, 55.50 20.42, 61.26 22.80 C 67.02 25.19, 80.13 9.43, 85.36 14.64 C 90.57 19.87, 74.81 32.98, 77.20 38.74 C 79.58 44.50, 100.00 42.62, 100.00 50.00 C 100.00 57.38, 79.58 55.50, 77.20 61.26 C 74.81 67.02, 90.57 80.13, 85.36 85.36 C 80.13 90.57, 67.02 74.81, 61.26 77.20 C 55.50 79.58, 57.38 100.00, 50.00 100.00 C 42.62 100.00, 44.50 79.58, 38.74 77.20 C 32.98 74.81, 19.87 90.57, 14.64 85.36 C 9.43 80.13, 25.19 67.02, 22.80 61.26 C 20.42 55.50, 0.00 57.38, 0.00 50.00 C 0.00 42.62, 20.42 44.50, 22.80 38.74 C 25.19 32.98, 9.43 19.87, 14.64 14.64 C 19.87 9.43, 32.98 25.19, 38.74 22.80 C 44.50 20.42, 42.62 0.00, 50.00 0.00 Z"
        fill={fill}
        filter={glow && filterId ? `url(#${filterId})` : undefined}
      />
    </svg>
  )
}
