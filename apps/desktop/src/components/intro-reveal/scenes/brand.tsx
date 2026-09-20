import type { ComponentProps } from 'react'

import { PolarisStar } from '@/components/brand/polaris-star'

interface BrandCloseProps extends ComponentProps<'div'> {}

export function BrandClose({ ref }: BrandCloseProps) {
  return (
    <div
      className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-[3.2vmin] opacity-0"
      ref={ref}
      style={{ willChange: 'transform, opacity' }}
    >
      <div className="relative flex items-center justify-center">
        <PolarisStar
          className="animate-polaris-breathe"
          fill="#F8E9D4"
          glow
          glowColor="#00F0FF"
          size="28vmin"
        />
      </div>
      <div className="flex flex-col items-center gap-[1.6vmin]">
        <h1
          className="text-[10.2vmin] leading-none uppercase text-white/95"
          style={{
            fontFamily: "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Inter', sans-serif",
            fontWeight: 700,
            letterSpacing: '0.24em',
            textShadow: '0 2px 24px rgba(0,0,0,0.45)'
          }}
        >
          Polaris
        </h1>
        <p
          className="text-[2vmin] uppercase tracking-[0.32em] text-white/60"
          style={{ fontFamily: "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', sans-serif" }}
        >
          Sovereign Autonomous Companion
        </p>
      </div>
    </div>
  )
}
