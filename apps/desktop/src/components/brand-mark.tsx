import { PolarisStar } from '@/components/brand/polaris-star'
import { cn } from '@/lib/utils'

// Sovereign Polaris BrandMark: Official 8-point rounded star on Nocturnal Navy squircle tile.
export function BrandMark({ className, ...props }: React.ComponentProps<'span'>) {
  return (
    <span
      className={cn(
        'inline-flex size-14 shrink-0 items-center justify-center overflow-hidden rounded-xl border border-white/10 bg-[#062458] shadow-[0_4px_16px_rgba(0,0,0,0.4)]',
        className
      )}
      {...props}
    >
      <PolarisStar size="65%" fill="#F8E9D4" glow glowColor="#00F0FF" />
    </span>
  )
}

