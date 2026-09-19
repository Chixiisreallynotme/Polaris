import React, { type ComponentProps, type ReactNode } from 'react'

export interface BentoGridProps extends ComponentProps<'div'> {
  children: ReactNode
  columns?: 12 | 6 | 4 | 3
  gap?: 'sm' | 'md' | 'lg'
  className?: string
}

export interface BentoCellProps extends Omit<ComponentProps<'div'>, 'title'> {
  children: ReactNode
  colSpan?: 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12
  rowSpan?: 1 | 2 | 3 | 4
  title?: ReactNode
  subtitle?: ReactNode
  action?: ReactNode
  badge?: ReactNode
  className?: string
  glow?: boolean
}

const COL_SPAN_CLASSES: Record<number, string> = {
  1: 'col-span-1',
  2: 'col-span-2',
  3: 'col-span-3',
  4: 'col-span-4',
  5: 'col-span-5',
  6: 'col-span-6',
  7: 'col-span-7',
  8: 'col-span-8',
  9: 'col-span-9',
  10: 'col-span-10',
  11: 'col-span-11',
  12: 'col-span-12'
}

const ROW_SPAN_CLASSES: Record<number, string> = {
  1: 'row-span-1',
  2: 'row-span-2',
  3: 'row-span-3',
  4: 'row-span-4'
}

const GAP_CLASSES: Record<string, string> = {
  sm: 'gap-3',
  md: 'gap-4',
  lg: 'gap-6'
}

export function BentoGrid({
  children,
  columns = 12,
  gap = 'md',
  className = '',
  ...rest
}: BentoGridProps) {
  const gridColsClass = columns === 12
    ? 'grid-cols-12'
    : columns === 6
    ? 'grid-cols-6'
    : columns === 4
    ? 'grid-cols-4'
    : 'grid-cols-3'

  return (
    <div
      className={`grid w-full ${gridColsClass} ${GAP_CLASSES[gap]} ${className}`}
      data-testid="bento-grid"
      {...rest}
    >
      {children}
    </div>
  )
}

export function BentoCell({
  children,
  colSpan = 12,
  rowSpan = 1,
  title,
  subtitle,
  action,
  badge,
  className = '',
  glow = false,
  ...rest
}: BentoCellProps) {
  const colClass = COL_SPAN_CLASSES[colSpan] || 'col-span-12'
  const rowClass = ROW_SPAN_CLASSES[rowSpan] || 'row-span-1'

  return (
    <div
      className={`relative flex flex-col overflow-hidden rounded-2xl border border-white/8 bg-white/[0.025] p-5 shadow-sm backdrop-blur-xl transition-all duration-200 hover:border-white/16 hover:bg-white/[0.04] ${colClass} ${rowClass} ${
        glow ? 'shadow-[0_0_30px_rgba(248,233,212,0.06)]' : ''
      } ${className}`}
      data-testid="bento-cell"
      {...rest}
    >
      {/* Header if title, badge or action provided */}
      {(title || subtitle || action || badge) && (
        <div className="mb-4 flex items-start justify-between gap-2 border-b border-white/6 pb-3">
          <div className="flex flex-col">
            <div className="flex items-center gap-2">
              {typeof title === 'string' ? (
                <h3 className="font-mono text-xs font-bold uppercase tracking-wider text-[#F8E9D4]">
                  {title}
                </h3>
              ) : (
                title
              )}
              {badge}
            </div>
            {subtitle && (
              <p className="mt-0.5 text-[11px] text-zinc-400 font-sans">
                {subtitle}
              </p>
            )}
          </div>
          {action && <div className="shrink-0">{action}</div>}
        </div>
      )}

      {/* Main Cell Content */}
      <div className="flex-1 min-h-0 w-full flex flex-col">
        {children}
      </div>
    </div>
  )
}
