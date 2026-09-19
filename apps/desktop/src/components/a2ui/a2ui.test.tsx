import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { BentoCell, BentoGrid } from './bento-grid'
import { EmergencyTriageHUD } from './emergency-triage-hud'

describe('Declarative A2UI Primitives', () => {
  it('renders BentoGrid with custom columns, gaps, and responsive BentoCells', () => {
    render(
      <BentoGrid columns={12} gap="lg">
        <BentoCell colSpan={8} title="Radar HUD" subtitle="Epistemic interoception">
          <div data-testid="child-1">Radar Content</div>
        </BentoCell>
        <BentoCell colSpan={4} title="Actions" badge={<span>Active</span>}>
          <div data-testid="child-2">Actions Content</div>
        </BentoCell>
      </BentoGrid>
    )

    const grid = screen.getByTestId('bento-grid')
    expect(grid.className).toContain('grid-cols-12')
    expect(grid.className).toContain('gap-6')

    expect(screen.getByText('Radar HUD')).toBeDefined()
    expect(screen.getByText('Epistemic interoception')).toBeDefined()
    expect(screen.getByTestId('child-1')).toBeDefined()
    expect(screen.getByTestId('child-2')).toBeDefined()
  })

  it('renders EmergencyTriageHUD with threat indicators and triggers kill switch', () => {
    const handleDisengage = vi.fn()
    const handleDismiss = vi.fn()

    render(
      <EmergencyTriageHUD
        threatLevel={0.92}
        stateVelocity={0.21}
        errorSummary="Adversarial prompt injection attempt detected on sensory ingress."
        coldIronTripped={true}
        onDisengage={handleDisengage}
        onDismiss={handleDismiss}
      />
    )

    expect(screen.getByTestId('emergency-triage-hud')).toBeDefined()
    expect(screen.getByText('92.0%')).toBeDefined()
    expect(screen.getByText('0.210')).toBeDefined()
    expect(screen.getByText('SEVERED / STOIC')).toBeDefined()
    expect(screen.getByTestId('error-summary').textContent).toContain('Adversarial prompt injection')

    const killBtn = screen.getByTestId('kill-switch-btn')
    fireEvent.click(killBtn)
    expect(handleDisengage).toHaveBeenCalledTimes(1)

    const dismissBtn = screen.getByRole('button', { name: /Dismiss Triage HUD/i })
    fireEvent.click(dismissBtn)
    expect(handleDismiss).toHaveBeenCalledTimes(1)
  })
})
