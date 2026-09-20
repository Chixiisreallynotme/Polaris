import { fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { Intro } from './intro'
import { $somaDrawerOpen, $somaTelemetry, updateSomaTelemetry } from '@/store/soma-telemetry'
import * as composerFocus from '@/app/chat/composer/focus'

vi.mock('@/app/chat/composer/focus', () => ({
  requestComposerInsert: vi.fn(),
  requestComposerFocus: vi.fn(),
}))

describe('Polaris Chat Empty State (Intro Component)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    $somaDrawerOpen.set(false)
    updateSomaTelemetry({
      active_mode: 'DEFAULT',
      valence: 0.42,
      arousal: 0.38,
      cold_iron_tripped: false,
    })
  })

  it('renders Polaris display title, Paul sovereign companion identity, and PolarisStar mascot', () => {
    const { container } = render(<Intro />)
    
    expect(screen.getByText('POLARIS')).toBeDefined()
    expect(screen.getByText('PAUL — Sovereign Autonomous Companion')).toBeDefined()
    
    // PolarisStar SVG exists
    const starSvg = container.querySelector('svg')
    expect(starSvg).toBeDefined()
    expect(starSvg?.getAttribute('width')).toBe('56')
    expect(starSvg?.getAttribute('height')).toBe('56')
    
    // Absolutely zero Hermes Agent branding
    expect(container.textContent).not.toContain('HERMES AGENT')
    expect(container.textContent).not.toContain('Hermes')
  })

  it('renders SOMA interoceptive stance pill and toggles SOMA drawer on click', () => {
    render(<Intro />)
    
    const pill = screen.getByTitle('Open SOMA Interoceptive Cockpit')
    expect(pill).toBeDefined()
    expect(pill.textContent).toContain('DEFAULT')
    expect(pill.textContent).toContain('V: +0.42')
    expect(pill.textContent).toContain('A: 0.38')
    
    fireEvent.click(pill)
    expect($somaDrawerOpen.get()).toBe(true)
  })

  it('renders 4 obsidian glassmorphism capability chips and clicking triggers composer insertion and focus', () => {
    render(<Intro />)
    
    expect(screen.getByText('System Architecture & SOMA')).toBeDefined()
    expect(screen.getByText('Security & Cybernetic Firewall')).toBeDefined()
    expect(screen.getByText('Theory of Mind & Stylometry')).toBeDefined()
    expect(screen.getByText('Autonomous Mission Loop')).toBeDefined()
    
    // Click on System Architecture chip
    const archChip = screen.getByText('System Architecture & SOMA').closest('button')
    expect(archChip).toBeDefined()
    if (archChip) {
      fireEvent.click(archChip)
      expect(composerFocus.requestComposerInsert).toHaveBeenCalledWith(
        'Analyze the active SOMA homeostatic state, 5D Euler-Maruyama SDEs, and Damasio somatic marker memory reranking.',
        { mode: 'block' }
      )
      expect(composerFocus.requestComposerFocus).toHaveBeenCalledWith('active')
    }
    
    // Click on Autonomous Mission Loop chip
    const missionChip = screen.getByText('Autonomous Mission Loop').closest('button')
    expect(missionChip).toBeDefined()
    if (missionChip) {
      fireEvent.click(missionChip)
      expect(composerFocus.requestComposerInsert).toHaveBeenCalledWith(
        'Engage Ralph autonomous execution loop on active user stories in prd.json.',
        { mode: 'block' }
      )
      expect(composerFocus.requestComposerFocus).toHaveBeenCalledWith('active')
    }
  })
})
