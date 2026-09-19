import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { PolarisBeacon } from './polaris-beacon'
import { PolarisStar } from './polaris-star'
import { ProfilePill } from './profile-pill'
import { $somaDrawerOpen, $somaTelemetry, updateSomaTelemetry } from '@/store/soma-telemetry'

describe('Polaris Brand Components', () => {
  it('renders PolarisStar with exact C8 rounded star path and custom size', () => {
    const { container } = render(<PolarisStar size={32} glow glowColor="#00F0FF" />)
    const svg = container.querySelector('svg')
    expect(svg).toBeDefined()
    expect(svg?.getAttribute('width')).toBe('32')
    expect(svg?.getAttribute('height')).toBe('32')
    const path = container.querySelector('path')
    expect(path?.getAttribute('d')).toContain('M 50.00 0.00 C 57.38')
  })

  it('renders PolarisBeacon and toggles soma drawer on click', () => {
    $somaDrawerOpen.set(false)
    updateSomaTelemetry({ active_mode: 'DEFAULT', valence: 0.42, arousal: 0.38 })

    render(<PolarisBeacon size={22} />)
    const button = screen.getByRole('button', { name: /Toggle Polaris Interoceptive Cockpit/i })
    expect(button).toBeDefined()

    fireEvent.click(button)
    expect($somaDrawerOpen.get()).toBe(true)

    fireEvent.click(button)
    expect($somaDrawerOpen.get()).toBe(false)
  })

  it('reflects CRISIS and SEEK modes on PolarisBeacon', () => {
    updateSomaTelemetry({ active_mode: 'CRISIS', cold_iron_tripped: true })
    const { container: crisisContainer } = render(<PolarisBeacon />)
    const pulseRing = crisisContainer.querySelector('.animate-pulse')
    expect(pulseRing?.className).toContain('border-red-500')

    updateSomaTelemetry({ active_mode: 'SEEK', cold_iron_tripped: false })
    const { container: seekContainer } = render(<PolarisBeacon />)
    const seekPulseRing = seekContainer.querySelector('.animate-pulse')
    expect(seekPulseRing?.className).toContain('border-amber-400')
  })

  it('renders ProfilePill with sovereign companion name and mode indicator', () => {
    updateSomaTelemetry({ active_mode: 'DEFAULT' })
    render(<ProfilePill name="PAUL" />)
    expect(screen.getByText('PAUL')).toBeDefined()
    expect(screen.getByText('(default)')).toBeDefined()
  })
})
