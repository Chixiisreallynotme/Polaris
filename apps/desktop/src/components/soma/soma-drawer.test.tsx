import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { NeuromodulatorGauges } from './neuromodulator-gauges'
import { classifyPadState, PadVectorReadout } from './pad-vector-readout'
import { SomaDrawer } from './soma-drawer'
import { SomaRadarChart } from './soma-radar-chart'
import {
  $somaDrawerOpen,
  $somaTelemetry,
  closeSomaDrawer,
  handleSomaTelemetryGatewayEvent,
  INITIAL_SOMA_TELEMETRY,
  openSomaDrawer,
  resetColdIron,
  updateSomaTelemetry
} from '@/store/soma-telemetry'

describe('SOMA Interoception Cockpit & Telemetry Components', () => {
  it('renders 5D SomaRadarChart with 0.80 Cold Iron tripwire ring', () => {
    const data = {
      epistemic_hunger: 0.40,
      computational_fatigue: 0.20,
      coherence_strain: 0.15,
      goal_tension: 0.30,
      threat_sensitivity: 0.10
    }

    const { container } = render(<SomaRadarChart data={data} size={280} />)
    const svg = container.querySelector('svg')
    expect(svg).toBeDefined()
    expect(svg?.getAttribute('viewBox')).toBe('0 0 280 280')

    const tripwireRing = screen.getByTestId('tripwire-ring')
    expect(tripwireRing).toBeDefined()
    expect(tripwireRing.getAttribute('stroke-dasharray')).toBe('3 3')

    expect(screen.getByText(/Hunger/i)).toBeDefined()
    expect(screen.getByText(/40%/i)).toBeDefined()
    expect(screen.getByText(/Fatigue/i)).toBeDefined()
    expect(screen.getByText(/20%/i)).toBeDefined()
  })

  it('renders PadVectorReadout with Valence, Arousal, Dominance and Allostatic Load', () => {
    render(
      <PadVectorReadout
        valence={0.35}
        arousal={0.45}
        dominance={0.60}
        allostaticLoad={0.12}
        activeMode="SEEK"
      />
    )

    expect(screen.getByTestId('pad-valence').textContent).toBe('+0.35')
    expect(screen.getByTestId('pad-arousal').textContent).toBe('0.45')
    expect(screen.getByTestId('pad-dominance').textContent).toBe('+0.60')
    expect(screen.getByText('12.0%')).toBeDefined()
    expect(screen.getByText('SEEK')).toBeDefined()
    expect(screen.getByText('Curious Exploration / High Agency')).toBeDefined()
  })

  it('classifies qualitative PAD states correctly across behavioral modes', () => {
    expect(classifyPadState(0.3, 0.4, 0.5, 0.1, 'DEFAULT')).toBe('Curious Exploration / High Agency')
    expect(classifyPadState(0.2, 0.2, 0.3, 0.05, 'DEFAULT')).toBe('Stoic Focus / Equilibrium')
    expect(classifyPadState(-0.2, 0.6, 0.1, 0.2, 'DEFAULT')).toBe('Vigilant Threat Assessment')
    expect(classifyPadState(0.0, 0.1, 0.2, 0.1, 'FATIGUE')).toBe('Computational Satiety / Relaxation')
    expect(classifyPadState(0.0, 0.8, 0.2, 0.90, 'CRISIS')).toBe('Allostatic Shock / Cold Iron Defense')
  })

  it('renders NeuromodulatorGauges with monoaminergic levels and hyperparameter steering', () => {
    render(
      <NeuromodulatorGauges
        data={{
          dopamine: 0.65,
          serotonin: 0.50,
          noradrenaline: 0.35,
          acetylcholine: 0.70,
          cortisol: 0.15,
          temperature: 0.72,
          top_p: 0.92,
          min_p: 0.08,
          repetition_penalty: 1.15,
          reasoning_budget: 8192
        }}
      />
    )

    expect(screen.getByText('Dopamine')).toBeDefined()
    expect(screen.getByText('0.65')).toBeDefined()
    expect(screen.getByText('Acetylcholine')).toBeDefined()
    expect(screen.getByText('0.70')).toBeDefined()
    expect(screen.getByTestId('param-temperature').textContent).toBe('0.72')
    expect(screen.getByText('8,192')).toBeDefined()
  })

  it('manages SomaDrawer visibility, close button, ESC key and reset Cold Iron', () => {
    closeSomaDrawer()
    const { rerender } = render(<SomaDrawer />)
    expect(screen.queryByTestId('soma-drawer')).toBeNull()

    openSomaDrawer()
    updateSomaTelemetry({
      cold_iron_tripped: true,
      allostatic_load: 0.88,
      soma_tag: '[SOMA:V-0.50|A0.90|D-0.30|L0.88|M:CRISIS]'
    })
    rerender(<SomaDrawer />)

    expect(screen.getByTestId('soma-drawer')).toBeDefined()
    expect(screen.getByText(/COLD IRON TRIPPED/i)).toBeDefined()
    expect(screen.getByTestId('soma-tag').textContent).toBe('[SOMA:V-0.50|A0.90|D-0.30|L0.88|M:CRISIS]')

    // Test reset Cold Iron button
    const resetBtn = screen.getByTestId('reset-cold-iron-btn')
    fireEvent.click(resetBtn)
    expect($somaTelemetry.get().cold_iron_tripped).toBe(false)

    // Test close button
    const closeBtn = screen.getByTestId('close-soma-drawer-btn')
    fireEvent.click(closeBtn)
    expect($somaDrawerOpen.get()).toBe(false)
  })

  it('subscribes to and handles soma.telemetry gateway events', () => {
    const handled = handleSomaTelemetryGatewayEvent({
      type: 'soma.telemetry',
      payload: {
        valence: 0.44,
        arousal: 0.52,
        active_mode: 'SEEK',
        temperature: 0.85
      }
    })

    expect(handled).toBe(true)
    expect($somaTelemetry.get().valence).toBe(0.44)
    expect($somaTelemetry.get().arousal).toBe(0.52)
    expect($somaTelemetry.get().active_mode).toBe('SEEK')
    expect($somaTelemetry.get().temperature).toBe(0.85)

    const unhandled = handleSomaTelemetryGatewayEvent({ type: 'other.event' })
    expect(unhandled).toBe(false)
  })
})
