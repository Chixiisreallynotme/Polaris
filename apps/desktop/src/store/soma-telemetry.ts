import { atom } from 'nanostores'

export interface SomaTelemetryData {
  valence: number
  arousal: number
  dominance: number
  allostatic_load: number
  active_mode: 'DEFAULT' | 'SEEK' | 'FATIGUE' | 'CRISIS' | string
  tick_hz: number
  epistemic_hunger: number
  computational_fatigue: number
  coherence_strain: number
  goal_tension: number
  threat_sensitivity: number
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
  soma_tag: string
  cold_iron_tripped?: boolean
  last_tick?: number
}

export const INITIAL_SOMA_TELEMETRY: SomaTelemetryData = {
  valence: 0.20,
  arousal: 0.35,
  dominance: 0.50,
  allostatic_load: 0.05,
  active_mode: 'DEFAULT',
  tick_hz: 20.0,
  epistemic_hunger: 0.20,
  computational_fatigue: 0.05,
  coherence_strain: 0.10,
  goal_tension: 0.15,
  threat_sensitivity: 0.05,
  dopamine: 0.55,
  serotonin: 0.55,
  noradrenaline: 0.30,
  acetylcholine: 0.60,
  cortisol: 0.12,
  temperature: 0.65,
  top_p: 0.95,
  min_p: 0.05,
  repetition_penalty: 1.05,
  reasoning_budget: 4096,
  soma_tag: '[SOMA:V+0.20|A0.35|D+0.50|L0.05|M:DEFAULT]',
  cold_iron_tripped: false
}

export const $somaTelemetry = atom<SomaTelemetryData>(INITIAL_SOMA_TELEMETRY)
export const $somaDrawerOpen = atom<boolean>(false)

export function updateSomaTelemetry(data: Partial<SomaTelemetryData>) {
  $somaTelemetry.set({ ...$somaTelemetry.get(), ...data })
}

export function toggleSomaDrawer() {
  $somaDrawerOpen.set(!$somaDrawerOpen.get())
}

export function openSomaDrawer() {
  $somaDrawerOpen.set(true)
}

export function closeSomaDrawer() {
  $somaDrawerOpen.set(false)
}

export function resetColdIron() {
  const current = $somaTelemetry.get()
  $somaTelemetry.set({
    ...current,
    cold_iron_tripped: false,
    allostatic_load: Math.min(0.20, current.allostatic_load)
  })
}

export function handleSomaTelemetryGatewayEvent(event: { type?: string; payload?: unknown }): boolean {
  if (event.type === 'soma.telemetry' && event.payload && typeof event.payload === 'object') {
    updateSomaTelemetry(event.payload as Partial<SomaTelemetryData>)
    return true
  }
  return false
}
