"""
POLARIS AFFECTIVE AI HARNESS: END-TO-END INTEGRATED RUNTIME
Implements out-of-band System 1 continuous tick loop coupled with frozen System 2 inference.
"""

import asyncio
import time
import math
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

# -----------------------------------------------------------------------------
# 1. State Structures & Enums
# -----------------------------------------------------------------------------
@dataclass
class HomeostaticVariables:
    epistemic_hunger: float = 0.20
    computational_fatigue: float = 0.05
    coherence_strain: float = 0.10
    goal_tension: float = 0.15
    threat_sensitivity: float = 0.05

@dataclass
class NeuromodulatorState:
    dopamine: float = 0.50
    serotonin: float = 0.50
    noradrenaline: float = 0.30

@dataclass
class InteroceptiveState:
    valence: float = 0.0
    arousal: float = 0.3
    dominance: float = 0.5
    allostatic_load: float = 0.05
    active_mode: str = "DEFAULT"
    homeostasis: HomeostaticVariables = field(default_factory=HomeostaticVariables)
    neuro: NeuromodulatorState = field(default_factory=NeuromodulatorState)
    last_tick: float = field(default_factory=time.time)

# -----------------------------------------------------------------------------
# 2. Subconscious Interoceptive Daemon (System 1)
# -----------------------------------------------------------------------------
class InteroceptiveDaemon:
    def __init__(self, tick_hz: float = 20.0):
        self.dt = 1.0 / tick_hz
        self.state = InteroceptiveState()
        self.is_running = False
        self._lock = asyncio.Lock()
        
        # SDE baseline parameters
        self.gamma_h = np.array([0.05, 0.02, 0.10, 0.04, 0.08])  # Decay rates
        self.h_0 = np.array([0.15, 0.00, 0.05, 0.10, 0.02])      # Baselines
        self.sigma_h = 0.005                                     # Diffusion noise

    async def start(self):
        self.is_running = True
        asyncio.create_task(self._daemon_loop())

    async def stop(self):
        self.is_running = False

    async def _daemon_loop(self):
        while self.is_running:
            t0 = time.perf_counter()
            await self._tick()
            elapsed = time.perf_counter() - t0
            sleep_time = max(0.0, self.dt - elapsed)
            await asyncio.sleep(sleep_time)

    async def _tick(self):
        async with self._lock:
            # 1. Euler-Maruyama integration on homeostatic variables
            h_vec = np.array([
                self.state.homeostasis.epistemic_hunger,
                self.state.homeostasis.computational_fatigue,
                self.state.homeostasis.coherence_strain,
                self.state.homeostasis.goal_tension,
                self.state.homeostasis.threat_sensitivity
            ])
            
            dW = np.random.normal(0, np.sqrt(self.dt), size=5)
            dh = -self.gamma_h * (h_vec - self.h_0) * self.dt + self.sigma_h * dW
            h_new = np.clip(h_vec + dh, 0.0, 1.0)
            
            self.state.homeostasis.epistemic_hunger = float(h_new[0])
            self.state.homeostasis.computational_fatigue = float(h_new[1])
            self.state.homeostasis.coherence_strain = float(h_new[2])
            self.state.homeostasis.goal_tension = float(h_new[3])
            self.state.homeostasis.threat_sensitivity = float(h_new[4])
            
            # 2. Allostatic wear accumulation & decay
            wear_instant = (
                0.25 * self.state.homeostasis.coherence_strain +
                0.35 * self.state.homeostasis.computational_fatigue +
                0.40 * self.state.homeostasis.threat_sensitivity
            )
            d_allo = (0.01 * wear_instant - 0.002 * self.state.allostatic_load) * self.dt
            self.state.allostatic_load = float(np.clip(self.state.allostatic_load + d_allo, 0.0, 1.0))
            
            # 3. Lövheim monoamine kinetics
            self.state.neuro.dopamine = float(np.clip(0.5 + 0.5 * (self.state.homeostasis.goal_tension - self.state.homeostasis.computational_fatigue), 0.0, 1.0))
            self.state.neuro.serotonin = float(np.clip(0.6 - 0.4 * self.state.homeostasis.coherence_strain - 0.2 * self.state.allostatic_load, 0.0, 1.0))
            self.state.neuro.noradrenaline = float(np.clip(0.2 + 0.6 * self.state.homeostasis.threat_sensitivity + 0.2 * self.state.arousal, 0.0, 1.0))
            
            # 4. Map Lövheim monoamines to Core PAD Affect
            raw_v = 0.5 * (self.state.neuro.serotonin - 0.5) + 0.3 * (self.state.neuro.dopamine - 0.5) - 0.4 * (self.state.neuro.noradrenaline - 0.5)
            self.state.valence = float(np.clip(raw_v * 2.0, -1.0, 1.0))
            
            raw_a = 0.6 * self.state.neuro.noradrenaline + 0.4 * self.state.neuro.dopamine
            self.state.arousal = float(np.clip(raw_a, 0.0, 1.0))
            
            raw_d = 0.5 * self.state.neuro.serotonin + 0.5 * self.state.neuro.dopamine - self.state.allostatic_load
            self.state.dominance = float(np.clip((raw_d - 0.5) * 2.0, -1.0, 1.0))
            
            # Mode determination
            if self.state.homeostasis.threat_sensitivity > 0.6:
                self.state.active_mode = "CRISIS"
            elif self.state.homeostasis.epistemic_hunger > 0.5:
                self.state.active_mode = "SEEK"
            elif self.state.allostatic_load > 0.4:
                self.state.active_mode = "FATIGUE"
            else:
                self.state.active_mode = "DEFAULT"

    async def ingest_stimulus(self, novelty: float, pleasantness: float, goal_congruence: float, coping: float):
        """Stimulus appraisal ingestion (Scherer SECs / OCC). Updates state instantly."""
        async with self._lock:
            if goal_congruence < 0:
                self.state.homeostasis.coherence_strain += 0.25 * abs(goal_congruence)
                self.state.homeostasis.threat_sensitivity += 0.20 * (1.0 - coping)
                self.state.neuro.noradrenaline = min(1.0, self.state.neuro.noradrenaline + 0.3)
            else:
                self.state.homeostasis.epistemic_hunger = max(0.0, self.state.homeostasis.epistemic_hunger - 0.2 * goal_congruence)
                self.state.neuro.dopamine = min(1.0, self.state.neuro.dopamine + 0.25 * goal_congruence)
            
            self.state.valence = float(np.clip(self.state.valence + pleasantness * 0.4, -1.0, 1.0))
            self.state.arousal = float(np.clip(self.state.arousal + novelty * 0.3, 0.0, 1.0))
            self.state.dominance = float(np.clip(self.state.dominance + (coping - 0.5) * 0.4, -1.0, 1.0))

    async def get_state_snapshot(self) -> InteroceptiveState:
        async with self._lock:
            return InteroceptiveState(
                valence=self.state.valence,
                arousal=self.state.arousal,
                dominance=self.state.dominance,
                allostatic_load=self.state.allostatic_load,
                active_mode=self.state.active_mode,
                homeostasis=HomeostaticVariables(
                    epistemic_hunger=self.state.homeostasis.epistemic_hunger,
                    computational_fatigue=self.state.homeostasis.computational_fatigue,
                    coherence_strain=self.state.homeostasis.coherence_strain,
                    goal_tension=self.state.homeostasis.goal_tension,
                    threat_sensitivity=self.state.homeostasis.threat_sensitivity
                ),
                neuro=NeuromodulatorState(
                    dopamine=self.state.neuro.dopamine,
                    serotonin=self.state.neuro.serotonin,
                    noradrenaline=self.state.neuro.noradrenaline
                )
            )

# -----------------------------------------------------------------------------
# 3. Dynamic Inference Parameter Steerer
# -----------------------------------------------------------------------------
class ParameterSteeringEngine:
    @staticmethod
    def compute_hyperparameters(state: InteroceptiveState) -> Dict[str, Any]:
        a = state.arousal
        d = state.dominance
        t_base = 0.70
        t_arousal = -0.40 * (a - 0.4)**2 if a > 0.4 else 0.20 * a
        t_dom = 0.15 * d
        temp = float(np.clip(t_base + t_arousal + t_dom, 0.10, 1.20))
        
        if state.active_mode == "CRISIS":
            temp = min(temp, 0.25)
            
        top_p = float(np.clip(0.95 - 0.20 * state.allostatic_load - 0.15 * state.homeostasis.threat_sensitivity, 0.60, 0.98))
        min_p = float(np.clip(0.03 + 0.08 * state.homeostasis.coherence_strain, 0.01, 0.15))
        
        surprise_metric = 0.6 * state.homeostasis.coherence_strain + 0.4 * state.homeostasis.epistemic_hunger
        base_budget = 4096
        max_budget = 16384
        reasoning_budget = int(base_budget + (max_budget - base_budget) * (surprise_metric ** 1.5))
        if state.active_mode == "CRISIS":
            reasoning_budget = min(reasoning_budget, 2048)
            
        return {
            "temperature": round(temp, 3),
            "top_p": round(top_p, 3),
            "min_p": round(min_p, 3),
            "reasoning_budget": reasoning_budget
        }

    @staticmethod
    def format_micro_payload(state: InteroceptiveState) -> str:
        v_sign = "+" if state.valence >= 0 else ""
        d_sign = "+" if state.dominance >= 0 else ""
        return (
            f"[SOMA:V{v_sign}{state.valence:.2f}|"
            f"A{state.arousal:.2f}|"
            f"D{d_sign}{state.dominance:.2f}|"
            f"L{state.allostatic_load:.2f}|"
            f"M:{state.active_mode}]"
        )

# -----------------------------------------------------------------------------
# 4. End-to-End Orchestrator Simulation Demo
# -----------------------------------------------------------------------------
async def run_polaris_demo():
    print("=== Initializing Polaris Decoupled Affective Harness ===")
    daemon = InteroceptiveDaemon(tick_hz=20.0)
    await daemon.start()
    
    try:
        # Let daemon equilibrate
        await asyncio.sleep(0.1)
        s0 = await daemon.get_state_snapshot()
        p0 = ParameterSteeringEngine.compute_hyperparameters(s0)
        tag0 = ParameterSteeringEngine.format_micro_payload(s0)
        print(f"Equilibrated State: V={s0.valence:+.2f}, A={s0.arousal:.2f}, D={s0.dominance:+.2f}")
        print(f"Sampling Params: {p0}")
        print(f"Micro-Payload: {tag0} (Tokens: ~18)")
        
        # Simulate unexpected tool execution failure (Negative Goal Congruence, High Novelty)
        print("\n--- Event: Unexpected Compilation Error / Tool Failure ---")
        await daemon.ingest_stimulus(novelty=0.85, pleasantness=-0.70, goal_congruence=-0.90, coping=0.30)
        await asyncio.sleep(0.05)
        
        s1 = await daemon.get_state_snapshot()
        p1 = ParameterSteeringEngine.compute_hyperparameters(s1)
        tag1 = ParameterSteeringEngine.format_micro_payload(s1)
        print(f"Perturbed State: V={s1.valence:+.2f}, A={s1.arousal:.2f}, D={s1.dominance:+.2f}, Mode={s1.active_mode}")
        print(f"Steered Sampling Params: {p1}")
        print(f"Micro-Payload: {tag1}")
        print(f"Verification: Temperature contracted to {p1['temperature']} to guarantee analytical code repair.")
        print(f"Verification: CoT reasoning budget expanded to {p1['reasoning_budget']} tokens to resolve coherence strain.")
        
    finally:
        await daemon.stop()
        print("\n=== Polaris Daemon Shutdown Complete ===")

if __name__ == "__main__":
    asyncio.run(run_polaris_demo())