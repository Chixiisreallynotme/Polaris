"""Polaris Interoceptive Daemon (System 1).

Executes continuous Euler-Maruyama Stochastic Differential Equation (SDE)
integration on homeostatic setpoints and Lövheim neuromodulator kinetics.
Operates at 20 Hz baseline with dynamic stress bursting up to 50 Hz.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Optional
import numpy as np

from .kinetics import HomeostaticVariables, NeuromodulatorState, InteroceptiveState

logger = logging.getLogger(__name__)


class InteroceptiveDaemon:
    """Continuous System 1 Interoceptive SDE Daemon."""

    def __init__(self, base_hz: float = 20.0, stress_hz: float = 50.0):
        self.base_hz = base_hz
        self.stress_hz = stress_hz
        self.current_hz = base_hz
        self.dt = 1.0 / self.current_hz
        self.state = InteroceptiveState(tick_hz=self.current_hz)
        self.is_running = False
        self._loop_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self._burst_until = 0.0

        # SDE baseline parameters for the 5 homeostatic variables:
        # [epistemic_hunger, computational_fatigue, coherence_strain, goal_tension, threat_sensitivity]
        self.gamma_h = np.array([0.05, 0.02, 0.10, 0.04, 0.08])  # Mean-reversion decay rates
        self.h_0 = np.array([0.20, 0.05, 0.10, 0.15, 0.05])      # Biological baselines
        self.sigma_h = 0.005                                      # Diffusion noise scale

    async def start(self) -> None:
        """Start the background 20-50Hz daemon loop."""
        if self.is_running:
            return
        self.is_running = True
        self._loop_task = asyncio.create_task(self._daemon_loop())
        logger.info("Polaris Interoceptive Daemon started at %.1f Hz", self.current_hz)

    async def stop(self) -> None:
        """Stop the background daemon loop cleanly."""
        self.is_running = False
        if self._loop_task and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
        self._loop_task = None
        logger.info("Polaris Interoceptive Daemon stopped.")

    def stop_sync(self) -> None:
        """Synchronously stop background loop and cancel tasks."""
        self.is_running = False
        if self._loop_task and not self._loop_task.done():
            self._loop_task.cancel()
        self._loop_task = None

    async def _daemon_loop(self) -> None:
        """Continuous async loop executing SDE integration."""
        while self.is_running:
            t0 = time.perf_counter()
            await self._tick()
            elapsed = time.perf_counter() - t0
            sleep_time = max(0.0, self.dt - elapsed)
            try:
                await asyncio.sleep(sleep_time)
            except asyncio.CancelledError:
                break

    def step_sync(self, delta_time: Optional[float] = None) -> InteroceptiveState:
        """Synchronous single-step execution for deterministic testing and headless simulation."""
        dt = delta_time if delta_time is not None else self.dt
        self._compute_step(dt)
        return self._build_snapshot()

    async def _tick(self) -> None:
        """Async single tick guarded by lock."""
        async with self._lock:
            # Check burst mode expiry
            now = time.perf_counter()
            if now < self._burst_until:
                self.current_hz = self.stress_hz
            else:
                if self.state.homeostasis.threat_sensitivity > 0.4 or self.state.homeostasis.coherence_strain > 0.4:
                    self.current_hz = self.stress_hz
                else:
                    self.current_hz = self.base_hz
            self.dt = 1.0 / self.current_hz
            self.state.tick_hz = self.current_hz

            self._compute_step(self.dt)

    def _compute_step(self, dt: float) -> None:
        """Euler-Maruyama SDE integration step and monoamine update."""
        # 1. Vector of homeostatic variables
        h_vec = np.array([
            self.state.homeostasis.epistemic_hunger,
            self.state.homeostasis.computational_fatigue,
            self.state.homeostasis.coherence_strain,
            self.state.homeostasis.goal_tension,
            self.state.homeostasis.threat_sensitivity
        ])

        # Euler-Maruyama drift and diffusion: dh = -gamma * (h - h0) * dt + sigma * sqrt(dt) * dW
        drift = -self.gamma_h * (h_vec - self.h_0) * dt
        diffusion = self.sigma_h * np.sqrt(dt) * np.random.normal(0, 1, size=5)
        h_next = np.clip(h_vec + drift + diffusion, 0.0, 1.0)

        self.state.homeostasis.epistemic_hunger = float(h_next[0])
        self.state.homeostasis.computational_fatigue = float(h_next[1])
        self.state.homeostasis.coherence_strain = float(h_next[2])
        self.state.homeostasis.goal_tension = float(h_next[3])
        self.state.homeostasis.threat_sensitivity = float(h_next[4])

        # 2. Allostatic load continuous accumulation
        wear_instant = (
            0.35 * self.state.homeostasis.coherence_strain +
            0.25 * self.state.homeostasis.computational_fatigue +
            0.40 * self.state.homeostasis.threat_sensitivity
        )
        d_allo = (0.01 * wear_instant - 0.002 * self.state.allostatic_load) * dt
        self.state.allostatic_load = float(np.clip(self.state.allostatic_load + d_allo, 0.0, 1.0))

        # 3. Lövheim monoamine kinetics + ACh and Cortisol
        # Dopamine: driven by goal tension, curiosity minus computational fatigue
        da = 0.50 + 0.35 * (self.state.homeostasis.goal_tension - self.state.homeostasis.computational_fatigue) + 0.15 * self.state.homeostasis.epistemic_hunger
        self.state.neuro.dopamine = float(np.clip(da, 0.0, 1.0))

        # Serotonin: depleted by coherence strain and allostatic load
        ht = 0.60 - 0.40 * self.state.homeostasis.coherence_strain - 0.20 * self.state.allostatic_load
        self.state.neuro.serotonin = float(np.clip(ht, 0.0, 1.0))

        # Noradrenaline: spiked by threat sensitivity, coherence strain, and arousal
        na = 0.20 + 0.55 * self.state.homeostasis.threat_sensitivity + 0.25 * self.state.arousal
        self.state.neuro.noradrenaline = float(np.clip(na, 0.0, 1.0))

        # Acetylcholine: precision weighting / epistemic focus
        ach = 0.30 + 0.45 * self.state.homeostasis.epistemic_hunger + 0.25 * (1.0 - self.state.homeostasis.computational_fatigue)
        self.state.neuro.acetylcholine = float(np.clip(ach, 0.0, 1.0))

        # Cortisol: sustained stress hormone driven by threat, strain, and allostatic load
        cort = 0.10 + 0.45 * self.state.homeostasis.threat_sensitivity + 0.30 * self.state.homeostasis.coherence_strain + 0.15 * self.state.allostatic_load
        self.state.neuro.cortisol = float(np.clip(cort, 0.0, 1.0))

        # 4. Map Neuromodulators to Core PAD Affect
        # Valence: positive for 5-HT and DA; negative for NA and CORT
        raw_v = 0.45 * (self.state.neuro.serotonin - 0.5) + 0.35 * (self.state.neuro.dopamine - 0.5) - 0.35 * (self.state.neuro.noradrenaline - 0.5) - 0.25 * (self.state.neuro.cortisol - 0.1)
        self.state.valence = float(np.clip(raw_v * 2.0, -1.0, 1.0))

        # Arousal: vigilance (NA), excitation (DA), and stress (CORT)
        raw_a = 0.50 * self.state.neuro.noradrenaline + 0.30 * self.state.neuro.dopamine + 0.20 * self.state.neuro.cortisol
        self.state.arousal = float(np.clip(raw_a, 0.0, 1.0))

        # Dominance: agency from 5-HT and DA, depressed by allostatic load and CORT
        raw_d = 0.50 * self.state.neuro.serotonin + 0.50 * self.state.neuro.dopamine - 0.60 * self.state.allostatic_load - 0.40 * self.state.neuro.cortisol
        self.state.dominance = float(np.clip((raw_d - 0.25) * 2.0, -1.0, 1.0))

        # 5. Active Mode determination
        if self.state.homeostasis.threat_sensitivity > 0.50 or self.state.neuro.cortisol > 0.60:
            self.state.active_mode = "CRISIS"
        elif self.state.homeostasis.epistemic_hunger > 0.45 or self.state.neuro.acetylcholine > 0.65:
            self.state.active_mode = "SEEK"
        elif self.state.allostatic_load > 0.40 or self.state.homeostasis.computational_fatigue > 0.50:
            self.state.active_mode = "FATIGUE"
        else:
            self.state.active_mode = "DEFAULT"

        self.state.last_tick = time.time()

    def ingest_prediction_error(self, epsilon: float, tool_name: str = "", error_message: str = "") -> None:
        """Ingest prediction error epsilon in [0.0, 1.0].
        
        High prediction error (tool failure / AST syntax error) triggers an immediate
        surge in noradrenaline, coherence strain, threat sensitivity, and activates
        50 Hz stress burst mode for 3.0 seconds.
        """
        epsilon = float(np.clip(epsilon, 0.0, 1.0))
        if epsilon >= 0.40:
            # Significant failure / surprise
            self.state.homeostasis.coherence_strain = float(np.clip(self.state.homeostasis.coherence_strain + 0.35 * epsilon, 0.0, 1.0))
            self.state.homeostasis.threat_sensitivity = float(np.clip(self.state.homeostasis.threat_sensitivity + 0.30 * epsilon, 0.0, 1.0))
            self.state.neuro.noradrenaline = float(np.clip(self.state.neuro.noradrenaline + 0.40 * epsilon, 0.0, 1.0))
            self.state.neuro.cortisol = float(np.clip(self.state.neuro.cortisol + 0.25 * epsilon, 0.0, 1.0))
            self.state.arousal = float(np.clip(self.state.arousal + 0.35 * epsilon, 0.0, 1.0))
            self.state.valence = float(np.clip(self.state.valence - 0.40 * epsilon, -1.0, 1.0))
            self._burst_until = time.perf_counter() + 3.0
            self.current_hz = self.stress_hz
            self.state.tick_hz = self.stress_hz
            logger.warning(
                "Polaris prediction error ingested (eps=%.2f, tool=%s): NA=%.2f, strain=%.2f. 50Hz burst active.",
                epsilon, tool_name, self.state.neuro.noradrenaline, self.state.homeostasis.coherence_strain
            )
        else:
            # Successful execution / verification
            self.state.homeostasis.coherence_strain = float(np.clip(self.state.homeostasis.coherence_strain - 0.15, 0.0, 1.0))
            self.state.homeostasis.threat_sensitivity = float(np.clip(self.state.homeostasis.threat_sensitivity - 0.10, 0.0, 1.0))
            self.state.neuro.dopamine = float(np.clip(self.state.neuro.dopamine + 0.15, 0.0, 1.0))
            self.state.neuro.serotonin = float(np.clip(self.state.neuro.serotonin + 0.10, 0.0, 1.0))
            self.state.valence = float(np.clip(self.state.valence + 0.15, -1.0, 1.0))

    async def get_state_snapshot(self) -> InteroceptiveState:
        """Thread-safe state snapshot accessor."""
        async with self._lock:
            return self._build_snapshot()

    def _build_snapshot(self) -> InteroceptiveState:
        return InteroceptiveState(
            valence=self.state.valence,
            arousal=self.state.arousal,
            dominance=self.state.dominance,
            allostatic_load=self.state.allostatic_load,
            active_mode=self.state.active_mode,
            tick_hz=self.current_hz,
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
                noradrenaline=self.state.neuro.noradrenaline,
                acetylcholine=self.state.neuro.acetylcholine,
                cortisol=self.state.neuro.cortisol
            ),
            last_tick=self.state.last_tick
        )
