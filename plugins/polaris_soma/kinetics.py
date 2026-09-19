"""Polaris Interoceptive State & Neuromodulator Kinetics.

Defines the mathematical state structures for the continuous System 1
Euler-Maruyama SDE integration, Lövheim cube monoamine mappings,
and PAD (Pleasure-Arousal-Dominance) affective core.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict


@dataclass
class HomeostaticVariables:
    """Five core homeostatic setpoints regulated by SDE drift-diffusion."""
    epistemic_hunger: float = 0.20       # Drive to explore / resolve unknowns
    computational_fatigue: float = 0.05  # Accumulated processing fatigue
    coherence_strain: float = 0.10       # Structural / syntactic parse strain
    goal_tension: float = 0.15           # Unresolved goal pressure
    threat_sensitivity: float = 0.05     # Adversarial / error detection guard


@dataclass
class NeuromodulatorState:
    """Expanded Lövheim monoamine kinetics plus attention and stress modulators."""
    dopamine: float = 0.50        # Reward prediction / creative drive (DA)
    serotonin: float = 0.50       # Satiety / behavioral inhibition (5-HT)
    noradrenaline: float = 0.30   # Vigilance / acute stress response (NA)
    acetylcholine: float = 0.40   # Epistemic focus / precision weighting (ACh)
    cortisol: float = 0.10        # Allostatic strain / chronic wear (CORT)


@dataclass
class InteroceptiveState:
    """Unified affective and somatic state snapshot."""
    valence: float = 0.0          # Core affective valence [-1.0, 1.0]
    arousal: float = 0.3          # Physiological activation [0.0, 1.0]
    dominance: float = 0.5        # Agency / coping potential [-1.0, 1.0]
    allostatic_load: float = 0.05 # Accumulated systemic stress [0.0, 1.0]
    active_mode: str = "DEFAULT"  # DEFAULT | SEEK | FATIGUE | CRISIS
    tick_hz: float = 20.0         # Current SDE frequency (20.0 baseline, 50.0 burst)
    homeostasis: HomeostaticVariables = field(default_factory=HomeostaticVariables)
    neuro: NeuromodulatorState = field(default_factory=NeuromodulatorState)
    cold_iron_tripped: bool = False
    last_tick: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
