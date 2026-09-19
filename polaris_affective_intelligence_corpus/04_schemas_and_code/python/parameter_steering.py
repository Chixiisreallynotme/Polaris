"""
polaris/systems/sampling_controller.py
Production Parameter Steering Engine for Project Polaris.
Calculates continuous sampling parameters (T, Top-P, Min-P) and reasoning budgets.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, Any, Tuple


@dataclass(frozen=True)
class InteroceptiveState:
    valence: float       # V in [-1.0, 1.0]
    arousal: float       # A in [0.0, 1.0]
    dominance: float     # D in [-1.0, 1.0]
    allostatic_load: float # L in [0.0, 1.0]
    dopamine: float      # DA in [0.0, 1.0]
    norepinephrine: float # NE in [0.0, 1.0]
    serotonin: float     # 5HT in [0.0, 1.0]
    acetylcholine: float # ACh in [0.0, 1.0]
    cortisol: float      # CORT in [0.0, 1.0]

    def validate(self) -> None:
        assert -1.0 <= self.valence <= 1.0, f"Valence out of bounds: {self.valence}"
        assert 0.0 <= self.arousal <= 1.0, f"Arousal out of bounds: {self.arousal}"
        assert -1.0 <= self.dominance <= 1.0, f"Dominance out of bounds: {self.dominance}"
        assert 0.0 <= self.allostatic_load <= 1.0, f"Allostatic load out of bounds: {self.allostatic_load}"
        for name, val in [
            ("dopamine", self.dopamine),
            ("norepinephrine", self.norepinephrine),
            ("serotonin", self.serotonin),
            ("acetylcholine", self.acetylcholine),
            ("cortisol", self.cortisol),
        ]:
            assert 0.0 <= val <= 1.0, f"Neuromodulator {name} out of bounds: {val}"


@dataclass(frozen=True)
class InferenceConfig:
    temperature: float
    top_p: float
    min_p: float
    reasoning_budget_tokens: int


class ParameterSteeringEngine:
    def __init__(
        self,
        t_base: float = 0.70,
        t_min: float = 0.15,
        t_max: float = 0.95,
        p_min: float = 0.75,
        p_max: float = 0.98,
        min_p_base: float = 0.03,
        min_p_max: float = 0.18,
        budget_min: int = 512,
        budget_max: int = 16384,
        budget_base: int = 2048,
    ) -> None:
        self.t_base = t_base
        self.t_min = t_min
        self.t_max = t_max
        self.p_min = p_min
        self.p_max = p_max
        self.min_p_base = min_p_base
        self.min_p_max = min_p_max
        self.budget_min = budget_min
        self.budget_max = budget_max
        self.budget_base = budget_base

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(min(x, 15.0), -15.0)))

    def compute_temperature(self, s: InteroceptiveState) -> float:
        # Exploratory gain: high dopamine, high dominance, moderate optimal arousal (0.5)
        optimal_arousal_distance = abs(s.arousal - 0.5)
        arousal_efficiency = max(0.0, 1.0 - 2.0 * optimal_arousal_distance)
        exp_drive = self._sigmoid((s.dopamine + s.dominance - 0.5) / 0.4) * arousal_efficiency
        delta_t_exp = 0.25 * exp_drive

        # Stress compression: high arousal + low dominance + cortisol + allostatic load
        threat_vulnerability = s.arousal * (1.0 - s.dominance) * 0.5
        stress_score = (
            0.50 * threat_vulnerability
            + 0.25 * s.allostatic_load
            + 0.25 * s.cortisol
        )
        delta_t_stress = 0.55 * stress_score

        temp = self.t_base + delta_t_exp - delta_t_stress
        return round(max(self.t_min, min(self.t_max, temp)), 4)

    def compute_top_p(self, s: InteroceptiveState) -> float:
        # Vigilance and stress contract the nucleus
        stress_valence_penalty = s.allostatic_load * max(0.0, -s.valence)
        vigilance_metric = 0.6 * s.norepinephrine + 0.4 * stress_valence_penalty
        contraction = math.tanh(1.8 * vigilance_metric)
        top_p = self.p_max - (self.p_max - self.p_min) * contraction
        return round(max(self.p_min, min(self.p_max, top_p)), 4)

    def compute_min_p(self, s: InteroceptiveState) -> float:
        # Min-P dynamically rises with precision demands and allostatic load
        precision_demand = (s.acetylcholine * s.norepinephrine) + (s.allostatic_load ** 2)
        min_p = self.min_p_base + (self.min_p_max - self.min_p_base) * min(1.0, precision_demand)
        return round(max(self.min_p_base, min(self.min_p_max, min_p)), 4)

    def compute_reasoning_budget(
        self,
        s: InteroceptiveState,
        epistemic_surprise: float,
        prediction_error: float,
    ) -> int:
        # Normalize surprise into [0, 1] range
        surprise_norm = min(1.0, max(0.0, epistemic_surprise / 10.0))
        pe_norm = min(1.0, max(0.0, prediction_error / 5.0))

        # 1. Anomaly resolution expansion
        surprise_boost = 6144 * (surprise_norm * s.acetylcholine + 0.5 * pe_norm)

        # 2. Homeostatic strain corrective deliberation
        homeostatic_dist = math.sqrt(
            s.valence ** 2 +
            (s.arousal - 0.2) ** 2 +
            s.dominance ** 2 +
            s.allostatic_load ** 2
        ) / 2.0
        strain_boost = 4096 * (homeostatic_dist * (1.0 - s.allostatic_load))

        # 3. Panic clamp (acute crisis prevents protracted deliberation)
        panic_index = s.arousal * (1.0 - max(0.0, s.dominance)) * s.allostatic_load
        panic_throttle = 8192 * (math.exp(panic_index) - 1.0) / (math.e - 1.0)

        raw_budget = self.budget_base + surprise_boost + strain_boost - panic_throttle
        clamped_budget = int(max(self.budget_min, min(self.budget_max, raw_budget)))
        return clamped_budget

    def resolve_inference_config(
        self,
        s: InteroceptiveState,
        epistemic_surprise: float = 0.0,
        prediction_error: float = 0.0,
    ) -> InferenceConfig:
        s.validate()
        return InferenceConfig(
            temperature=self.compute_temperature(s),
            top_p=self.compute_top_p(s),
            min_p=self.compute_min_p(s),
            reasoning_budget_tokens=self.compute_reasoning_budget(
                s, epistemic_surprise, prediction_error
            ),
        )