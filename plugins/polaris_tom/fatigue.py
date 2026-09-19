"""Polaris Theory of Mind — Continuous Cognitive Fatigue Tracker.

Tracks user cognitive fatigue Phi_fatigue(t) in [0, 1] across keystroke cadence,
error frequency, sentence length variance, and session complexity.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class KeystrokeMetrics:
    """Keystroke and input cadence metrics."""
    inter_keystroke_intervals: List[float] = field(default_factory=list)
    typing_speed_cpm: float = 0.0  # characters per minute
    interval_variance: float = 0.0
    burstiness: float = 0.0


@dataclass
class SessionTelemetry:
    """Aggregated session interaction telemetry."""
    total_turns: int = 0
    total_tokens: int = 0
    total_errors: int = 0
    total_actions: int = 0
    session_start_time: float = field(default_factory=time.time)
    last_turn_time: float = field(default_factory=time.time)
    turn_intervals: List[float] = field(default_factory=list)


class CognitiveFatigueTracker:
    """Continuous Bayesian Cognitive Fatigue Tracker for Polaris Companion (Paul).
    
    Computes Phi_fatigue(t) in [0.0, 1.0] by fusing:
    1. Input/keystroke cadence dynamics (pause jitter, speed degradation)
    2. Operational error frequency (tool retry rate, command failure rate, edits)
    3. Sentence structure complexity decay (shortening, fragmentation)
    4. Cumulative session duration and cognitive load
    """

    # Operating zones
    ZONE_ALERT = "ALERT"          # Phi < 0.35
    ZONE_ENGAGED = "ENGAGED"      # 0.35 <= Phi < 0.65
    ZONE_FATIGUED = "FATIGUED"    # 0.65 <= Phi < 0.85
    ZONE_EXHAUSTED = "EXHAUSTED"  # Phi >= 0.85

    def __init__(
        self,
        decay_rate: float = 0.0005,  # Baseline recovery per second of inactivity
        cadence_weight: float = 0.25,
        error_weight: float = 0.35,
        complexity_weight: float = 0.20,
        load_weight: float = 0.20,
    ) -> None:
        self.decay_rate = decay_rate
        self.w_cadence = cadence_weight
        self.w_error = error_weight
        self.w_complexity = complexity_weight
        self.w_load = load_weight

        self.phi_fatigue: float = 0.15  # Baseline rested state
        self.telemetry = SessionTelemetry()
        self.keystroke_metrics = KeystrokeMetrics()
        self._user_sentence_lengths: List[int] = []

    def record_user_turn(
        self,
        text: str,
        inter_keystroke_intervals: Optional[List[float]] = None,
        duration_sec: Optional[float] = None,
        timestamp: Optional[float] = None,
    ) -> float:
        """Ingest a direct user turn and update fatigue score."""
        now = timestamp or time.time()
        time_since_last = max(0.0, now - self.telemetry.last_turn_time)
        
        # Inactivity recovery decay
        if time_since_last > 10.0 and self.telemetry.total_turns > 0:
            recovery = min(0.40, time_since_last * self.decay_rate)
            self.phi_fatigue = max(0.05, self.phi_fatigue - recovery)

        self.telemetry.total_turns += 1
        self.telemetry.turn_intervals.append(time_since_last)
        self.telemetry.last_turn_time = now

        # 1. Cadence Signal
        s_cadence = self._evaluate_cadence(text, inter_keystroke_intervals, duration_sec)

        # 2. Text Structural Complexity Decay
        s_complexity = self._evaluate_text_complexity(text)

        # 3. Session Cumulative Load
        s_load = self._evaluate_session_load(now)

        # 4. Error Signal (from existing ratio)
        s_error = self._evaluate_error_signal()

        # Fuse observations
        phi_obs = (
            self.w_cadence * s_cadence
            + self.w_error * s_error
            + self.w_complexity * s_complexity
            + self.w_load * s_load
        )

        # Exponential smoothing update: alpha = 0.3
        alpha = 0.30
        self.phi_fatigue = float(
            min(1.0, max(0.0, (1.0 - alpha) * self.phi_fatigue + alpha * phi_obs))
        )
        return self.phi_fatigue

    def record_error(self, is_fatal: bool = False) -> None:
        """Record a user or system friction event (command error, edit, typo)."""
        self.telemetry.total_errors += 2 if is_fatal else 1
        self.telemetry.total_actions += 1
        # Instant fatigue spike under friction
        spike = 0.08 if is_fatal else 0.04
        self.phi_fatigue = min(1.0, self.phi_fatigue + spike)

    def record_action_success(self) -> None:
        """Record successful interaction / tool execution."""
        self.telemetry.total_actions += 1

    def get_fatigue(self) -> float:
        """Return current cognitive fatigue score Phi in [0, 1]."""
        return self.phi_fatigue

    def get_zone(self) -> str:
        """Return qualitative fatigue zone."""
        phi = self.phi_fatigue
        if phi < 0.35:
            return self.ZONE_ALERT
        elif phi < 0.65:
            return self.ZONE_ENGAGED
        elif phi < 0.85:
            return self.ZONE_FATIGUED
        return self.ZONE_EXHAUSTED

    def get_adaptation_strategy(self) -> Dict[str, Any]:
        """Provide adaptive interaction strategy based on current fatigue."""
        zone = self.get_zone()
        if zone == self.ZONE_ALERT:
            return {
                "verbosity": "detailed",
                "proactive_suggestions": True,
                "syntactic_density": "high",
                "pacing": "unconstrained",
                "executive_summary_only": False,
            }
        elif zone == self.ZONE_ENGAGED:
            return {
                "verbosity": "balanced",
                "proactive_suggestions": True,
                "syntactic_density": "moderate",
                "pacing": "normal",
                "executive_summary_only": False,
            }
        elif zone == self.ZONE_FATIGUED:
            return {
                "verbosity": "concise",
                "proactive_suggestions": False,
                "syntactic_density": "compact",
                "pacing": "streamlined",
                "executive_summary_only": True,
                "highlight_choices": True,
            }
        else:  # EXHAUSTED
            return {
                "verbosity": "minimal",
                "proactive_suggestions": False,
                "syntactic_density": "atomic",
                "pacing": "slow_down",
                "executive_summary_only": True,
                "highlight_choices": True,
                "recommend_rest": True,
            }

    def _evaluate_cadence(
        self,
        text: str,
        intervals: Optional[List[float]],
        duration_sec: Optional[float],
    ) -> float:
        """Compute cadence degradation signal in [0, 1]."""
        if intervals and len(intervals) >= 5:
            mean_interval = sum(intervals) / len(intervals)
            variance = sum((x - mean_interval) ** 2 for x in intervals) / len(intervals)
            self.keystroke_metrics.inter_keystroke_intervals = intervals
            self.keystroke_metrics.interval_variance = variance
            cadence_strain = min(1.0, (mean_interval / 0.5) * 0.5 + (variance / 0.1) * 0.5)
            return cadence_strain

        if duration_sec and duration_sec > 0 and len(text) > 0:
            cpm = (len(text) / duration_sec) * 60.0
            self.keystroke_metrics.typing_speed_cpm = cpm
            if cpm < 120.0:
                return min(1.0, (120.0 - cpm) / 100.0)
            return 0.1

        return 0.2  # Nominal default

    def _evaluate_text_complexity(self, text: str) -> float:
        """Track user sentence length and detect syntactic collapsing."""
        words = text.strip().split()
        if not words:
            return 0.2

        word_count = len(words)
        self._user_sentence_lengths.append(word_count)
        if len(self._user_sentence_lengths) > 20:
            self._user_sentence_lengths.pop(0)

        if len(self._user_sentence_lengths) >= 5:
            recent_avg = sum(self._user_sentence_lengths[-3:]) / 3.0
            historical_avg = sum(self._user_sentence_lengths) / len(self._user_sentence_lengths)
            if historical_avg > 15.0 and recent_avg < 4.0:
                return 0.85
            elif recent_avg < 5.0:
                return 0.60

        return 0.25

    def _evaluate_session_load(self, now: float) -> float:
        """Evaluate cumulative time and turn count fatigue."""
        elapsed_hours = (now - self.telemetry.session_start_time) / 3600.0
        time_fatigue = min(1.0, elapsed_hours / 4.0)
        turn_fatigue = min(1.0, self.telemetry.total_turns / 80.0)
        return 0.6 * time_fatigue + 0.4 * turn_fatigue

    def _evaluate_error_signal(self) -> float:
        """Evaluate action and error ratio."""
        if self.telemetry.total_actions == 0:
            return 0.1
        error_ratio = self.telemetry.total_errors / max(1, self.telemetry.total_actions)
        return min(1.0, error_ratio * 2.5)
