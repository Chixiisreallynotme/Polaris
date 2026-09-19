"""Polaris Dynamic Inference Parameter Steering Engine.

Translates real-time PAD and neuromodulator states into dynamic LLM
hyperparameters (Temperature, Top-P, Min-P, Reasoning Tokens) following
the Yerkes-Dodson inverted-U law and constructs ephemeral SOMA micro-tags.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional
import numpy as np

from .kinetics import InteroceptiveState

# Regex to detect and strip SOMA micro-tags from text to ensure KV-cache invariance
SOMA_TAG_REGEX = re.compile(r"\[SOMA:V[+-]?\d+\.\d+\|A\d+\.\d+\|D[+-]?\d+\.\d+\|L\d+\.\d+\|M:[A-Z]+\]")


class ParameterSteeringEngine:
    """Computes dynamic sampling parameters and formats SOMA micro-tags."""

    @staticmethod
    def compute_hyperparameters(state: InteroceptiveState) -> Dict[str, Any]:
        """Compute sampling hyperparameters strictly respecting the theoretical bounds:
        - Temperature: T in [0.15, 0.95] (Yerkes-Dodson inverted-U)
        - Nucleus: Top-P in [0.75, 0.98]
        - Tail noise gate: Min-P in [0.02, 0.18]
        - Reasoning compute budget: B in [512, 16384] with panic clamp
        """
        a = state.arousal
        d = state.dominance
        hunger = state.homeostasis.epistemic_hunger
        threat = state.homeostasis.threat_sensitivity
        strain = state.homeostasis.coherence_strain
        allo = state.allostatic_load

        # 1. Temperature via Yerkes-Dodson inverted-U curve
        # Optimal performance at moderate arousal (~0.4-0.5); drops under high threat/crisis
        t_base = 0.55
        # Curiosity expands temperature towards creative exploration
        t_curiosity = 0.35 * hunger
        # High arousal / stress contracts temperature towards precise analytical execution
        if a > 0.45:
            t_arousal = -0.50 * ((a - 0.45) ** 1.5)
        else:
            t_arousal = 0.15 * a
        t_dom = 0.10 * d

        temp = t_base + t_curiosity + t_arousal + t_dom

        # Mode overrides
        if state.active_mode == "CRISIS":
            temp = min(temp, 0.20)
            if threat > 0.70:
                temp = 0.15
        elif state.active_mode == "SEEK":
            temp = max(temp, 0.75)
        elif state.active_mode == "FATIGUE":
            temp = min(temp, 0.40)

        temp = float(np.clip(temp, 0.15, 0.95))

        # 2. Nucleus Top-P in [0.75, 0.98]
        # High allostatic load or threat narrows the nucleus
        top_p = 0.96 - 0.12 * allo - 0.10 * threat
        if state.active_mode == "CRISIS":
            top_p = min(top_p, 0.80)
        top_p = float(np.clip(top_p, 0.75, 0.98))

        # 3. Tail noise gate Min-P in [0.02, 0.18]
        # Elevated coherence strain raises the cutoff to filter out hallucinated low-probability tokens
        min_p = 0.03 + 0.10 * strain + 0.05 * threat
        if state.active_mode == "CRISIS":
            min_p = max(min_p, 0.12)
        min_p = float(np.clip(min_p, 0.02, 0.18))

        # 4. Reasoning compute budget B in [512, 16384] tokens
        # Surprise / uncertainty expands deliberation budget; panic clamps it to prevent runaway spirals
        surprise = 0.60 * strain + 0.40 * hunger
        base_budget = 1024
        max_budget = 16384

        if state.active_mode == "CRISIS":
            # Panic clamp: restrict tokens to prevent hallucination looping during severe breakdown
            reasoning_budget = int(512 + 1536 * (1.0 - threat))
            reasoning_budget = max(512, min(reasoning_budget, 2048))
        else:
            reasoning_budget = int(base_budget + (max_budget - base_budget) * (surprise ** 1.4))
            reasoning_budget = max(512, min(reasoning_budget, 16384))

        return {
            "temperature": round(temp, 3),
            "top_p": round(top_p, 3),
            "min_p": round(min_p, 3),
            "reasoning_budget": int(reasoning_budget)
        }

    @staticmethod
    def format_micro_payload(state: InteroceptiveState) -> str:
        """Render ephemeral SOMA micro-tag: [SOMA:V+...|A...|D...|L...|M:...]"""
        v_sign = "+" if state.valence >= 0 else ""
        d_sign = "+" if state.dominance >= 0 else ""
        return (
            f"[SOMA:V{v_sign}{state.valence:.2f}|"
            f"A{state.arousal:.2f}|"
            f"D{d_sign}{state.dominance:.2f}|"
            f"L{state.allostatic_load:.2f}|"
            f"M:{state.active_mode}]"
        )

    @classmethod
    def inject_tag_into_user_turn(cls, messages: List[Dict[str, Any]], tag: str) -> List[Dict[str, Any]]:
        """Inject tag strictly into the LAST user turn without mutating past conversation history."""
        if not messages:
            return messages

        # Find the index of the last message with role == "user"
        last_user_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                last_user_idx = i
                break

        if last_user_idx == -1:
            return messages

        new_messages = [dict(m) for m in messages]
        target_msg = dict(new_messages[last_user_idx])
        content = target_msg.get("content", "")

        # Clean existing tag if any
        cleaned_content = cls.strip_soma_tags(str(content)).rstrip()
        target_msg["content"] = f"{cleaned_content}\n\n{tag}" if cleaned_content else tag
        new_messages[last_user_idx] = target_msg
        return new_messages

    @classmethod
    def strip_soma_tags(cls, text: str) -> str:
        """Strip ephemeral SOMA micro-tags from text to guarantee clean persistent history."""
        if not text:
            return ""
        return SOMA_TAG_REGEX.sub("", text).strip()
