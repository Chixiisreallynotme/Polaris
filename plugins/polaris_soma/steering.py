"""Polaris Dynamic Inference Parameter Steering Engine.

Translates real-time PAD and neuromodulator states into dynamic LLM
hyperparameters (Temperature, Top-P, Min-P, Repetition Penalty, Reasoning Tokens)
following the Yerkes-Dodson inverted-U law and biophysical monoamine kinetics.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional
import numpy as np

from .kinetics import InteroceptiveState

# Regex to detect and strip SOMA micro-tags from text to ensure KV-cache invariance
SOMA_TAG_REGEX = re.compile(r"\[SOMA:V[+-]?\d+\.\d+\|A\d+\.\d+\|D[+-]?\d+\.\d+\|L\d+\.\d+\|M:[A-Z]+\]")


class ParameterSteeringEngine:
    """Computes dynamic sampling parameters and formats SOMA micro-tags."""

    @classmethod
    def steer(cls, state: InteroceptiveState) -> Dict[str, Any]:
        """Convenience alias for compute_hyperparameters."""
        return cls.compute_hyperparameters(state)

    @staticmethod
    def compute_hyperparameters(state: InteroceptiveState) -> Dict[str, Any]:
        """Compute sampling hyperparameters strictly respecting the biophysical bounds:
        - Temperature: T in [0.10, 1.20] (Yerkes-Dodson inverted-U)
        - Nucleus: Top-P in [0.75, 0.98]
        - Tail noise gate: Min-P in [0.02, 0.18] driven by precision demand (ACh * NA + allo^2)
        - Repetition penalty: in [1.0, 1.60] via striatal D2/D1 ratio and 5-HT1A dampening
        - Reasoning compute budget: B in [512, 16384] with panic clamp
        """
        # Cold Iron Stoic Baseline (INV-IIT-01)
        if getattr(state, "cold_iron_tripped", False):
            return {
                "temperature": 0.25,
                "top_p": 0.95,
                "min_p": 0.05,
                "repetition_penalty": 1.05,
                "reasoning_budget": 4096
            }

        a = state.arousal
        d = state.dominance
        hunger = state.homeostasis.epistemic_hunger
        threat = state.homeostasis.threat_sensitivity
        strain = state.homeostasis.coherence_strain
        allo = state.allostatic_load

        da = state.neuro.dopamine
        ht = state.neuro.serotonin
        na = state.neuro.noradrenaline
        ach = state.neuro.acetylcholine
        cort = state.neuro.cortisol

        # 1. Temperature via Yerkes-Dodson inverted-U curve in [0.10, 1.20]
        # Inverted-U: dopamine and curiosity expand; vigilance sharpens; high stress diverges or clamps
        t_base = 0.65
        t_exploratory = 0.30 * hunger + 0.20 * da

        # Adrenergic Yerkes-Dodson modulation
        if na > 0.60:
            # High noradrenaline / emergency stress induces divergent sampling to escape deadlocks
            t_stress = 0.35 * (na - 0.60)
        else:
            # Moderate vigilance sharpens focus
            t_stress = -0.25 * na

        t_depress = -0.30 * cort - 0.20 * allo
        temp = t_base + t_exploratory + t_stress + t_depress + 0.10 * d

        # Mode overrides
        if state.active_mode == "CRISIS":
            temp = min(temp, 0.25)
            if threat > 0.70:
                temp = 0.10
        elif state.active_mode == "SEEK":
            temp = max(temp, 0.85)
        elif state.active_mode == "FATIGUE":
            temp = min(temp, 0.40)

        temp = float(np.clip(temp, 0.10, 1.20))

        # 2. Nucleus Top-P in [0.75, 0.98]
        top_p = 0.96 - 0.14 * allo - 0.10 * threat - 0.08 * (1.0 - ht)
        if state.active_mode == "CRISIS":
            top_p = min(top_p, 0.75)
        top_p = float(np.clip(top_p, 0.75, 0.98))

        # 3. Tail noise gate Min-P in [0.02, 0.18] driven by precision demand (ACh * NA + allo^2)
        precision_demand = (ach * na) + (allo ** 2) + 0.10 * strain
        min_p = 0.02 + 0.16 * min(1.0, precision_demand)
        if state.active_mode == "CRISIS":
            min_p = max(min_p, 0.12)
        min_p = float(np.clip(min_p, 0.02, 0.18))

        # 4. Repetition penalty in [1.0, 1.60] via striatal D2/D1 ratio with 5-HT1A dampening
        d1_proxy = max(0.01, da)
        d2_proxy = max(0.01, 1.0 - da + 0.5 * strain)
        d_ratio = d2_proxy / d1_proxy
        rep_pen = 1.05 + 0.40 * max(0.0, math.tanh(1.2 * (d_ratio - 1.0))) * (1.0 - 0.6 * ht)
        rep_pen = float(np.clip(rep_pen, 1.0, 1.60))

        # 5. Reasoning compute budget B in [512, 16384] tokens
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
            "repetition_penalty": round(rep_pen, 3),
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

    @staticmethod
    def inject_tag_into_user_turn(messages: List[Dict[str, Any]], tag: str) -> List[Dict[str, Any]]:
        """Inject the ephemeral SOMA micro-tag strictly into the last user turn.
        
        Guarantees that past turns and assistant messages remain 100% byte-identical,
        preserving prompt caching.
        """
        if not messages:
            return messages

        updated = [dict(m) for m in messages]
        for i in range(len(updated) - 1, -1, -1):
            if updated[i].get("role") == "user":
                content = updated[i].get("content")
                if isinstance(content, str):
                    clean_content = SOMA_TAG_REGEX.sub("", content).strip()
                    updated[i]["content"] = f"{clean_content}\n\n{tag}" if clean_content else tag
                elif isinstance(content, list):
                    # Multimodal content array
                    new_parts = []
                    tag_injected = False
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            text_val = part.get("text", "")
                            clean_text = SOMA_TAG_REGEX.sub("", text_val).strip()
                            if not tag_injected:
                                new_parts.append({"type": "text", "text": f"{clean_text}\n\n{tag}" if clean_text else tag})
                                tag_injected = True
                            else:
                                new_parts.append({"type": "text", "text": clean_text})
                        else:
                            new_parts.append(part)
                    if not tag_injected:
                        new_parts.insert(0, {"type": "text", "text": tag})
                    updated[i]["content"] = new_parts
                break

        return updated

    @staticmethod
    def strip_soma_tags(text: str) -> str:
        """Strip all SOMA micro-tags from a string."""
        return SOMA_TAG_REGEX.sub("", text).strip()

    @staticmethod
    def strip_tags_from_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Strip all SOMA micro-tags from messages before persistent storage."""
        cleaned = []
        for m in messages:
            msg_copy = dict(m)
            content = msg_copy.get("content")
            if isinstance(content, str):
                msg_copy["content"] = SOMA_TAG_REGEX.sub("", content).strip()
            elif isinstance(content, list):
                new_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_val = part.get("text", "")
                        clean_text = SOMA_TAG_REGEX.sub("", text_val).strip()
                        new_parts.append({"type": "text", "text": clean_text})
                    else:
                        new_parts.append(part)
                msg_copy["content"] = new_parts
            cleaned.append(msg_copy)
        return cleaned
