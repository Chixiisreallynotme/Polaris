"""Polaris Theory of Mind (ToM) Plugin — Sovereign Companion Paul.

Provides continuous Bayesian cognitive fatigue tracking, 32-dimensional stylometric
resonance with strict distance gating (Dist <= 0.22), and anticipatory shadow branch execution.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from .fatigue import CognitiveFatigueTracker
from .shadow_branch import ShadowBranchEngine, ShadowBranchInfo
from .stylometry import StylometryEngine, StylometricProfile, DIMENSION_NAMES

logger = logging.getLogger(__name__)

# Process-wide singletons
_GLOBAL_FATIGUE_TRACKER: Optional[CognitiveFatigueTracker] = None
_GLOBAL_STYLOMETRY_ENGINE: Optional[StylometryEngine] = None
_GLOBAL_SHADOW_ENGINE: Optional[ShadowBranchEngine] = None


def get_fatigue_tracker() -> CognitiveFatigueTracker:
    """Retrieve or initialize the global Cognitive Fatigue Tracker."""
    global _GLOBAL_FATIGUE_TRACKER
    if _GLOBAL_FATIGUE_TRACKER is None:
        _GLOBAL_FATIGUE_TRACKER = CognitiveFatigueTracker()
    return _GLOBAL_FATIGUE_TRACKER


def get_stylometry_engine() -> StylometryEngine:
    """Retrieve or initialize the global Stylometry Engine."""
    global _GLOBAL_STYLOMETRY_ENGINE
    if _GLOBAL_STYLOMETRY_ENGINE is None:
        _GLOBAL_STYLOMETRY_ENGINE = StylometryEngine(distance_threshold=0.22)
    return _GLOBAL_STYLOMETRY_ENGINE


def get_shadow_engine() -> ShadowBranchEngine:
    """Retrieve or initialize the global Shadow Branch Engine."""
    global _GLOBAL_SHADOW_ENGINE
    if _GLOBAL_SHADOW_ENGINE is None:
        _GLOBAL_SHADOW_ENGINE = ShadowBranchEngine()
    return _GLOBAL_SHADOW_ENGINE


def _on_llm_request_middleware(request: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
    """LLM request middleware callback for Theory of Mind tracking.
    
    Extracts direct user turns from conversation history, updates the cognitive
    fatigue score and calibrates the stylometric centroid out-of-band.
    """
    fatigue_tracker = get_fatigue_tracker()
    stylometry_engine = get_stylometry_engine()

    messages = request.get("messages")
    user_turns: List[str] = []

    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    user_turns.append(content.strip())

    if user_turns:
        # Update user stylometric centroid
        stylometry_engine.calibrate_from_turns(user_turns)
        # Ingest latest user turn into fatigue tracker
        fatigue_tracker.record_user_turn(user_turns[-1])

    fatigue_score = fatigue_tracker.get_fatigue()
    zone = fatigue_tracker.get_zone()
    strategy = fatigue_tracker.get_adaptation_strategy()

    mod_request = dict(request)
    extra = dict(mod_request.get("extra_body") or {})
    tom_payload: Dict[str, Any] = {
        "cognitive_fatigue": fatigue_score,
        "fatigue_zone": zone,
        "adaptation_strategy": strategy,
        "has_calibrated_style": stylometry_engine.user_centroid is not None,
    }

    if fatigue_score > 0.60:
        tom_payload["directive"] = "USER FATIGUE ELEVATED: Deliver concise, direct, high-signal response without preamble or redundant exposition."
        current_max = mod_request.get("max_tokens") or extra.get("max_completion_tokens") or 4096
        mod_request["max_tokens"] = min(current_max, 1024)
        extra["max_completion_tokens"] = min(current_max, 1024)

    extra["polaris_tom"] = tom_payload
    mod_request["extra_body"] = extra

    return {
        "request": mod_request,
        "source": "polaris_tom",
        "reason": f"tom_adaptation (zone={zone}, phi={fatigue_score:.2f})",
    }


def validate_outbound_style(draft_text: str) -> Tuple[bool, float, Dict[str, Any]]:
    """Verify that an outbound draft satisfies Dist(Psi_draft, Psi_user) <= 0.22."""
    engine = get_stylometry_engine()
    return engine.check_style_distance(draft_text)


def register(plugin_manager: Any) -> None:
    """Register Polaris ToM plugin hooks and middleware."""
    logger.info("Registering Polaris Theory of Mind (Paul) plugin")
    if hasattr(plugin_manager, "register_middleware"):
        plugin_manager.register_middleware("llm_request", _on_llm_request_middleware)
