"""Polaris Cockpit & Telemetry FastAPI Router (/api/polaris/*).

Provides real-time endpoints for the frontend cockpit to query interoceptive
telemetry, streaming state, sovereign companion health, and Apple HIG theme configurations.
"""

from __future__ import annotations

import logging
from typing import Any, Dict
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

logger = logging.getLogger(__name__)

polaris_router = APIRouter(prefix="/api/polaris", tags=["polaris"])


class StimulusRequest(BaseModel):
    novelty: float = 0.5
    pleasantness: float = 0.0
    goal_congruence: float = 0.0
    coping: float = 0.5


@polaris_router.get("/health")
async def get_polaris_health() -> Dict[str, Any]:
    """Returns Polaris system health, version, and companion identity."""
    return {
        "status": "healthy",
        "engine": "Polaris Recursive Harness",
        "companion": "PAUL",
        "version": "1.0.0",
        "upstream_base": "NousResearch/hermes-agent",
        "pillars": {
            "soma": "active",
            "quarantine": "active",
            "a2ui": "active",
            "tom": "active",
            "sync": "active"
        }
    }


@polaris_router.get("/telemetry")
async def get_soma_telemetry() -> Dict[str, Any]:
    """Returns real-time SOMA interoceptive telemetry."""
    try:
        from plugins.polaris_soma import get_daemon
        from plugins.polaris_soma.steering import ParameterSteeringEngine
        daemon = get_daemon()
        state = daemon.step_sync()
        hyperparams = ParameterSteeringEngine.compute_hyperparameters(state)
        tag = ParameterSteeringEngine.format_micro_payload(state)

        return {
            "valence": state.valence,
            "arousal": state.arousal,
            "dominance": state.dominance,
            "allostatic_load": state.allostatic_load,
            "active_mode": state.active_mode,
            "tick_hz": state.tick_hz,
            "homeostasis": {
                "epistemic_hunger": state.homeostasis.epistemic_hunger,
                "computational_fatigue": state.homeostasis.computational_fatigue,
                "coherence_strain": state.homeostasis.coherence_strain,
                "goal_tension": state.homeostasis.goal_tension,
                "threat_sensitivity": state.homeostasis.threat_sensitivity,
            },
            "neuromodulators": {
                "dopamine": state.neuro.dopamine,
                "serotonin": state.neuro.serotonin,
                "noradrenaline": state.neuro.noradrenaline,
                "acetylcholine": state.neuro.acetylcholine,
                "cortisol": state.neuro.cortisol,
            },
            "hyperparameters": hyperparams,
            "soma_tag": tag
        }
    except Exception as exc:
        logger.error("Failed to fetch SOMA telemetry: %s", exc)
        return {
            "valence": 0.0,
            "arousal": 0.3,
            "dominance": 0.5,
            "allostatic_load": 0.05,
            "active_mode": "DEFAULT",
            "tick_hz": 20.0,
            "error": str(exc)
        }


@polaris_router.get("/cockpit")
async def get_cockpit_state(session_id: str = Query("default")) -> Dict[str, Any]:
    """Returns active UI cockpit state, Apple HIG tokens, and stream telemetry."""
    from .a2ui_stream import A2UIStreamManager
    from . import get_stream_manager

    stream_mgr = get_stream_manager()
    stream_info = stream_mgr.get_stream_status(session_id)

    return {
        "theme": {
            "background": "#060709",
            "surface": "#0E1117",
            "border": "rgba(255, 255, 255, 0.08)",
            "accent_cyan": "#38BDF8",
            "accent_indigo": "#6366F1",
            "blur": "28px",
            "saturate": "190%"
        },
        "motion": {
            "spring_k": 180,
            "spring_c": 22
        },
        "streaming": stream_info
    }


@polaris_router.post("/stimulus")
async def post_stimulus(req: StimulusRequest) -> Dict[str, Any]:
    """Ingests a stimulus to perturb affective interoception."""
    try:
        from plugins.polaris_soma import get_daemon
        daemon = get_daemon()
        # Non-blocking prediction error / stimulus adjustment
        if req.goal_congruence < 0:
            daemon.ingest_prediction_error(
                epsilon=abs(req.goal_congruence),
                tool_name="user_stimulus"
            )
        else:
            daemon.ingest_prediction_error(
                epsilon=0.0,
                tool_name="user_stimulus"
            )
        state = daemon.step_sync()
        return {"status": "ok", "active_mode": state.active_mode, "valence": state.valence}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
