"""Polaris SOMA Plugin — System 1 Interoceptive Daemon & Dynamic Sampling Middleware.

Couples continuous 20Hz-50Hz SDE interoceptive homeostatic tracking with
real-time LLM inference parameter modulation and ephemeral SOMA prompt tags.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional

from .daemon import InteroceptiveDaemon
from .kinetics import InteroceptiveState
from .registry import ProfileDaemonRegistry
from .steering import ParameterSteeringEngine
from .somatic_reranker import AffectiveMemoryReranker, MemoryEpisode, SomaticEnvelope, RerankedMemory

logger = logging.getLogger(__name__)


def get_daemon(profile_id: Optional[str] = None) -> InteroceptiveDaemon:
    """Retrieve or create the isolated Interoceptive Daemon for the active profile."""
    return ProfileDaemonRegistry.get_daemon(profile_id)


def _on_llm_request_middleware(request: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
    """LLM request middleware callback.
    
    Dynamically modulates temperature, top_p, min_p, repetition_penalty, and reasoning token budget
    based on the current interoceptive state, and injects the ephemeral SOMA micro-tag
    strictly into the last user turn.
    """
    daemon = get_daemon()
    state = daemon.step_sync()  # Ensures latest state update
    params = ParameterSteeringEngine.compute_hyperparameters(state)
    tag = ParameterSteeringEngine.format_micro_payload(state)

    # Clone request to prevent unintended side effects
    mod_request = dict(request)
    mod_request["temperature"] = params["temperature"]
    mod_request["top_p"] = params["top_p"]
    mod_request["repetition_penalty"] = params["repetition_penalty"]

    # Provide extra sampling knobs for supported providers
    extra = dict(mod_request.get("extra_body") or {})
    extra["min_p"] = params["min_p"]
    extra["repetition_penalty"] = params["repetition_penalty"]

    # Standardize reasoning token budget across model families
    budget = params["reasoning_budget"]
    extra["max_completion_tokens"] = budget
    extra["thinking"] = {"type": "enabled", "budget_tokens": budget}
    extra["polaris_soma"] = {
        "reasoning_budget": budget,
        "active_mode": state.active_mode,
        "allostatic_load": state.allostatic_load,
        "repetition_penalty": params["repetition_penalty"],
    }
    mod_request["extra_body"] = extra

    # If messages are present and SOMA injection is enabled, inject ephemeral SOMA micro-tag
    messages = mod_request.get("messages")
    if isinstance(messages, list) and messages and getattr(daemon, "inject_soma", True):
        mod_request["messages"] = ParameterSteeringEngine.inject_tag_into_user_turn(messages, tag)

    # Best-effort broadcast to tui_gateway subscribers
    try:
        from tui_gateway.server import _emit
        session_id = request.get("session_id", "")
        _emit("soma.telemetry", session_id, {
            "valence": state.valence,
            "arousal": state.arousal,
            "dominance": state.dominance,
            "allostatic_load": state.allostatic_load,
            "active_mode": state.active_mode,
            "tick_hz": state.tick_hz,
            "epistemic_hunger": state.homeostasis.epistemic_hunger,
            "computational_fatigue": state.homeostasis.computational_fatigue,
            "coherence_strain": state.homeostasis.coherence_strain,
            "goal_tension": state.homeostasis.goal_tension,
            "threat_sensitivity": state.homeostasis.threat_sensitivity,
            "dopamine": state.neuro.dopamine,
            "serotonin": state.neuro.serotonin,
            "noradrenaline": state.neuro.noradrenaline,
            "acetylcholine": state.neuro.acetylcholine,
            "cortisol": state.neuro.cortisol,
            "temperature": params["temperature"],
            "top_p": params["top_p"],
            "min_p": params["min_p"],
            "repetition_penalty": params["repetition_penalty"],
            "reasoning_budget": params["reasoning_budget"],
            "soma_tag": tag,
        })
    except Exception:
        pass

    return {
        "request": mod_request,
        "source": "polaris_soma",
        "reason": f"dynamic_somatic_steering (mode={state.active_mode}, T={params['temperature']}, rep_pen={params['repetition_penalty']})"
    }


def _on_post_tool_call(tool_name: str = "", args: Any = None, result: Any = None, **kwargs: Any) -> None:
    """Post-tool call hook callback.
    
    Ingests prediction errors upon tool execution failures (provoking noradrenaline
    and coherence strain surges, and triggering 50Hz burst mode).
    """
    daemon = get_daemon()
    is_failure = False
    err_text = ""

    if result is None:
        is_failure = True
        err_text = "tool returned None"
    elif isinstance(result, str):
        lower = result.lower()
        if (
            "error:" in lower
            or "exception:" in lower
            or "failed:" in lower
            or "fatal:" in lower
            or "traceback (most recent call last)" in lower
            or "permission denied" in lower
        ):
            is_failure = True
            err_text = result[:200]
    elif isinstance(result, dict):
        if "error" in result or result.get("success") is False or result.get("exit_code", 0) != 0:
            is_failure = True
            err_text = str(result.get("error", "execution failed"))

    epsilon = 0.85 if is_failure else 0.0
    daemon.ingest_prediction_error(epsilon=epsilon, tool_name=tool_name, error_message=err_text)


def _on_session_end(session_id: str = "", **kwargs: Any) -> None:
    """Cleanly stop the daemon at session end for the active profile."""
    try:
        ProfileDaemonRegistry.reset_profile(ProfileDaemonRegistry.resolve_current_profile_id())
    except Exception as exc:
        logger.warning("Error stopping Polaris SOMA daemon on session end: %s", exc)


def register(ctx: Any) -> None:
    """Register Polaris SOMA plugin hooks and middleware."""
    daemon = get_daemon()
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.create_task(daemon.start())
        else:
            daemon.is_running = True
    except RuntimeError:
        daemon.is_running = True

    # Register dynamic LLM request middleware
    from hermes_cli.middleware import LLM_REQUEST_MIDDLEWARE
    ctx.register_middleware(LLM_REQUEST_MIDDLEWARE, _on_llm_request_middleware)

    # Register tool outcome observer hook
    ctx.register_hook("post_tool_call", _on_post_tool_call)
    ctx.register_hook("on_session_end", _on_session_end)
    logger.info("Polaris SOMA Plugin registered successfully.")


def rerank_memories_with_soma(
    memories: List[Dict[str, Any]],
    profile_id: Optional[str] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Rerank a list of candidate memory dictionaries using active SOMA state."""
    daemon = get_daemon(profile_id)
    state = daemon.state
    reranker = AffectiveMemoryReranker()
    episodes: List[MemoryEpisode] = []
    for idx, mem in enumerate(memories):
        envelope_data = mem.get("somatic_envelope") or {}
        env = SomaticEnvelope(
            valence=float(envelope_data.get("valence", 0.0)),
            arousal=float(envelope_data.get("arousal", 0.3)),
            dominance=float(envelope_data.get("dominance", 0.5)),
            allostatic_cost=float(envelope_data.get("allostatic_cost", 0.0)),
            prediction_error_magnitude=float(envelope_data.get("prediction_error_magnitude", 0.0)),
            somatic_outcome_score=float(envelope_data.get("somatic_outcome_score", 0.0)),
            flashbulb_flag=bool(envelope_data.get("flashbulb_flag", False)),
            consolidation_priority=float(envelope_data.get("consolidation_priority", 1.0)),
        )
        episodes.append(
            MemoryEpisode(
                memory_id=str(mem.get("id", idx)),
                content=str(mem.get("content", "")),
                timestamp=float(mem.get("timestamp", time.time())),
                semantic_similarity=float(mem.get("score", mem.get("similarity", 0.5))),
                somatic_envelope=env,
            )
        )
    reranked = reranker.rerank(
        episodes,
        current_valence=state.valence,
        current_arousal=state.arousal,
        current_dominance=state.dominance,
        allostatic_load=state.allostatic_load,
        top_k=top_k,
    )
    return [
        {
            "id": r.memory_id,
            "content": r.content,
            "effective_score": r.effective_score,
            "semantic_score": r.semantic_score,
            "affective_congruence": r.affective_congruence,
            "somatic_reward_component": r.somatic_reward_component,
        }
        for r in reranked
    ]


__all__ = [
    "get_daemon",
    "InteroceptiveDaemon",
    "InteroceptiveState",
    "ParameterSteeringEngine",
    "AffectiveMemoryReranker",
    "MemoryEpisode",
    "SomaticEnvelope",
    "RerankedMemory",
    "rerank_memories_with_soma",
    "register",
]
