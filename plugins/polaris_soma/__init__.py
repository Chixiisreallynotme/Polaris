"""Polaris SOMA Plugin — System 1 Interoceptive Daemon & Dynamic Sampling Middleware.

Couples continuous 20Hz-50Hz SDE interoceptive homeostatic tracking with
real-time LLM inference parameter modulation and ephemeral SOMA prompt tags.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable, Dict, Optional

from .daemon import InteroceptiveDaemon
from .kinetics import InteroceptiveState
from .steering import ParameterSteeringEngine

logger = logging.getLogger(__name__)

# Process-wide daemon instance (managed via lifecycle hooks)
_GLOBAL_DAEMON: Optional[InteroceptiveDaemon] = None


def get_daemon() -> InteroceptiveDaemon:
    """Retrieve or create the process-wide Interoceptive Daemon."""
    global _GLOBAL_DAEMON
    if _GLOBAL_DAEMON is None:
        _GLOBAL_DAEMON = InteroceptiveDaemon(base_hz=20.0, stress_hz=50.0)
    return _GLOBAL_DAEMON


def _on_llm_request_middleware(request: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
    """LLM request middleware callback.
    
    Dynamically modulates temperature, top_p, min_p, and reasoning token budget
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

    # Provide extra sampling knobs for supported providers
    extra = dict(mod_request.get("extra_body") or {})
    extra["min_p"] = params["min_p"]
    extra["polaris_soma"] = {
        "reasoning_budget": params["reasoning_budget"],
        "active_mode": state.active_mode,
        "allostatic_load": state.allostatic_load,
    }
    mod_request["extra_body"] = extra

    # If messages are present, inject ephemeral SOMA micro-tag into the active turn
    messages = mod_request.get("messages")
    if isinstance(messages, list) and messages:
        mod_request["messages"] = ParameterSteeringEngine.inject_tag_into_user_turn(messages, tag)

    return {
        "request": mod_request,
        "source": "polaris_soma",
        "reason": f"dynamic_somatic_steering (mode={state.active_mode}, T={params['temperature']})"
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
        # Look for explicit errors or tool failure indicators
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
    """Cleanly stop the daemon at session end."""
    global _GLOBAL_DAEMON
    if _GLOBAL_DAEMON is not None:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.create_task(_GLOBAL_DAEMON.stop())
            else:
                loop.run_until_complete(_GLOBAL_DAEMON.stop())
        except Exception:
            _GLOBAL_DAEMON.is_running = False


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
