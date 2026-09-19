"""Polaris Quarantine Plugin — Autonomous Tool Discovery & Security Quarantine Engine.

Integrates pre-execution fail-closed guardrails with automatic capability gap
detection and NVIDIA SkillSpector quarantine sandboxing.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from .engine import QuarantineEngine
from .guardrails import SecurityGuardrailEngine

logger = logging.getLogger(__name__)

_GLOBAL_ENGINE: Optional[QuarantineEngine] = None


def get_engine() -> QuarantineEngine:
    """Retrieve or create process-wide QuarantineEngine."""
    global _GLOBAL_ENGINE
    if _GLOBAL_ENGINE is None:
        _GLOBAL_ENGINE = QuarantineEngine(failure_threshold=2, free_energy_threshold=0.70)
    return _GLOBAL_ENGINE


def _on_pre_tool_call(tool_name: str = "", args: Any = None, **kwargs: Any) -> Optional[Dict[str, str]]:
    """Fail-closed pre_tool_call security hook.
    
    Blocks unauthorized syscalls, dangerous commands, directory traversals,
    and credential leaks before the tool executes.
    """
    if not isinstance(args, dict):
        return None
    return SecurityGuardrailEngine.evaluate_tool_call(tool_name, args)


def _on_post_tool_call(tool_name: str = "", args: Any = None, result: Any = None, **kwargs: Any) -> None:
    """Post-tool call observer hook for capability gap detection."""
    is_failure = False
    context = ""

    if result is None:
        is_failure = True
        context = "Tool returned None"
    elif isinstance(result, str):
        lower = result.lower()
        if (
            "error:" in lower
            or "failed:" in lower
            or "not found" in lower
            or "command not found" in lower
            or "module not found" in lower
            or "permission denied" in lower
        ):
            is_failure = True
            context = result[:300]
    elif isinstance(result, dict):
        if "error" in result or result.get("success") is False or result.get("exit_code", 0) != 0:
            is_failure = True
            context = str(result.get("error", "execution failure"))

    engine = get_engine()
    engine.record_tool_result(tool_name, success=(not is_failure), context=context)


def register(ctx: Any) -> None:
    """Register Polaris Quarantine hooks with Hermes PluginContext."""
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("post_tool_call", _on_post_tool_call)
    logger.info("Polaris Quarantine Plugin registered successfully.")
