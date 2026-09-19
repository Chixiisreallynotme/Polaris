"""Polaris A2UI Plugin — Cockpit Streaming & FastAPI Integration."""

from __future__ import annotations

import logging
from typing import Any, Optional

from .a2ui_stream import A2UIStreamManager
from .router import polaris_router

logger = logging.getLogger(__name__)

_GLOBAL_STREAM_MANAGER: Optional[A2UIStreamManager] = None


def get_stream_manager() -> A2UIStreamManager:
    global _GLOBAL_STREAM_MANAGER
    if _GLOBAL_STREAM_MANAGER is None:
        _GLOBAL_STREAM_MANAGER = A2UIStreamManager()
    return _GLOBAL_STREAM_MANAGER


def register(ctx: Any) -> None:
    """Register Polaris A2UI stream observer hooks."""
    stream_mgr = get_stream_manager()

    ctx.register_hook("on_stream_start", stream_mgr.on_stream_start)
    ctx.register_hook("on_stream_delta", stream_mgr.on_stream_delta)
    ctx.register_hook("on_stream_end", stream_mgr.on_stream_end)
    logger.info("Polaris A2UI Plugin registered successfully.")
