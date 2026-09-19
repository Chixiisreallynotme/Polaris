"""Polaris A2UI Streaming Observer & Cockpit Delta Handler.

Maintains out-of-band streaming telemetry buffers for the frontend
cockpit and visualizers without mutating the active token stream.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class StreamSessionBuffer:
    """Buffer for an active token streaming session."""
    session_id: str
    start_time: float = field(default_factory=time.time)
    token_count: int = 0
    characters_streamed: int = 0
    last_delta: str = ""
    is_active: bool = True
    chunks: List[str] = field(default_factory=list)


class A2UIStreamManager:
    """Manages streaming observers for the Polaris Cockpit."""

    def __init__(self, max_retained_chunks: int = 50):
        self.max_retained_chunks = max_retained_chunks
        self.active_streams: Dict[str, StreamSessionBuffer] = {}

    def on_stream_start(self, session_id: str = "default", **kwargs: Any) -> None:
        """Invoked when model begins generating a response."""
        self.active_streams[session_id] = StreamSessionBuffer(session_id=session_id)
        logger.debug("Polaris A2UI: Stream started for session %s", session_id)

    def on_stream_delta(self, delta: str = "", session_id: str = "default", **kwargs: Any) -> None:
        """Observer callback for each emitted token delta."""
        if not delta:
            return
        buffer = self.active_streams.get(session_id)
        if buffer is None:
            buffer = StreamSessionBuffer(session_id=session_id)
            self.active_streams[session_id] = buffer

        buffer.token_count += 1
        buffer.characters_streamed += len(delta)
        buffer.last_delta = delta
        buffer.chunks.append(delta)
        if len(buffer.chunks) > self.max_retained_chunks:
            buffer.chunks.pop(0)

    def on_stream_end(self, session_id: str = "default", **kwargs: Any) -> None:
        """Invoked when model completion concludes."""
        buffer = self.active_streams.get(session_id)
        if buffer:
            buffer.is_active = False
            logger.debug(
                "Polaris A2UI: Stream completed for %s (%d tokens, %d chars)",
                session_id, buffer.token_count, buffer.characters_streamed
            )

    def get_stream_status(self, session_id: str = "default") -> Dict[str, Any]:
        """Returns snapshot of current streaming status for UI telemetry."""
        buffer = self.active_streams.get(session_id)
        if not buffer:
            return {"active": False, "tokens": 0, "chars": 0, "recent_text": ""}
        return {
            "active": buffer.is_active,
            "tokens": buffer.token_count,
            "chars": buffer.characters_streamed,
            "recent_text": "".join(buffer.chunks[-10:])
        }
