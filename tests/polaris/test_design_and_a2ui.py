"""Comprehensive Test Suite for Polaris Apple HIG Design & A2UI Streaming Cockpit."""

import pytest
from pathlib import Path
from fastapi.testclient import TestClient
from fastapi import FastAPI

from plugins.polaris_a2ui.a2ui_stream import A2UIStreamManager
from plugins.polaris_a2ui.router import polaris_router
from plugins.polaris_a2ui import register, get_stream_manager


def test_polaris_north_star_logo_file():
    logo_path = Path(__file__).parent.parent.parent / "web" / "src" / "components" / "PolarisNorthStarLogo.tsx"
    assert logo_path.exists()
    content = logo_path.read_text(encoding="utf-8")
    assert "PolarisNorthStarLogo" in content
    assert "#38BDF8" in content  # Cyan accent
    assert "#6366F1" in content  # Indigo accent
    assert "polaris-stellar-core" in content
    assert "M50 5" in content     # North ray elongated along phi


def test_apple_hig_and_liquid_glass_css():
    css_path = Path(__file__).parent.parent.parent / "web" / "src" / "index.css"
    assert css_path.exists()
    content = css_path.read_text(encoding="utf-8")
    assert "--polaris-oled-bg: #060709;" in content
    assert "--polaris-card-surface: #0E1117;" in content
    assert ".liquid-glass" in content
    assert "blur(28px)" in content
    assert "saturate(190%)" in content
    assert "inset 0 1px 0 0 rgba(255, 255, 255, 0.12)" in content
    # Ensure pedestrian fonts are banned
    assert "Roboto" not in content
    assert "Arial" not in content


def test_emil_kowalski_motion_primitives():
    motion_path = Path(__file__).parent.parent.parent / "web" / "src" / "lib" / "motion.ts"
    assert motion_path.exists()
    content = motion_path.read_text(encoding="utf-8")
    assert "stiffness: 180" in content
    assert "damping: 22" in content
    assert "fadeInScale" in content
    assert "drawerSlideUp" in content


def test_a2ui_streaming_manager():
    mgr = A2UIStreamManager()
    mgr.on_stream_start("session-1")
    mgr.on_stream_delta(delta="Hello ", session_id="session-1")
    mgr.on_stream_delta(delta="Polaris!", session_id="session-1")

    status = mgr.get_stream_status("session-1")
    assert status["active"] is True
    assert status["tokens"] == 2
    assert status["chars"] == 14
    assert status["recent_text"] == "Hello Polaris!"

    mgr.on_stream_end("session-1")
    status_ended = mgr.get_stream_status("session-1")
    assert status_ended["active"] is False


def test_polaris_fastapi_endpoints():
    app = FastAPI()
    app.include_router(polaris_router)
    client = TestClient(app)

    # 1. Health endpoint
    res_health = client.get("/api/polaris/health")
    assert res_health.status_code == 200
    data_health = res_health.json()
    assert data_health["status"] == "healthy"
    assert data_health["companion"] == "PAUL"
    assert "version" in data_health

    # 2. Telemetry endpoint
    res_telem = client.get("/api/polaris/telemetry")
    assert res_telem.status_code == 200
    data_telem = res_telem.json()
    assert "valence" in data_telem
    assert "arousal" in data_telem
    assert "dominance" in data_telem
    assert "allostatic_load" in data_telem
    assert "active_mode" in data_telem
    assert "tick_hz" in data_telem

    # 3. Cockpit state endpoint
    res_cockpit = client.get("/api/polaris/cockpit?session_id=session-test")
    assert res_cockpit.status_code == 200
    data_cockpit = res_cockpit.json()
    assert data_cockpit["theme"]["background"] == "#0B0D13"
    assert data_cockpit["theme"]["surface"] == "rgba(15, 17, 23, 0.75)"
    assert data_cockpit["motion"]["spring_k"] == 180
    assert data_cockpit["motion"]["spring_c"] == 22

    # 4. Stimulus endpoint (with loopback auth header)
    from plugins.polaris_a2ui.router import POLARIS_STIMULUS_SECRET
    res_stimulus = client.post(
        "/api/polaris/stimulus",
        headers={"X-Polaris-Key": POLARIS_STIMULUS_SECRET},
        json={"novelty": 0.8, "pleasantness": 0.5, "goal_congruence": 0.6, "coping": 0.7}
    )
    assert res_stimulus.status_code == 200
    assert res_stimulus.json()["status"] == "ok"


def test_plugin_registration():
    class DummyContext:
        def __init__(self):
            self.hooks = {}

        def register_hook(self, name, callback):
            self.hooks[name] = callback

    ctx = DummyContext()
    register(ctx)
    assert "on_stream_start" in ctx.hooks
    assert "on_stream_delta" in ctx.hooks
    assert "on_stream_end" in ctx.hooks
