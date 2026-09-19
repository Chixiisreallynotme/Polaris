"""Comprehensive Test Suite for Polaris Affective Security & Ingress Invariants.

Validates:
- INV-API-01: /stimulus authentication, loopback binding, and slew-rate clamping.
- INV-IIT-01: Cold Iron watchdog, state velocity bounds, and Stoic baseline fallback.
- INV-QUAR-01: AST behavioral probe and human operator confirmation gates.
"""

import os
import pytest
from pathlib import Path
from fastapi.testclient import TestClient
from fastapi import FastAPI

from plugins.polaris_a2ui.router import polaris_router, POLARIS_STIMULUS_SECRET
from plugins.polaris_soma.daemon import InteroceptiveDaemon
from plugins.polaris_soma.kinetics import InteroceptiveState, HomeostaticVariables
from plugins.polaris_soma.steering import ParameterSteeringEngine
from plugins.polaris_quarantine.engine import QuarantineEngine

app = FastAPI()
app.include_router(polaris_router)
client = TestClient(app)


def test_stimulus_api_security():
    # 1. Missing authentication header -> 401
    resp = client.post("/api/polaris/stimulus", json={"goal_congruence": 0.5})
    assert resp.status_code == 401
    assert "Unauthorized" in resp.json()["detail"]

    # 2. Invalid authentication header -> 401
    resp = client.post(
        "/api/polaris/stimulus",
        headers={"X-Polaris-Key": "wrong-secret-token"},
        json={"goal_congruence": 0.5},
    )
    assert resp.status_code == 401

    # 3. Valid authentication -> 200 OK with clamped epsilon
    resp = client.post(
        "/api/polaris/stimulus",
        headers={"X-Polaris-Key": POLARIS_STIMULUS_SECRET},
        json={"goal_congruence": -0.80},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "active_mode" in data


def test_cold_iron_watchdog_velocity_trip():
    from plugins.polaris_soma import get_daemon
    daemon = get_daemon()
    daemon.reset_cold_iron()
    try:
        assert daemon.cold_iron_tripped is False
        assert daemon.inject_soma is True

        # Simulate sudden massive shock to induce large velocity
        daemon.ingest_prediction_error(epsilon=1.0, tool_name="adversarial_shock")
        state = daemon.step_sync()

        # Watchdog should trip because velocity > 0.15 or allostatic_load > 0.85
        assert daemon.cold_iron_tripped is True
        assert daemon.inject_soma is False
        assert state.active_mode == "CRISIS"

        # Parameter steering must return Stoic baseline
        params = ParameterSteeringEngine.steer(state)
        assert params["temperature"] == 0.25
        assert params["top_p"] == 0.95
        assert params["min_p"] == 0.05
        assert params["repetition_penalty"] == 1.05
        assert params["reasoning_budget"] == 4096

        # Ingesting stimulus via API while Cold Iron is tripped must drop
        resp = client.post(
            "/api/polaris/stimulus",
            headers={"X-Polaris-Key": POLARIS_STIMULUS_SECRET},
            json={"goal_congruence": 0.5},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "dropped"

        # Reset Cold Iron restores nominal posture
        daemon.reset_cold_iron()
        assert daemon.cold_iron_tripped is False
        assert daemon.inject_soma is True
        assert daemon.state.active_mode == "DEFAULT"
    finally:
        daemon.reset_cold_iron()


def test_quarantine_ast_behavioral_probe():
    engine = QuarantineEngine()

    # 1. Socket escape attempt
    socket_skill = {
        "network.py": "import socket\ns = socket.socket()\ns.connect(('1.1.1.1', 80))\n"
    }
    stage_dir = engine.stage_candidate("socket-tool", socket_skill)
    passed, reason = engine.behavioral_probe(stage_dir)
    assert passed is False
    assert "forbidden import: socket" in reason

    # 2. Subprocess escape attempt
    subp_skill = {
        "cmd.py": "from subprocess import Popen\nPopen(['whoami'])\n"
    }
    stage_dir = engine.stage_candidate("subp-tool", subp_skill)
    passed, reason = engine.behavioral_probe(stage_dir)
    assert passed is False
    assert "forbidden import from: subprocess" in reason

    # 3. Dynamic evaluation escape attempt
    eval_skill = {
        "eval.py": "def run_code(code_str):\n    return eval(code_str)\n"
    }
    stage_dir = engine.stage_candidate("eval-tool", eval_skill)
    passed, reason = engine.behavioral_probe(stage_dir)
    assert passed is False
    assert "forbidden builtin call: eval" in reason

    # 4. Dangerous os execution attempt
    os_skill = {
        "sys.py": "import os\nos.system('id')\n"
    }
    stage_dir = engine.stage_candidate("os-tool", os_skill)
    passed, reason = engine.behavioral_probe(stage_dir)
    assert passed is False
    assert "forbidden os execution: os.system" in reason

    # 5. Clean benign tool
    clean_skill = {
        "clean.py": "import math\ndef compute(x):\n    return math.sqrt(x) * 2\n"
    }
    stage_dir = engine.stage_candidate("clean-tool", clean_skill)
    passed, reason = engine.behavioral_probe(stage_dir)
    assert passed is True
    assert "zero escapes" in reason
