"""Comprehensive Test Suite for Polaris SOMA (System 1 Interoceptive Daemon & Middleware)."""

import pytest
import numpy as np

from plugins.polaris_soma.kinetics import HomeostaticVariables, NeuromodulatorState, InteroceptiveState
from plugins.polaris_soma.daemon import InteroceptiveDaemon
from plugins.polaris_soma.steering import ParameterSteeringEngine, SOMA_TAG_REGEX
from plugins.polaris_soma import _on_llm_request_middleware, _on_post_tool_call, register, get_daemon


def test_homeostatic_initialization():
    h = HomeostaticVariables()
    assert 0.0 <= h.epistemic_hunger <= 1.0
    assert 0.0 <= h.computational_fatigue <= 1.0
    assert 0.0 <= h.coherence_strain <= 1.0
    assert 0.0 <= h.goal_tension <= 1.0
    assert 0.0 <= h.threat_sensitivity <= 1.0

    n = NeuromodulatorState()
    assert 0.0 <= n.dopamine <= 1.0
    assert 0.0 <= n.serotonin <= 1.0
    assert 0.0 <= n.noradrenaline <= 1.0
    assert 0.0 <= n.acetylcholine <= 1.0
    assert 0.0 <= n.cortisol <= 1.0

    s = InteroceptiveState()
    assert -1.0 <= s.valence <= 1.0
    assert 0.0 <= s.arousal <= 1.0
    assert -1.0 <= s.dominance <= 1.0
    assert 0.0 <= s.allostatic_load <= 1.0
    assert s.active_mode in {"DEFAULT", "SEEK", "FATIGUE", "CRISIS"}


def test_euler_maruyama_sde_stepping():
    daemon = InteroceptiveDaemon(base_hz=20.0, stress_hz=50.0)
    initial_h = daemon.state.homeostasis.epistemic_hunger

    # Execute 50 discrete SDE integration steps
    for _ in range(50):
        state = daemon.step_sync()
        assert 0.0 <= state.homeostasis.epistemic_hunger <= 1.0
        assert 0.0 <= state.homeostasis.computational_fatigue <= 1.0
        assert 0.0 <= state.homeostasis.coherence_strain <= 1.0
        assert 0.0 <= state.homeostasis.goal_tension <= 1.0
        assert 0.0 <= state.homeostasis.threat_sensitivity <= 1.0
        assert 0.0 <= state.allostatic_load <= 1.0


def test_prediction_error_and_50hz_stress_burst():
    daemon = InteroceptiveDaemon(base_hz=20.0, stress_hz=50.0)
    assert daemon.current_hz == 20.0

    # Ingest severe tool failure / prediction error
    daemon.ingest_prediction_error(epsilon=0.90, tool_name="terminal", error_message="Fatal compile error")
    assert daemon.current_hz == 50.0
    assert daemon.state.tick_hz == 50.0
    assert daemon.state.neuro.noradrenaline > 0.40
    assert daemon.state.homeostasis.coherence_strain > 0.20

    # Stepping during burst maintains 50 Hz
    s = daemon.step_sync()
    assert s.tick_hz == 50.0


def test_parameter_steering_bounds():
    state = InteroceptiveState()
    params = ParameterSteeringEngine.compute_hyperparameters(state)

    # Invariant bounds
    assert 0.15 <= params["temperature"] <= 0.95
    assert 0.75 <= params["top_p"] <= 0.98
    assert 0.02 <= params["min_p"] <= 0.18
    assert 512 <= params["reasoning_budget"] <= 16384

    # Crisis mode: contraction & panic clamp
    state.active_mode = "CRISIS"
    state.homeostasis.threat_sensitivity = 0.85
    crisis_params = ParameterSteeringEngine.compute_hyperparameters(state)
    assert crisis_params["temperature"] <= 0.20
    assert crisis_params["reasoning_budget"] <= 2048

    # Seek mode: creative expansion
    state.active_mode = "SEEK"
    state.homeostasis.threat_sensitivity = 0.05
    state.homeostasis.epistemic_hunger = 0.80
    seek_params = ParameterSteeringEngine.compute_hyperparameters(state)
    assert seek_params["temperature"] >= 0.75


def test_soma_micro_tag_formatting_and_stripping():
    state = InteroceptiveState(
        valence=0.15,
        arousal=0.45,
        dominance=-0.10,
        allostatic_load=0.08,
        active_mode="DEFAULT"
    )
    tag = ParameterSteeringEngine.format_micro_payload(state)
    assert SOMA_TAG_REGEX.search(tag) is not None
    assert tag.startswith("[SOMA:V+0.15|A0.45|D-0.10|L0.08|M:DEFAULT]")

    text_with_tag = f"Implement the authentication route.\n\n{tag}"
    stripped = ParameterSteeringEngine.strip_soma_tags(text_with_tag)
    assert stripped == "Implement the authentication route."
    assert SOMA_TAG_REGEX.search(stripped) is None


def test_cache_invariant_micro_tag_injection():
    messages = [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": "Initial prompt"},
        {"role": "assistant", "content": "I will inspect the file."},
        {"role": "user", "content": "Second turn command"}
    ]
    tag = "[SOMA:V+0.20|A0.35|D+0.10|L0.05|M:DEFAULT]"
    injected = ParameterSteeringEngine.inject_tag_into_user_turn(messages, tag)

    # Invariants:
    # 1. Past conversation prefix MUST NOT change (guarantees KV cache hits)
    assert injected[0]["content"] == "You are Hermes."
    assert injected[1]["content"] == "Initial prompt"
    assert injected[2]["content"] == "I will inspect the file."

    # 2. Only the last user message carries the ephemeral SOMA tag
    assert injected[3]["content"] == f"Second turn command\n\n{tag}"


def test_llm_request_middleware():
    request = {
        "model": "deepseek/deepseek-r1",
        "temperature": 0.7,
        "messages": [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "User prompt"}
        ]
    }
    result = _on_llm_request_middleware(request)
    assert result["source"] == "polaris_soma"
    assert "request" in result
    mod_req = result["request"]
    assert 0.15 <= mod_req["temperature"] <= 0.95
    assert 0.75 <= mod_req["top_p"] <= 0.98
    assert "extra_body" in mod_req
    assert 0.02 <= mod_req["extra_body"]["min_p"] <= 0.18
    assert SOMA_TAG_REGEX.search(mod_req["messages"][-1]["content"]) is not None


def test_post_tool_call_hook():
    daemon = get_daemon()
    initial_strain = daemon.state.homeostasis.coherence_strain

    # Successful call
    _on_post_tool_call(tool_name="read_file", args={"path": "foo.py"}, result="content")
    assert daemon.state.neuro.dopamine >= 0.50

    # Failing call
    _on_post_tool_call(tool_name="terminal", args={"command": "cargo build"}, result="error: build failed with exit code 1")
    assert daemon.state.homeostasis.coherence_strain > initial_strain
    assert daemon.current_hz == 50.0


def test_plugin_registration():
    class DummyContext:
        def __init__(self):
            self.middleware = {}
            self.hooks = {}

        def register_middleware(self, kind, callback):
            self.middleware[kind] = callback

        def register_hook(self, name, callback):
            self.hooks[name] = callback

    ctx = DummyContext()
    register(ctx)
    assert "llm_request" in ctx.middleware
    assert "post_tool_call" in ctx.hooks
    assert "on_session_end" in ctx.hooks
