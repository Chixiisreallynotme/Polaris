"""Comprehensive Tests for Neuromodulator Steering, Damasio Reranker, and Gateway Telemetry."""

import pytest
from plugins.polaris_soma.kinetics import InteroceptiveState
from plugins.polaris_soma.steering import ParameterSteeringEngine
from plugins.polaris_soma.somatic_reranker import (
    AffectiveMemoryReranker,
    MemoryEpisode,
    SomaticEnvelope,
)
from plugins.polaris_soma import _on_llm_request_middleware
from tui_gateway.server import _methods


def test_temperature_expanded_range_and_yerkes_dodson():
    """Verify Temperature spans [0.10, 1.20] with adrenergic modulation."""
    state = InteroceptiveState()

    # Extreme crisis mode with high threat contracts to 0.10
    state.active_mode = "CRISIS"
    state.homeostasis.threat_sensitivity = 0.95
    params_crisis = ParameterSteeringEngine.compute_hyperparameters(state)
    assert params_crisis["temperature"] == pytest.approx(0.10)

    # Brainstorming / seek mode with high curiosity and dopamine expands to >= 0.85
    state.active_mode = "SEEK"
    state.homeostasis.threat_sensitivity = 0.05
    state.homeostasis.epistemic_hunger = 0.95
    state.neuro.dopamine = 0.90
    state.neuro.noradrenaline = 0.85  # Divergent exploration
    params_seek = ParameterSteeringEngine.compute_hyperparameters(state)
    assert params_seek["temperature"] >= 0.85
    assert params_seek["temperature"] <= 1.20


def test_dynamic_repetition_penalty():
    """Verify repetition penalty in [1.0, 1.60] via striatal balance."""
    state = InteroceptiveState()
    
    # Baseline
    params = ParameterSteeringEngine.compute_hyperparameters(state)
    assert 1.0 <= params["repetition_penalty"] <= 1.60
    assert "repetition_penalty" in params

    # High strain, low dopamine (perseverative attractor looping) spikes penalty
    state.homeostasis.coherence_strain = 0.90
    state.neuro.dopamine = 0.05
    state.neuro.serotonin = 0.10
    params_loop = ParameterSteeringEngine.compute_hyperparameters(state)
    assert params_loop["repetition_penalty"] > 1.20


def test_min_p_precision_demand():
    """Verify Min-P dynamic range [0.02, 0.18] driven by ACh * NA."""
    state = InteroceptiveState()
    
    # High precision focus (high ACh and high NA)
    state.neuro.acetylcholine = 0.95
    state.neuro.noradrenaline = 0.95
    state.allostatic_load = 0.50
    params_prec = ParameterSteeringEngine.compute_hyperparameters(state)
    assert params_prec["min_p"] >= 0.15
    assert params_prec["min_p"] <= 0.18


def test_llm_request_middleware_provider_injection():
    """Verify LLM request middleware forwards thinking tokens and repetition penalty."""
    sample_request = {
        "model": "claude-3-7-sonnet",
        "messages": [{"role": "user", "content": "Analyze system architecture"}],
        "temperature": 0.7,
    }
    
    res = _on_llm_request_middleware(sample_request)
    mod_req = res["request"]
    
    assert "repetition_penalty" in mod_req
    assert 1.0 <= mod_req["repetition_penalty"] <= 1.60
    assert 0.10 <= mod_req["temperature"] <= 1.20
    
    # Extra body provider thinking payload
    extra = mod_req.get("extra_body", {})
    assert "thinking" in extra
    assert extra["thinking"]["type"] == "enabled"
    assert extra["thinking"]["budget_tokens"] >= 512
    assert "max_completion_tokens" in extra


def test_damasio_somatic_memory_reranking():
    """Verify Damasio somatic marker reranks memories according to emotional salience."""
    reranker = AffectiveMemoryReranker()
    
    # Candidate 1: High semantic match, but negative somatic outcome (prior traumatic failure)
    ep1 = MemoryEpisode(
        memory_id="mem_1",
        content="Dangerous command execution",
        timestamp=1000.0,
        semantic_similarity=0.92,
        somatic_envelope=SomaticEnvelope(
            valence=-0.8,
            arousal=0.9,
            dominance=-0.5,
            allostatic_cost=0.7,
            prediction_error_magnitude=0.9,
            somatic_outcome_score=-0.8,
            flashbulb_flag=True,
            consolidation_priority=0.9,
        )
    )
    
    # Candidate 2: Moderate semantic match, but positive somatic outcome (safe success)
    ep2 = MemoryEpisode(
        memory_id="mem_2",
        content="Safe verified sandbox execution",
        timestamp=1005.0,
        semantic_similarity=0.80,
        somatic_envelope=SomaticEnvelope(
            valence=0.7,
            arousal=0.3,
            dominance=0.8,
            allostatic_cost=0.1,
            prediction_error_magnitude=0.05,
            somatic_outcome_score=0.9,
            flashbulb_flag=False,
            consolidation_priority=0.8,
        )
    )
    
    # Under high allostatic load and current positive valence:
    results = reranker.rerank(
        candidates=[ep1, ep2],
        current_valence=0.5,
        current_arousal=0.3,
        current_dominance=0.7,
        allostatic_load=0.6,
        top_k=2
    )
    
    assert len(results) == 2
    # Candidate 2 gets boosted by positive somatic reward, while Candidate 1 gets penalized by negative somatic outcome
    assert results[0].memory_id == "mem_2"


def test_session_soma_state_rpc_handler():
    """Verify session.soma_state RPC endpoint registered in tui_gateway."""
    assert "session.soma_state" in _methods
    handler = _methods["session.soma_state"]
    
    res = handler("req-123", {"profile": "default"})
    assert res["id"] == "req-123"
    assert "result" in res
    
    result = res["result"]
    assert "valence" in result
    assert "arousal" in result
    assert "hyperparameters" in result
    assert "temperature" in result["hyperparameters"]
    assert "repetition_penalty" in result["hyperparameters"]
    assert "soma_tag" in result
