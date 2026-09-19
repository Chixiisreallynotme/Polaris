"""Mathematical, Thermodynamic, and Numerical Invariant Tests for Polaris SOMA."""

import threading
import numpy as np
import pytest

from plugins.polaris_soma.daemon import InteroceptiveDaemon
from plugins.polaris_soma import _on_session_end, ProfileDaemonRegistry


def test_skorokhod_boundary_reflection():
    """Verify Skorokhod reflection folds values cleanly across [0, 1]."""
    daemon = InteroceptiveDaemon()
    
    # Negative values fold to positive
    test_vec = np.array([-0.05, 0.50, 1.05, -0.20, 1.15])
    reflected = daemon._reflect_bounds(test_vec)
    
    assert reflected[0] == pytest.approx(0.05)
    assert reflected[1] == pytest.approx(0.50)
    assert reflected[2] == pytest.approx(0.95)
    assert reflected[3] == pytest.approx(0.20)
    assert reflected[4] == pytest.approx(0.85)
    assert np.all((reflected >= 0.0) & (reflected <= 1.0))


def test_ness_solenoidal_flow_drift():
    """Verify solenoidal flow tensor Q is antisymmetric and generates non-zero circulation."""
    daemon = InteroceptiveDaemon()
    
    # Antisymmetry: Q = -Q^T
    assert np.allclose(daemon.Q, -daemon.Q.T)
    
    # Perturbed state produces solenoidal drift orthogonal to surprisal gradient
    delta = np.array([0.1, 0.0, -0.1, 0.05, -0.05])
    flow = np.dot(daemon.Q, delta)
    
    # Orthogonality: delta^T * Q * delta = 0 for any antisymmetric Q
    assert pytest.approx(float(np.dot(delta, flow)), abs=1e-9) == 0.0
    assert np.any(np.abs(flow) > 0.0)


def test_slew_rate_limiter_and_barrier_damping():
    """Verify INV-SOMA-01: prediction error does not induce jump discontinuities > MAX_SLEW."""
    daemon = InteroceptiveDaemon()
    init_threat = daemon.state.homeostasis.threat_sensitivity
    
    # Single massive prediction error (epsilon = 1.0)
    daemon.ingest_prediction_error(epsilon=1.0, tool_name="test_tool")
    delta_threat = daemon.state.homeostasis.threat_sensitivity - init_threat
    
    # Must be bounded by MAX_SLEW_DELTA (0.15)
    assert delta_threat <= 0.15 + 1e-6
    
    # Drive near boundary to test cubic barrier damping
    daemon.state.homeostasis.threat_sensitivity = 0.85
    daemon.ingest_prediction_error(epsilon=1.0, tool_name="test_tool")
    # Due to barrier damping, growth is heavily constrained
    assert daemon.state.homeostasis.threat_sensitivity <= 1.0


def test_reentrant_lock_concurrency_safety():
    """Verify thread-safe execution under concurrent sync and async access."""
    daemon = InteroceptiveDaemon(base_hz=50.0)
    errors = []

    def worker_step():
        try:
            for _ in range(50):
                daemon.step_sync()
        except Exception as exc:
            errors.append(exc)

    def worker_stimulus():
        try:
            for i in range(50):
                daemon.ingest_prediction_error(epsilon=0.5 if i % 2 == 0 else 0.1)
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=worker_step),
        threading.Thread(target=worker_step),
        threading.Thread(target=worker_stimulus),
    ]

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0
    assert 0.0 <= daemon.state.homeostasis.threat_sensitivity <= 1.0


def test_allostatic_load_stability_and_half_life():
    """Verify recalibrated allostatic kinetics settle at sub-critical equilibrium."""
    daemon = InteroceptiveDaemon()
    
    # Step simulation until steady state
    for _ in range(1000):
        daemon._compute_step(dt=0.1)
        
    steady_wear = (
        0.35 * daemon.state.homeostasis.coherence_strain +
        0.25 * daemon.state.homeostasis.computational_fatigue +
        0.40 * daemon.state.homeostasis.threat_sensitivity
    )
    
    # Theoretical equilibrium ratio is 0.004 / 0.008 = 0.50
    assert daemon.state.allostatic_load == pytest.approx(0.5 * steady_wear, abs=0.02)
    assert daemon.state.allostatic_load < 0.30  # Does NOT run away to 1.0


def test_session_end_teardown_no_name_error():
    """Verify _on_session_end executes cleanly via ProfileDaemonRegistry without NameError."""
    # Ensure a daemon is registered for default profile
    d = ProfileDaemonRegistry.get_daemon("default")
    assert d is not None
    
    # Invoke session end hook
    _on_session_end(session_id="test_session_123")
    # Verified no NameError or unhandled exception raised
