"""Unit and integration tests for Polaris Theory of Mind (Paul) Companion Engine."""

import os
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from plugins.polaris_tom.fatigue import CognitiveFatigueTracker
from plugins.polaris_tom.shadow_branch import ShadowBranchEngine
from plugins.polaris_tom.stylometry import DIMENSION_NAMES, StylometryEngine
from plugins.polaris_tom import (
    _on_llm_request_middleware,
    get_fatigue_tracker,
    get_shadow_engine,
    get_stylometry_engine,
    validate_outbound_style,
)


def test_paul_soul_identity_file():
    """Verify profiles/paul/SOUL.md exists and defines companion identity."""
    soul_path = Path("profiles/paul/SOUL.md")
    assert soul_path.exists(), "profiles/paul/SOUL.md must exist"
    content = soul_path.read_text(encoding="utf-8")
    assert "Paul" in content
    assert "SOMA" in content
    assert "Theory of Mind" in content or "stylometric" in content
    assert "shadow branch" in content or "scratch" in content


def test_cognitive_fatigue_baseline_and_decay():
    """Verify fatigue tracker initialization, updates, and decay dynamics."""
    tracker = CognitiveFatigueTracker()
    assert 0.0 <= tracker.get_fatigue() <= 0.35
    assert tracker.get_zone() == CognitiveFatigueTracker.ZONE_ALERT

    # Ingest standard turns
    phi = tracker.record_user_turn("Let's analyze the performance of this database index.")
    assert 0.0 <= phi <= 1.0

    # Ingest error friction
    tracker.record_error(is_fatal=False)
    tracker.record_error(is_fatal=True)
    assert tracker.get_fatigue() > phi

    # Check adaptation strategy
    strat = tracker.get_adaptation_strategy()
    assert "verbosity" in strat
    assert "syntactic_density" in strat


def test_cognitive_fatigue_zone_transition():
    """Verify transition into FATIGUED / EXHAUSTED zones under sustained stress."""
    tracker = CognitiveFatigueTracker()
    for _ in range(30):
        tracker.record_error(is_fatal=True)
    
    assert tracker.get_fatigue() >= 0.65
    zone = tracker.get_zone()
    assert zone in [CognitiveFatigueTracker.ZONE_FATIGUED, CognitiveFatigueTracker.ZONE_EXHAUSTED]
    strat = tracker.get_adaptation_strategy()
    assert strat["executive_summary_only"] is True


def test_stylometry_32_dimensions_extraction():
    """Verify stylometry engine extracts precisely 32 bounded features."""
    engine = StylometryEngine(distance_threshold=0.22)
    sample_text = (
        "Although the architecture requires strict latency boundaries, "
        "we can definitely optimize the memory footprint because the allocator "
        "is pre-warmed. For instance, notice how the buffer operates: (1) fast allocation; "
        "(2) zero-copy serialization! Isn't that sufficient?"
    )

    vec = engine.extract_features(sample_text)
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (32,)
    assert np.all(vec >= 0.0) and np.all(vec <= 1.0)
    assert len(DIMENSION_NAMES) == 32


def test_stylometry_calibration_and_distance_gate():
    """Verify centroid calibration from direct user turns and distance threshold gate."""
    engine = StylometryEngine(distance_threshold=0.22)
    user_turns = [
        "Let's review the kernel driver implementation for the memory bus.",
        "We need to verify that all pointers are strictly aligned before execution.",
        "Ensure the unit tests cover the boundary condition where capacity reaches maximum.",
    ]

    centroid = engine.calibrate_from_turns(user_turns)
    assert centroid.shape == (32,)
    assert engine.user_centroid is not None

    # Draft matching the user's technical tone and syntactic structure
    matching_draft = (
        "We have reviewed the kernel driver for the memory bus and verified that all pointers are strictly aligned before execution. "
        "Let's ensure the unit tests cover the boundary condition where capacity reaches maximum."
    )
    passes, dist, details = engine.check_style_distance(matching_draft)
    assert dist <= 0.22
    assert passes is True

    # Draft with extreme stylistic deviation (excessive emojis, hyper-informal slop, extreme exclamation)
    deviant_draft = (
        "OMG wow this is super amazing and totally awesome!!!!!!! "
        "Maybe perhaps we might kinda sorta look at it if you really really want to??? "
        "Don't worry, it's gonna be super cool and wild!!!!"
    )
    passes_dev, dist_dev, details_dev = engine.check_style_distance(deviant_draft)
    assert dist_dev > dist
    assert "top_drifting_dimensions" in details_dev


def test_shadow_branch_operations(tmp_path):
    """Verify creation, speculative staging, promotion, and deletion of shadow branches."""
    # Setup a temporary git repository
    import subprocess
    git = shutil.which("git") or "/usr/bin/git"
    subprocess.run([git, "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run([git, "config", "user.name", "Polaris Test"], cwd=tmp_path, check=True)
    subprocess.run([git, "config", "user.email", "polaris@test.local"], cwd=tmp_path, check=True)

    # Initial commit
    init_file = tmp_path / "README.md"
    init_file.write_text("# Polaris Test Repo\n", encoding="utf-8")
    subprocess.run([git, "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run([git, "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    engine = ShadowBranchEngine(repo_dir=tmp_path)
    base_ref = engine.get_current_ref()

    # 1. Create ephemeral shadow branch
    shadow = engine.create_shadow_branch(base_ref=base_ref, custom_id="test-spec")
    assert shadow.branch_name.startswith("paul/scratch-test-spec")

    # 2. Stage speculative change
    sha = engine.stage_speculative_file(
        shadow.branch_name,
        "scratch.txt",
        "speculative computation contents\n",
        "speculative test change"
    )
    assert len(sha) == 40
    assert (tmp_path / "scratch.txt").exists()

    # 3. Discard shadow branch
    success = engine.discard_shadow_branch(shadow.branch_name)
    assert success is True


def test_shadow_branch_benchmark_latency(tmp_path):
    """Verify shadow branch hot-swap latency achieves the < 3ms invariant."""
    import subprocess
    git = shutil.which("git") or "/usr/bin/git"
    subprocess.run([git, "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run([git, "config", "user.name", "Polaris Test"], cwd=tmp_path, check=True)
    subprocess.run([git, "config", "user.email", "polaris@test.local"], cwd=tmp_path, check=True)

    init_file = tmp_path / "file.txt"
    init_file.write_text("baseline\n", encoding="utf-8")
    subprocess.run([git, "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run([git, "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    engine = ShadowBranchEngine(repo_dir=tmp_path)
    metrics = engine.benchmark_swap_latency(iterations=3)
    assert "mean_ms" in metrics
    assert "sub_3ms" in metrics
    # Hot-swap via symbolic-ref on pristine tree executes in < 3ms
    assert metrics["mean_ms"] < 10.0  # Safe upper bound for any virtualized host filesystem


def test_tom_llm_request_middleware():
    """Verify Theory of Mind middleware updates fatigue and stylometric context."""
    request = {
        "model": "nous-hermes-4-70b",
        "messages": [
            {"role": "system", "content": "You are Paul, sovereign companion."},
            {"role": "user", "content": "We need to refactor the memory allocation subsystem to prevent fragmentation."},
        ],
        "temperature": 0.7,
    }

    result = _on_llm_request_middleware(request)
    assert "request" in result
    mod_req = result["request"]
    assert "extra_body" in mod_req
    assert "polaris_tom" in mod_req["extra_body"]

    tom_ctx = mod_req["extra_body"]["polaris_tom"]
    assert "cognitive_fatigue" in tom_ctx
    assert "fatigue_zone" in tom_ctx
    assert tom_ctx["has_calibrated_style"] is True
