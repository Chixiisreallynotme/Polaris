"""Tests for Polaris Upstream Sync Automation Pipeline, FastAPI Routes, and Server Parity."""

import os
import stat
import subprocess
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from plugins.polaris_soma.registry import ProfileDaemonRegistry


def test_profile_daemon_registry_isolation():
    """Verify multi-tenant profile isolation: separate profiles have distinct SDE states."""
    ProfileDaemonRegistry.reset_all()

    daemon_a = ProfileDaemonRegistry.get_daemon("profile-research")
    daemon_b = ProfileDaemonRegistry.get_daemon("profile-coder")

    assert daemon_a is not daemon_b
    assert "profile-research" in ProfileDaemonRegistry.list_profiles()
    assert "profile-coder" in ProfileDaemonRegistry.list_profiles()

    # Ingest prediction error stress perturbation on daemon A
    for _ in range(5):
        daemon_a.ingest_prediction_error(0.85)
        daemon_a.step_sync()

    state_a = daemon_a.step_sync()
    state_b = daemon_b.step_sync()

    # Profile A has evolved away from baseline; Profile B remained intact
    assert state_a.allostatic_load != state_b.allostatic_load
    assert state_a.homeostasis.threat_sensitivity != state_b.homeostasis.threat_sensitivity

    # Reset single profile
    ProfileDaemonRegistry.reset_profile("profile-research")
    assert "profile-research" not in ProfileDaemonRegistry.list_profiles()
    assert "profile-coder" in ProfileDaemonRegistry.list_profiles()

    ProfileDaemonRegistry.reset_all()
    assert len(ProfileDaemonRegistry.list_profiles()) == 0


def test_fastapi_polaris_router_mounting_and_health():
    """Verify /api/polaris/* routes are mounted in web_server.app and port 9119 parity."""
    from hermes_cli.web_server import app, start_server
    import inspect

    # Verify default port is 9119
    sig = inspect.signature(start_server)
    assert sig.parameters["port"].default == 9119, "Default server port must be 9119"

    client = TestClient(app)
    resp = client.get("/api/polaris/health")
    assert resp.status_code == 200
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["companion"] == "PAUL"
    assert "pillars" in data


def test_sync_upstream_script_properties():
    """Verify scripts/sync_upstream.sh exists, is executable, and responds to --help."""
    script_path = Path("scripts/sync_upstream.sh")
    assert script_path.exists(), "scripts/sync_upstream.sh must exist"
    
    mode = script_path.stat().st_mode
    assert bool(mode & stat.S_IXUSR), "scripts/sync_upstream.sh must be executable"

    res = subprocess.run(["bash", str(script_path), "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "Usage" in res.stdout
    assert "--dry-run" in res.stdout


def test_github_workflow_configuration():
    """Verify .github/workflows/sync-upstream.yml exists and has proper cron and commands."""
    wf_path = Path(".github/workflows/sync-upstream.yml")
    assert wf_path.exists(), "Workflow file must exist"
    content = wf_path.read_text(encoding="utf-8")
    assert "0 3 * * *" in content
    assert "scripts/sync_upstream.sh" in content
    assert "workflow_dispatch" in content


def test_dockerfile_and_s6_overlay_integrity():
    """Verify Dockerfile and s6-overlay supervision configurations remain intact."""
    df_path = Path("Dockerfile")
    assert df_path.exists()
    content = df_path.read_text(encoding="utf-8")
    assert "s6-overlay" in content
    assert "/init" in content

    s6_dir = Path("docker/s6-rc.d")
    assert s6_dir.exists() and s6_dir.is_dir()
