"""Phase 6 Pure-Python Local Tests (Coordinator HTTP, Auth, Auto-Role Worker, Heartbeat Hot-Swap, CLI)."""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.error
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from why.network.coordinator import (  # noqa: E402
    CoordinatorServer,
    CoordinatorState,
    coordinator_get,
    coordinator_post,
)
from why.worker import join_cluster, probe_local_hardware  # noqa: E402


def test_hardware_auto_role_probe() -> None:
    assert probe_local_hardware(override_vram_gib=24.0, override_tflops=80.0).recommended_role == "pretrain_slot"
    assert probe_local_hardware(override_vram_gib=8.0, override_tflops=20.0).recommended_role == "pretrain_slot"
    assert probe_local_hardware(override_vram_gib=6.0, override_tflops=12.0).recommended_role == "quality_classifier"
    assert probe_local_hardware(override_vram_gib=0.0, override_tflops=1.0).recommended_role == "cpu_ingest_verifier"


def test_coordinator_http_auth_and_heartbeat_hotswap() -> None:
    state = CoordinatorState(logical_slots=2, auth_secret="tok123", heartbeat_timeout_sec=0.4)
    srv = CoordinatorServer(state, watchdog_interval_sec=0.1)
    url = srv.start()
    try:
        # 401 unauthorized
        try:
            coordinator_post(url, "/register", {"auth_token": "bad", "node_id": "x"})
            raise AssertionError("Expected 401")
        except urllib.error.HTTPError as e:
            assert e.code == 401

        join_cluster(url, "n0", auth_token="tok123", override_vram_gib=8.0, override_tflops=20.0)
        join_cluster(url, "n1", auth_token="tok123", override_vram_gib=8.0, override_tflops=20.0)
        join_cluster(url, "sb", auth_token="tok123", standby=True, override_vram_gib=16.0, override_tflops=40.0)

        for _ in range(5):
            time.sleep(0.12)
            coordinator_post(url, "/heartbeat", {"node_id": "n0"})
            coordinator_post(url, "/heartbeat", {"node_id": "sb"})

        topo = coordinator_get(url, "/topology")
        assert topo["groups"]["0"]["1"] == "sb"
        assert topo["churn_replacements"][0]["dead_node"] == "n1"
    finally:
        srv.stop()


def test_cli_worker_probe() -> None:
    p = subprocess.run(
        [sys.executable, "-m", "why.cli", "worker", "--probe", "--override-vram", "6.0"],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(PROJECT_ROOT / "src")},
    )
    assert p.returncode == 0, p.stderr
    assert '"recommended_role": "quality_classifier"' in p.stdout


if __name__ == "__main__":
    test_hardware_auto_role_probe()
    test_coordinator_http_auth_and_heartbeat_hotswap()
    test_cli_worker_probe()
    print("ALL LOCAL PHASE 6 COORDINATOR & AUTO-ROLE WORKER TESTS PASSED!")
