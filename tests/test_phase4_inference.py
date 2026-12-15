"""Phase 4 Pure-Python Local Unit Tests (Elastic Pool, Failover, Dual-Mode Routing, Unified CLI)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from why.config import load_config  # noqa: E402
from why.inference.pool import ElasticInferencePool, InferenceNode  # noqa: E402


def test_elastic_regional_pool_and_failover() -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "why_128b.toml")
    pool = ElasticInferencePool(cfg)
    pool.register_node(InferenceNode("kr-32g", "KR", 32.0, 10.0))
    pool.register_node(InferenceNode("jp-24g", "JP", 24.0, 25.0))
    pool.register_node(InferenceNode("kr-24g", "KR", 24.0, 14.0))
    pool.register_node(InferenceNode("tw-16g", "TW", 16.0, 32.0))
    pool.register_node(InferenceNode("sg-48g", "SG", 48.0, 50.0))
    pool.register_node(InferenceNode("us-80g", "US", 80.0, 150.0))

    allocs = pool.build_pool()
    assert [lid for a in allocs for lid in a.layer_ids] == list(range(64))
    assert all(a.region != "US" for a in allocs)

    rebal = pool.evict_and_rebalance("kr-32g")
    assert [lid for a in rebal for lid in a.layer_ids] == list(range(64))
    assert "kr-32g" not in [a.node_id for a in rebal]

    r_conf = pool.route_request(confidential=True, local_gpu_vram_gib=24.0)
    assert r_conf.mode == "offline_32b" and r_conf.in_place_ttt_allowed

    r_pub = pool.route_request(confidential=False, dedicated_session=False)
    assert r_pub.mode == "p2p_128b_pool" and not r_pub.in_place_ttt_allowed


def test_unified_cli_verify() -> None:
    for cfile in ("configs/why_128b.toml", "configs/why_dev.toml"):
        env = {"PYTHONPATH": str(PROJECT_ROOT / "src")}
        p = subprocess.run(
            [sys.executable, "-m", "why.cli", "verify", "--config", str(PROJECT_ROOT / cfile)],
            capture_output=True,
            text=True,
            env=env,
        )
        assert p.returncode == 0, p.stderr
        assert '"status": "OK"' in p.stdout


if __name__ == "__main__":
    test_elastic_regional_pool_and_failover()
    test_unified_cli_verify()
    print("ALL LOCAL PHASE 4 INFERENCE & CLI TESTS PASSED!")
