"""Local tests for `why join` CLI and 127.0.0.1 token-protected web dashboard."""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
import urllib.request

from why.dashboard import LocalDashboardServer, build_join_state, recommend_role


def test_role_recommendation() -> None:
    assert "pretrain" in recommend_role(8.0)
    assert "pretrain" in recommend_role(24.0)
    assert "quality" in recommend_role(6.0)
    assert "quality" in recommend_role(4.0)
    assert "CPU" in recommend_role(0.0)


def test_dashboard_security_and_controls() -> None:
    state = build_join_state(node_id="test-node", override_vram_gib=8.0)
    srv = LocalDashboardServer(state=state, port=0)
    assert srv.host == "127.0.0.1"
    srv.start_background()
    try:
        base = f"http://127.0.0.1:{srv.port}"

        # 1. Missing token MUST be rejected with 403
        try:
            urllib.request.urlopen(f"{base}/api/status", timeout=3)
            raise AssertionError("Expected 403 without token")
        except urllib.error.HTTPError as e:
            assert e.code == 403

        # 2. Valid token GET /api/status succeeds
        req = urllib.request.Request(f"{base}/api/status", headers={"X-Why-Token": srv.session_token})
        with urllib.request.urlopen(req, timeout=3) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["node_id"] == "test-node"
            assert data["running"] is False

        # 3. Valid token POST /api/control toggles running & upload cap
        body = json.dumps({"running": True, "upload_cap_mbps": 25, "gaming_idle_mode": False}).encode("utf-8")
        req_post = urllib.request.Request(
            f"{base}/api/control",
            data=body,
            headers={"Content-Type": "application/json", "X-Why-Token": srv.session_token},
            method="POST",
        )
        with urllib.request.urlopen(req_post, timeout=3) as resp:
            assert resp.status == 200
            updated = json.loads(resp.read().decode("utf-8"))
            assert updated["running"] is True
            assert updated["upload_cap_mbps"] == 25
            assert updated["gaming_idle_mode"] is False
    finally:
        srv.close()


def test_cli_join_dry_run() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "why.cli", "join", "--dry-run", "--override-vram", "12.0"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert "pretrain" in out["assigned_role"]
    assert out["hardware"]["vram_gib"] == 12.0


if __name__ == "__main__":
    test_role_recommendation()
    test_dashboard_security_and_controls()
    test_cli_join_dry_run()
    print("ALL LOCAL UX DASHBOARD & JOIN CLI TESTS PASSED!")
