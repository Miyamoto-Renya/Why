"""Vendor Integration, Real TCP Socket Transport, & Fast Shard I/O Local Tests."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from why.config import load_config, register_vendor_paths  # noqa: E402
from why.data.r2_window import WhyRecord, pack_why_shard, unpack_why_shard  # noqa: E402
from why.launchers import export_all_launcher_specs  # noqa: E402
from why.pretrain.tcp_transport import TCPSlotSyncServer, tcp_submit_payload  # noqa: E402
from why.rl.sandbox_verifier import build_default_swe_tasks  # noqa: E402


def test_vendor_registry_and_node0_removed() -> None:
    assert not (PROJECT_ROOT / "pretrain").exists(), "Top-level pretrain/ should be moved into vendor/"
    assert not (PROJECT_ROOT / "vendor" / "pretrain" / "node0").exists(), "Duplicate node0 should be removed"
    vendors = register_vendor_paths()
    assert len(vendors) == 9
    assert all(vendors.values()), f"Missing vendor repos: {vendors}"


def test_real_tcp_socket_roundtrip() -> None:
    received = []

    def _handle(msg):
        received.append(msg)
        return {"ok": True, "echo_len": len(msg["payload"])}

    srv = TCPSlotSyncServer(_handle)
    host, port = srv.start()
    try:
        resp, wire_bytes = tcp_submit_payload(host, port, {"peer": "group-0", "payload": b"x" * 65536})
        assert resp["ok"] is True
        assert resp["echo_len"] == 65536
        assert wire_bytes > 65536
        assert srv.bytes_received == wire_bytes
    finally:
        srv.stop()


def test_verifiers_task_key_and_launchers() -> None:
    tasks = build_default_swe_tasks()
    k1 = tasks[0].verifiers_task_key()
    assert len(k1) == 64
    assert tasks[0].to_verifiers_task_data()["task_id"] == "swe_two_sum"

    cfg128 = load_config(PROJECT_ROOT / "configs" / "why_128b.toml")
    with tempfile.TemporaryDirectory() as tmp:
        specs = export_all_launcher_specs(cfg128, out_dir=tmp)
        for name in ("agora", "prime_rl", "kalavai", "pooled"):
            assert specs[name]["vendor_present"] is True
            assert len(specs[name]["command"]) >= 3
        assert (Path(tmp) / "agora_run.json").exists()


def test_fast_whyshard_200k_tokens_throughput() -> None:
    recs = [WhyRecord(f"r{i}", "foundation", list(range(1000, 3000))) for i in range(100)]
    t0 = time.perf_counter()
    blob, digest = pack_why_shard(recs)
    out_recs, _ = unpack_why_shard(blob, expected_sha256=digest)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert len(out_recs) == 100
    assert out_recs[0].tokens[:5] == [1000, 1001, 1002, 1003, 1004]
    assert dt_ms < 500.0, f"WhyShard 200k tokens roundtrip too slow: {dt_ms:.1f}ms"
    print(f"WhyShard 200k tokens pack+unpack+SHA256: {dt_ms:.1f} ms ({len(blob)/1024:.1f} KiB)")


if __name__ == "__main__":
    test_vendor_registry_and_node0_removed()
    test_real_tcp_socket_roundtrip()
    test_verifiers_task_key_and_launchers()
    test_fast_whyshard_200k_tokens_throughput()
    print("ALL VENDOR INTEGRATION & FAST I/O TESTS PASSED!")
