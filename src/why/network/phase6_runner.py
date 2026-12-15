"""Phase 6 4-Gate Real Multi-Process TCP, SIGKILL Hot-Swap, Coordinator, & 2-Tier Syncer Runner.

Validates:
  Gate 1: Live HTTP Coordinator (auth 401 guard, auto-role 8G/6G/CPU, heartbeat churn hot-swap)
  Gate 2: Real 4-Process TCP 1F1B Pipeline (zero shared memory, FP8/INT8 TCP wire, loss drops)
  Gate 3: Real OS `SIGKILL` (`kill -9`) of Stage 1 mid-training + `safetensors` hot-swap recovery
  Gate 4: 2-Tier Hierarchical Regional Syncer (3 regions x 4 groups = 12 workers, Byzantine
          filtering at regional tier, ~4x root ingress bandwidth reduction over real TCP)
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import pickle
import signal
import socket
import tempfile
import time
import urllib.error
from pathlib import Path
from typing import Any, Dict, List

import torch

from why.config import load_config
from why.model.slots import LogicalSlot
from why.network.coordinator import CoordinatorServer, CoordinatorState, coordinator_get, coordinator_post
from why.pretrain.hierarchical_sync import GlobalRootSyncer, RegionalSyncer
from why.pretrain.p2p_pipeline import run_stage0_step_over_tcp, run_stage_worker_process
from why.pretrain.runner import _corrupt_submission_byzantine, _generate_structured_batch, _make_optimizer
from why.pretrain.sync import SparseLoCoSlotCompressor
from why.pretrain.tcp_transport import tcp_recv_frame, tcp_send_frame
from why.worker import join_cluster


def _send_ctrl(addr: tuple[str, int], payload: Dict[str, Any]) -> Dict[str, Any]:
    with socket.create_connection(addr, timeout=10.0) as s:
        tcp_send_frame(s, pickle.dumps(payload))
        return pickle.loads(tcp_recv_frame(s))


def _run_gate1_coordinator() -> tuple[bool, Dict[str, Any]]:
    state = CoordinatorState(logical_slots=2, auth_secret="why-secret", heartbeat_timeout_sec=0.6)
    srv = CoordinatorServer(state, watchdog_interval_sec=0.15)
    url = srv.start()
    try:
        # Unauthorized rejection check
        unauth_rejected = False
        try:
            coordinator_post(url, "/register", {"auth_token": "wrong", "node_id": "bad"})
        except urllib.error.HTTPError as e:
            unauth_rejected = e.code == 401

        # Auto-role registration across 4 hardware tiers
        r_gpu0 = join_cluster(url, "gpu-8g-0", auth_token="why-secret", region="KR", override_vram_gib=8.0, override_tflops=25.0)
        r_gpu1 = join_cluster(url, "gpu-24g-1", auth_token="why-secret", region="JP", override_vram_gib=24.0, override_tflops=80.0)
        r_standby = join_cluster(url, "gpu-16g-sb", auth_token="why-secret", region="KR", standby=True, override_vram_gib=16.0, override_tflops=40.0)
        r_mid = join_cluster(url, "gpu-6g-qf", auth_token="why-secret", region="TW", override_vram_gib=6.0, override_tflops=10.0)
        r_cpu = join_cluster(url, "cpu-pc-0", auth_token="why-secret", region="KR", override_vram_gib=0.0, override_tflops=1.6)

        roles = {
            "gpu-8g-0": r_gpu0["registration"]["worker"]["role"],
            "gpu-24g-1": r_gpu1["registration"]["worker"]["role"],
            "gpu-6g-qf": r_mid["registration"]["worker"]["role"],
            "cpu-pc-0": r_cpu["registration"]["worker"]["role"],
        }

        # Keep gpu-8g-0 and gpu-16g-sb alive, let gpu-24g-1 miss heartbeats -> automatic hot-swap!
        for _ in range(5):
            time.sleep(0.18)
            coordinator_post(url, "/heartbeat", {"node_id": "gpu-8g-0"})
            coordinator_post(url, "/heartbeat", {"node_id": "gpu-16g-sb"})

        topo = coordinator_get(url, "/topology")
        replacements = topo["churn_replacements"]
        hotswap_ok = (
            len(replacements) >= 1
            and replacements[0]["dead_node"] == "gpu-24g-1"
            and replacements[0]["hotswap_node"] == "gpu-16g-sb"
            and topo["groups"]["0"]["1"] == "gpu-16g-sb"
        )
        passed = (
            unauth_rejected
            and roles["gpu-8g-0"] == "pretrain_slot"
            and roles["gpu-6g-qf"] == "quality_classifier"
            and roles["cpu-pc-0"] == "cpu_ingest_verifier"
            and hotswap_ok
        )
        return passed, {
            "unauth_401_rejected": unauth_rejected,
            "auto_assigned_roles": roles,
            "hotswap_event": replacements[0] if replacements else None,
        }
    finally:
        srv.stop()


def run_phase6_verification(
    cfg_path: str | Path,
    output_json: str | Path | None = None,
) -> Dict[str, Any]:
    t0 = time.time()
    cfg = load_config(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    # Gate 1: Live Coordinator HTTP + Auth + Auto-Role + Heartbeat Hot-Swap
    gate1_pass, gate1_info = _run_gate1_coordinator()

    # Gate 2 & 3: Real 4-Process TCP 1F1B Pipeline + Real OS `kill -9` Hot-Swap Recovery
    ctx = mp.get_context("spawn")
    ready_q = ctx.Queue()
    procs: Dict[int, mp.Process] = {}
    addrs: Dict[int, tuple[str, int]] = {}
    pids: Dict[int, int] = {}

    with tempfile.TemporaryDirectory(prefix="why_p6_p2p_") as tmp:
        ckpt_paths = {sid: str(Path(tmp) / f"slot_{sid}.safetensors") for sid in range(cfg.model.n_layers)}

        # Spawn Stages 3 -> 2 -> 1 in reverse order so each knows its downstream TCP address
        for sid in range(cfg.model.n_layers - 1, 0, -1):
            next_addr = addrs.get(sid + 1)
            p = ctx.Process(
                target=run_stage_worker_process,
                kwargs={
                    "cfg_path": str(cfg_path),
                    "slot_id": sid,
                    "listen_host": "127.0.0.1",
                    "listen_port": 0,
                    "next_addr": next_addr,
                    "ckpt_path": ckpt_paths[sid],
                    "load_from_ckpt": False,
                    "ready_queue": ready_q,
                    "use_cuda": False,  # CPU multi-proc avoids 4x CUDA context OOM on T4 while still proving real TCP!
                    "lr": 3e-3,
                },
            )
            p.start()
            info = ready_q.get(timeout=30.0)
            procs[sid] = p
            addrs[sid] = (info["host"], info["port"])
            pids[sid] = info["pid"]

        # Stage 0 driver (runs in main process, talks to Stage 1 over real TCP)
        torch.manual_seed(42)
        stage0 = LogicalSlot(0, cfg.model)
        stage0.train()
        opt0 = _make_optimizer(stage0, lr=3e-3, opt_name="adamw")
        tokens = _generate_structured_batch(1, 64, cfg.model.vocab_size, torch.device("cpu"), seed_offset=7)

        losses_before_kill: List[float] = []
        total_tcp_wire_bytes = 0
        try:
            for _ in range(4):
                res = run_stage0_step_over_tcp(stage0, opt0, tokens, addrs[1], cfg)
                losses_before_kill.append(round(res["total_loss"], 4))
                total_tcp_wire_bytes += res["wire_bytes"]

            # Gate 3: Brutally kill Stage 1 with OS SIGKILL (`kill -9`)!
            killed_pid = pids[1]
            os.kill(killed_pid, signal.SIGKILL)
            procs[1].join(timeout=5.0)
            sigkill_exit = procs[1].exitcode

            # Hot-swap replacement Stage 1 OS process from safetensors checkpoint!
            p1_new = ctx.Process(
                target=run_stage_worker_process,
                kwargs={
                    "cfg_path": str(cfg_path),
                    "slot_id": 1,
                    "listen_host": "127.0.0.1",
                    "listen_port": 0,
                    "next_addr": addrs[2],
                    "ckpt_path": ckpt_paths[1],
                    "load_from_ckpt": True,
                    "ready_queue": ready_q,
                    "use_cuda": False,
                    "lr": 3e-3,
                },
            )
            p1_new.start()
            new_info = ready_q.get(timeout=30.0)
            procs[1] = p1_new
            addrs[1] = (new_info["host"], new_info["port"])
            replacement_pid = new_info["pid"]

            losses_after_hotswap: List[float] = []
            for _ in range(4):
                res = run_stage0_step_over_tcp(stage0, opt0, tokens, addrs[1], cfg)
                losses_after_hotswap.append(round(res["total_loss"], 4))
                total_tcp_wire_bytes += res["wire_bytes"]
        finally:
            for sid, addr in addrs.items():
                try:
                    _send_ctrl(addr, {"cmd": "shutdown"})
                except Exception:
                    pass
            for p in procs.values():
                p.join(timeout=5.0)
                if p.is_alive():
                    p.terminate()

    gate2_pass = (losses_before_kill[-1] < losses_before_kill[0]) and (total_tcp_wire_bytes > 0)
    gate3_pass = (
        sigkill_exit == -signal.SIGKILL
        and replacement_pid != killed_pid
        and losses_after_hotswap[-1] < losses_before_kill[0]
    )

    # Gate 4: 2-Tier Hierarchical Regional Syncer (3 Regions x 4 Groups = 12 Workers, 1 Byzantine/Region)
    torch.manual_seed(42)
    canon_slot = LogicalSlot(1, cfg.model).to(device)
    regions = ["KR-JP", "EU", "US"]
    groups_per_region = 4

    root_syncer = GlobalRootSyncer(canon_slot, cfg.pretrain.sync, cfg.pretrain.security)
    regional_uplinks = []
    total_worker_wire_bytes = 0
    regional_rejected_all: List[str] = []

    base_offload = {k: v.detach().clone() for k, v in canon_slot.named_parameters() if v.requires_grad}
    # Common honest gradient direction + tiny per-worker noise
    honest_dir = {k: torch.randn_like(v) * 0.01 for k, v in base_offload.items()}

    for reg in regions:
        reg_syncer = RegionalSyncer(reg, canon_slot, cfg.pretrain.sync, cfg.pretrain.security)
        reg_subs = []
        for g in range(groups_per_region):
            pid = f"{reg}-g{g}"
            w_slot = copy.deepcopy(canon_slot).to(device)
            with torch.no_grad():
                for k, p in w_slot.named_parameters():
                    if p.requires_grad:
                        p.data.sub_(honest_dir[k] + torch.randn_like(p.data) * 0.002)
            comp = SparseLoCoSlotCompressor(canon_slot, cfg.pretrain.sync)
            sub = comp.compress_pseudo_gradients(pid, 1, 10, base_offload, w_slot)
            if g == groups_per_region - 1:
                sub = _corrupt_submission_byzantine(sub, "invert")
            total_worker_wire_bytes += sub.wire_bytes
            reg_subs.append(sub)

        ok_reg, reg_metrics, uplink = reg_syncer.aggregate_and_compress_for_root(
            slot_id=1, step=10, submissions=reg_subs, expected_groups=groups_per_region
        )
        assert ok_reg and uplink is not None
        regional_rejected_all.extend(reg_metrics.rejected_peers)
        regional_uplinks.append(uplink)

    root_ok, root_metrics, root_tcp_bytes = root_syncer.run_tcp_global_round(1, regional_uplinks)
    uplink_logical_bytes = sum(u.wire_bytes for u in regional_uplinks)
    bw_reduction_x = total_worker_wire_bytes / max(uplink_logical_bytes, 1)

    gate4_pass = (
        root_ok
        and len(regional_rejected_all) == 3
        and all(p.endswith("-g3") for p in regional_rejected_all)
        and bw_reduction_x >= 3.5
    )

    report: Dict[str, Any] = {
        "device": gpu_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "gate1_coordinator_and_autorole": gate1_info,
        "gate2_multiproc_tcp_pipeline": {
            "num_os_processes": cfg.model.n_layers,
            "losses_before_kill": losses_before_kill,
            "total_fp8_tcp_wire_bytes": total_tcp_wire_bytes,
        },
        "gate3_sigkill_hotswap": {
            "killed_stage1_pid": killed_pid,
            "sigkill_exitcode": sigkill_exit,
            "replacement_stage1_pid": replacement_pid,
            "losses_after_hotswap": losses_after_hotswap,
        },
        "gate4_hierarchical_2tier_sync": {
            "regions": regions,
            "total_worker_groups": len(regions) * groups_per_region,
            "regional_byzantine_rejected": regional_rejected_all,
            "worker_wire_bytes_total": total_worker_wire_bytes,
            "root_wire_bytes_total": uplink_logical_bytes,
            "root_bandwidth_reduction_x": round(bw_reduction_x, 2),
            "root_tcp_bytes_received": root_tcp_bytes,
            "global_merge_ok": root_ok,
        },
        "gates": {
            "gate1_coordinator_auth_heartbeat": gate1_pass,
            "gate2_multiproc_tcp_1f1b": gate2_pass,
            "gate3_os_sigkill_hotswap": gate3_pass,
            "gate4_hierarchical_2tier_syncer": gate4_pass,
            "all_passed": gate1_pass and gate2_pass and gate3_pass and gate4_pass,
        },
    }

    if output_json:
        Path(output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Why? Phase 6 P2P Network 4-Gate Verification")
    parser.add_argument("--config", type=str, default="configs/why_dev.toml")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    rep = run_phase6_verification(cfg_path=args.config, output_json=args.output_json)
    print(json.dumps(rep, indent=2))
    if not rep["gates"]["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
