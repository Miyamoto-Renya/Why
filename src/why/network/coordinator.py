"""Public Coordinator Server: Auth, Hardware-Aware Role Assignment, & Heartbeat Churn Watchdog.

Zero external dependencies (stdlib ThreadingHTTPServer + JSON) so it runs on any
minimal VPS ($10/mo) or locally for multi-process P2P testing.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
import urllib.request


@dataclass
class RegisteredWorker:
    node_id: str
    region: str
    vram_gib: float
    tflops_est: float
    bw_mbps: float
    host: str
    port: int
    role: str                    # "pretrain_slot" | "quality_classifier" | "cpu_ingest_verifier"
    tflops_tier: str             # "tier_high" | "tier_mid" | "tier_low"
    assigned_group: Optional[int] = None
    assigned_slot: Optional[int] = None
    last_heartbeat: float = field(default_factory=time.time)
    alive: bool = True


def classify_worker_role(vram_gib: float, tflops_est: float) -> Tuple[str, str]:
    """Automatically assign worker role & speed tier from probed hardware."""
    if vram_gib >= 8.0:
        role = "pretrain_slot"
    elif vram_gib >= 4.0:
        role = "quality_classifier"
    else:
        role = "cpu_ingest_verifier"

    if tflops_est >= 50.0:
        tier = "tier_high"
    elif tflops_est >= 15.0:
        tier = "tier_mid"
    else:
        tier = "tier_low"
    return role, tier


class CoordinatorState:
    """Thread-safe cluster topology, auth token validation, and heartbeat churn manager."""

    def __init__(
        self,
        logical_slots: int = 4,
        auth_secret: str = "why-p2p-token",
        heartbeat_timeout_sec: float = 5.0,
    ):
        self.logical_slots = logical_slots
        self.auth_secret = auth_secret
        self.heartbeat_timeout_sec = heartbeat_timeout_sec
        self._lock = threading.Lock()
        self.workers: Dict[str, RegisteredWorker] = {}
        self.groups: Dict[int, Dict[int, str]] = {}          # group_id -> {slot_id: node_id}
        self.standby_pretrain: List[str] = []
        self.churn_replacements: List[Dict[str, Any]] = []

    def _assign_slot_locked(self, w: RegisteredWorker) -> None:
        # Fill any vacant slot in an existing group first (hot-swap priority!)
        for gid, slot_map in sorted(self.groups.items()):
            for sid in range(self.logical_slots):
                if sid not in slot_map:
                    slot_map[sid] = w.node_id
                    w.assigned_group = gid
                    w.assigned_slot = sid
                    return
        # Otherwise open a new elastic pipeline group
        new_gid = len(self.groups)
        self.groups[new_gid] = {0: w.node_id}
        w.assigned_group = new_gid
        w.assigned_slot = 0

    def register(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if payload.get("auth_token") != self.auth_secret:
            return 401, {"error": "unauthorized"}

        node_id = str(payload["node_id"])
        vram_gib = float(payload.get("vram_gib", 0.0))
        tflops_est = float(payload.get("tflops_est", 0.0))
        role, tier = classify_worker_role(vram_gib, tflops_est)

        with self._lock:
            w = RegisteredWorker(
                node_id=node_id,
                region=str(payload.get("region", "LOCAL")),
                vram_gib=vram_gib,
                tflops_est=tflops_est,
                bw_mbps=float(payload.get("bw_mbps", 80.0)),
                host=str(payload.get("host", "127.0.0.1")),
                port=int(payload.get("port", 0)),
                role=role,
                tflops_tier=tier,
                last_heartbeat=time.time(),
                alive=True,
            )
            self.workers[node_id] = w

            if role == "pretrain_slot":
                if payload.get("standby", False):
                    self.standby_pretrain.append(node_id)
                else:
                    self._assign_slot_locked(w)

            return 200, {"status": "registered", "worker": asdict(w)}

    def heartbeat(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        node_id = str(payload.get("node_id", ""))
        with self._lock:
            w = self.workers.get(node_id)
            if w is None:
                return 404, {"error": "unknown_worker"}
            w.last_heartbeat = time.time()
            w.alive = True
            group_peers = {}
            if w.assigned_group is not None and w.assigned_group in self.groups:
                for sid, nid in self.groups[w.assigned_group].items():
                    peer = self.workers[nid]
                    group_peers[str(sid)] = {"node_id": nid, "host": peer.host, "port": peer.port, "alive": peer.alive}
            return 200, {
                "status": "ok",
                "role": w.role,
                "assigned_group": w.assigned_group,
                "assigned_slot": w.assigned_slot,
                "group_peers": group_peers,
            }

    def reap_dead_workers(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
        """Detect missed heartbeats and hot-swap standby workers into vacated slots."""
        t = now if now is not None else time.time()
        events: List[Dict[str, Any]] = []
        with self._lock:
            for w in self.workers.values():
                if w.alive and (t - w.last_heartbeat) > self.heartbeat_timeout_sec:
                    w.alive = False
                    if w.assigned_group is not None and w.assigned_slot is not None:
                        gid, sid = w.assigned_group, w.assigned_slot
                        if self.groups.get(gid, {}).get(sid) == w.node_id:
                            del self.groups[gid][sid]
                        replacement_id = None
                        while self.standby_pretrain:
                            cand_id = self.standby_pretrain.pop(0)
                            cand = self.workers.get(cand_id)
                            if cand and cand.alive:
                                self.groups[gid][sid] = cand_id
                                cand.assigned_group = gid
                                cand.assigned_slot = sid
                                replacement_id = cand_id
                                break
                        evt = {
                            "dead_node": w.node_id,
                            "group_id": gid,
                            "slot_id": sid,
                            "hotswap_node": replacement_id,
                        }
                        self.churn_replacements.append(evt)
                        events.append(evt)
        return events

    def topology(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "logical_slots": self.logical_slots,
                "workers": {k: asdict(v) for k, v in self.workers.items()},
                "groups": {str(g): dict(sm) for g, sm in self.groups.items()},
                "standby_pretrain": list(self.standby_pretrain),
                "churn_replacements": list(self.churn_replacements),
            }


class CoordinatorServer:
    """Live HTTP JSON Coordinator server with background heartbeat churn watchdog."""

    def __init__(
        self,
        state: CoordinatorState,
        host: str = "127.0.0.1",
        port: int = 0,
        watchdog_interval_sec: float = 0.5,
    ):
        self.state = state
        self.watchdog_interval_sec = watchdog_interval_sec
        self._stop = threading.Event()

        state_ref = self.state

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # quiet

            def _send(self, code: int, obj: Dict[str, Any]) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/topology":
                    self._send(200, state_ref.topology())
                else:
                    self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                if self.path == "/register":
                    code, resp = state_ref.register(payload)
                    self._send(code, resp)
                elif self.path == "/heartbeat":
                    code, resp = state_ref.heartbeat(payload)
                    self._send(code, resp)
                else:
                    self._send(404, {"error": "not_found"})

        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self.host, self.port = self._httpd.server_address
        self._srv_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._wd_thread = threading.Thread(target=self._watchdog_loop, daemon=True)

    def _watchdog_loop(self) -> None:
        while not self._stop.is_set():
            self.state.reap_dead_workers()
            self._stop.wait(self.watchdog_interval_sec)

    def start(self) -> str:
        self._srv_thread.start()
        self._wd_thread.start()
        return f"http://{self.host}:{self.port}"

    def stop(self) -> None:
        self._stop.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._srv_thread.join(timeout=2.0)
        self._wd_thread.join(timeout=2.0)


def coordinator_post(base_url: str, path: str, payload: Dict[str, Any], timeout: float = 5.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def coordinator_get(base_url: str, path: str, timeout: float = 5.0) -> Dict[str, Any]:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))
