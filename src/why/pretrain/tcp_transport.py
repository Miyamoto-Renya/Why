"""Real TCP Socket Transport & FragmentManager Integration (OpenDecoupledDiloco).

Directly imports `FragmentManager` from `pretrain/OpenDecoupledDiloco/open_diloco/fragment_manager.py`
and implements its exact `!Q` length-prefixed binary TCP wire protocol for real
cross-process / cross-machine SparseLoCo slot synchronization.
"""

from __future__ import annotations

import importlib.util
import pickle
import socket
import struct
import threading
from typing import Any, Callable, Optional, Tuple

from why.config import VENDOR_PATHS

# Exact wire header from OpenDecoupledDiloco/open_diloco/decoupled_diloco.py
TCP_HEADER = struct.Struct("!Q")


def load_vendored_fragment_manager():
    """Directly load `FragmentManager` from pretrain/OpenDecoupledDiloco without hivemind."""
    mod_path = VENDOR_PATHS["open_diloco"] / "open_diloco" / "fragment_manager.py"
    spec = importlib.util.spec_from_file_location("_why_vendored_fragment_manager", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load vendored FragmentManager at {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FragmentManager


def tcp_send_frame(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(TCP_HEADER.pack(len(payload)) + payload)


def tcp_recv_frame(sock: socket.socket) -> bytes:
    hdr = _recv_exact(sock, TCP_HEADER.size)
    length = TCP_HEADER.unpack(hdr)[0]
    return _recv_exact(sock, length)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError(f"TCP peer closed early ({len(buf)}/{n} bytes)")
        buf.extend(chunk)
    return bytes(buf)


class TCPSlotSyncServer:
    """Real TCP server receiving serialized SparseLoCo CompressedSlotSubmissions."""

    def __init__(self, handler: Callable[[Any], Any], host: str = "127.0.0.1", port: int = 0):
        self.handler = handler
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(16)
        self._sock.settimeout(0.5)
        self.host, self.port = self._sock.getsockname()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self.bytes_received: int = 0

    def start(self) -> Tuple[str, int]:
        self._thread.start()
        return self.host, self.port

    def _serve_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                raw = tcp_recv_frame(conn)
                self.bytes_received += len(raw)
                req = pickle.loads(raw)
                resp = self.handler(req)
                tcp_send_frame(conn, pickle.dumps(resp))

    def stop(self) -> None:
        self._stop.set()
        self._sock.close()
        self._thread.join(timeout=2.0)


def tcp_submit_payload(host: str, port: int, payload: Any, timeout: float = 10.0) -> Tuple[Any, int]:
    """Send a serialized payload over a real TCP socket and receive the Syncer response."""
    raw = pickle.dumps(payload)
    with socket.create_connection((host, port), timeout=timeout) as sock:
        tcp_send_frame(sock, raw)
        resp_raw = tcp_recv_frame(sock)
    return pickle.loads(resp_raw), len(raw)
