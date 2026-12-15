"""Local-only (127.0.0.1) token-protected web dashboard for `why join`."""

from __future__ import annotations

import json
import platform
import secrets
import threading
import time
import webbrowser
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from why.worker import probe_local_hardware


@dataclass
class DashboardState:
    node_id: str
    coordinator_url: str | None
    region: str
    hardware: dict[str, Any]
    assigned_role: str
    running: bool = False
    gaming_idle_mode: bool = True
    upload_cap_mbps: int = 40
    started_at: float = field(default_factory=time.time)
    events: list[str] = field(default_factory=list)

    def add_event(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.events.append(f"[{ts}] {msg}")
        if len(self.events) > 50:
            self.events = self.events[-50:]

    def snapshot(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "coordinator_url": self.coordinator_url,
            "region": self.region,
            "platform": f"{platform.system()} {platform.release()}",
            "hardware": self.hardware,
            "assigned_role": self.assigned_role,
            "running": self.running,
            "gaming_idle_mode": self.gaming_idle_mode,
            "upload_cap_mbps": self.upload_cap_mbps,
            "uptime_sec": int(time.time() - self.started_at),
            "events": list(self.events[-15:]),
        }


def recommend_role(vram_gib: float) -> str:
    if vram_gib >= 8.0:
        return "pretrain_slot (>=8 GiB GPU)"
    if vram_gib >= 4.0:
        return "quality_and_rl_verifier (4-6 GiB GPU)"
    return "data_ingest_and_dedup (CPU)"


def _render_html(session_token: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Why? P2P Worker Dashboard</title>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --fg:#f8fafc; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; }}
  * {{ box-sizing:border-box; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; }}
  body {{ margin:0; background:var(--bg); color:var(--fg); padding:24px; }}
  .wrap {{ max-width:760px; margin:0 auto; }}
  h1 {{ font-size:22px; margin:0 0 6px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:20px; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
  .label {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
  .val {{ font-size:18px; font-weight:700; margin-top:4px; }}
  .pill {{ display:inline-block; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; }}
  .pill.on {{ background:#052e16; color:var(--ok); }}
  .pill.off {{ background:#451a03; color:var(--warn); }}
  .row {{ display:flex; align-items:center; justify-content:space-between; gap:12px; margin:12px 0; }}
  button {{ background:var(--accent); color:#082f49; border:0; border-radius:8px; padding:10px 16px; font-weight:700; cursor:pointer; }}
  button.secondary {{ background:#1e293b; color:var(--fg); }}
  input[type=range] {{ width:200px; }}
  pre {{ background:#020617; border:1px solid var(--border); border-radius:8px; padding:12px; font-size:12px; color:#cbd5e1; max-height:180px; overflow:auto; margin:0; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Why? Local Worker Dashboard</h1>
  <div class="sub">Bound strictly to 127.0.0.1 · Protected by one-time session token</div>
  <div class="grid">
    <div class="card">
      <div class="label">Status</div>
      <div class="val"><span id="statusPill" class="pill off">PAUSED</span></div>
    </div>
    <div class="card">
      <div class="label">Auto-Assigned Role</div>
      <div class="val" id="roleVal">-</div>
    </div>
    <div class="card">
      <div class="label">Detected Hardware</div>
      <div class="val" id="hwVal">-</div>
    </div>
    <div class="card">
      <div class="label">Node / Platform</div>
      <div class="val" id="nodeVal">-</div>
    </div>
  </div>
  <div class="card" style="margin-bottom:16px;">
    <div class="row">
      <div><strong>Worker Control</strong><div class="sub" style="margin:2px 0 0;">Start or pause local participation anytime</div></div>
      <button id="toggleBtn" onclick="toggleRun()">Start Worker</button>
    </div>
    <div class="row">
      <div><strong>Gaming / Idle Guard</strong><div class="sub" style="margin:2px 0 0;">Automatically throttle when GPU is busy</div></div>
      <button id="idleBtn" class="secondary" onclick="toggleIdle()">Enabled</button>
    </div>
    <div class="row">
      <div><strong>Upload Bandwidth Cap</strong><div class="sub" style="margin:2px 0 0;"><span id="bwLabel">40</span> Mbps max</div></div>
      <input id="bwSlider" type="range" min="10" max="80" step="5" value="40" onchange="setBw(this.value)" />
    </div>
  </div>
  <div class="card">
    <div class="label" style="margin-bottom:8px;">Activity Log</div>
    <pre id="logBox">Loading...</pre>
  </div>
</div>
<script>
const TOKEN = "{session_token}";
let state = {{}};
async function api(path, body) {{
  const opts = body ? {{ method:'POST', headers:{{'Content-Type':'application/json','X-Why-Token':TOKEN}}, body:JSON.stringify(body) }}
                    : {{ headers:{{'X-Why-Token':TOKEN}} }};
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return r.json();
}}
function render(s) {{
  state = s;
  const p = document.getElementById('statusPill');
  p.textContent = s.running ? 'RUNNING' : 'PAUSED';
  p.className = 'pill ' + (s.running ? 'on' : 'off');
  document.getElementById('toggleBtn').textContent = s.running ? 'Pause Worker' : 'Start Worker';
  document.getElementById('idleBtn').textContent = s.gaming_idle_mode ? 'Enabled' : 'Disabled';
  document.getElementById('roleVal').textContent = s.assigned_role;
  document.getElementById('hwVal').textContent = (s.hardware.gpu_name || 'CPU') + ' (' + s.hardware.vram_gib + ' GiB)';
  document.getElementById('nodeVal').textContent = s.node_id + ' · ' + s.platform;
  document.getElementById('bwSlider').value = s.upload_cap_mbps;
  document.getElementById('bwLabel').textContent = s.upload_cap_mbps;
  document.getElementById('logBox').textContent = (s.events || []).join('\\n') || 'Ready.';
}}
async function refresh() {{ render(await api('/api/status')); }}
async function toggleRun() {{ render(await api('/api/control', {{ running: !state.running }})); }}
async function toggleIdle() {{ render(await api('/api/control', {{ gaming_idle_mode: !state.gaming_idle_mode }})); }}
async function setBw(v) {{ render(await api('/api/control', {{ upload_cap_mbps: Number(v) }})); }}
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>"""


class LocalDashboardServer:
    """Strictly 127.0.0.1-bound HTTP server with one-time session token protection."""

    def __init__(self, state: DashboardState, port: int = 7860, session_token: str | None = None) -> None:
        self.state = state
        self.session_token = session_token or secrets.token_urlsafe(24)
        self.host = "127.0.0.1"
        self._httpd = ThreadingHTTPServer((self.host, port), self._make_handler())
        self.port = self._httpd.server_address[1]
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/?token={self.session_token}"

    def _make_handler(self):
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self) -> bool:
                hdr = self.headers.get("X-Why-Token", "")
                if secrets.compare_digest(hdr, dashboard.session_token):
                    return True
                qs = parse_qs(urlparse(self.path).query)
                tok = qs.get("token", [""])[0]
                return secrets.compare_digest(tok, dashboard.session_token)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if not self._authorized():
                    self._send_json(403, {"error": "forbidden: invalid or missing session token"})
                    return
                if parsed.path == "/":
                    html = _render_html(dashboard.session_token).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return
                if parsed.path == "/api/status":
                    self._send_json(200, dashboard.state.snapshot())
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if not self._authorized():
                    self._send_json(403, {"error": "forbidden: invalid or missing session token"})
                    return
                if parsed.path != "/api/control":
                    self._send_json(404, {"error": "not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                data = json.loads(raw.decode("utf-8"))
                st = dashboard.state
                if "running" in data:
                    st.running = bool(data["running"])
                    st.add_event("Worker started" if st.running else "Worker paused")
                if "gaming_idle_mode" in data:
                    st.gaming_idle_mode = bool(data["gaming_idle_mode"])
                    st.add_event(f"Gaming/Idle guard: {'ON' if st.gaming_idle_mode else 'OFF'}")
                if "upload_cap_mbps" in data:
                    cap = max(5, min(1000, int(data["upload_cap_mbps"])))
                    st.upload_cap_mbps = cap
                    st.add_event(f"Upload cap set to {cap} Mbps")
                self._send_json(200, st.snapshot())

        return Handler

    def start_background(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def build_join_state(
    node_id: str = "why-worker-local",
    coordinator_url: str | None = None,
    region: str = "AUTO",
    override_vram_gib: float | None = None,
    override_tflops: float | None = None,
    upload_cap_mbps: int = 40,
) -> DashboardState:
    hw = probe_local_hardware(
        override_vram_gib=override_vram_gib,
        override_tflops=override_tflops,
    )
    hw_dict = asdict(hw)
    role = recommend_role(float(hw_dict.get("vram_gib", 0.0)))
    st = DashboardState(
        node_id=node_id,
        coordinator_url=coordinator_url,
        region=region,
        hardware=hw_dict,
        assigned_role=role,
        upload_cap_mbps=upload_cap_mbps,
    )
    st.add_event(f"Hardware detected: {hw_dict.get('gpu_name', 'CPU')} ({hw_dict.get('vram_gib', 0.0)} GiB)")
    st.add_event(f"Auto-assigned role: {role}")
    return st


def launch_join_dashboard(
    node_id: str = "why-worker-local",
    coordinator_url: str | None = None,
    region: str = "AUTO",
    port: int = 7860,
    open_browser: bool = True,
    dry_run: bool = False,
    override_vram_gib: float | None = None,
    upload_cap_mbps: int = 40,
) -> int:
    state = build_join_state(
        node_id=node_id,
        coordinator_url=coordinator_url,
        region=region,
        override_vram_gib=override_vram_gib,
        upload_cap_mbps=upload_cap_mbps,
    )
    if dry_run:
        print(json.dumps(state.snapshot(), indent=2, ensure_ascii=False))
        return 0

    srv = LocalDashboardServer(state=state, port=port)
    print(f"[Why?] Local dashboard running at: {srv.url}")
    print("[Why?] Bound strictly to 127.0.0.1 (press Ctrl+C to stop).")
    if open_browser:
        try:
            webbrowser.open(srv.url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[Why?] Shutting down local dashboard.")
    finally:
        srv.close()
    return 0
