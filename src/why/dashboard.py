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
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Why? 참여 대시보드</title>
<style>
  :root {{
    --bg: #f2f4f6;
    --card: #ffffff;
    --fg: #191f28;
    --sub: #4e5968;
    --muted: #8b95a1;
    --blue: #3182f6;
    --blue-hover: #1b64da;
    --blue-soft: #e8f3ff;
    --green: #03b26c;
    --green-soft: #e6f9f1;
    --divider: #f2f4f6;
    --track: #e5e8eb;
  }}
  * {{
    box-sizing: border-box;
    font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Segoe UI', Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--fg);
    padding: 32px 16px 64px;
  }}
  .wrap {{
    max-width: 480px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 4px;
  }}
  .brand {{
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--fg);
  }}
  .sec-badge {{
    font-size: 12px;
    font-weight: 600;
    color: var(--sub);
    background: #e5e8eb;
    padding: 5px 10px;
    border-radius: 999px;
  }}
  .card {{
    background: var(--card);
    border-radius: 24px;
    padding: 24px;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.03);
  }}
  .status-dot-row {{
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--muted);
    transition: background 0.2s ease, box-shadow 0.2s ease;
  }}
  .dot.on {{
    background: var(--green);
    box-shadow: 0 0 0 5px var(--green-soft);
  }}
  .status-label {{
    font-size: 14px;
    font-weight: 700;
    color: var(--sub);
  }}
  .status-label.on {{ color: var(--green); }}
  .hero-title {{
    font-size: 24px;
    font-weight: 800;
    line-height: 1.35;
    letter-spacing: -0.03em;
    margin: 0 0 8px;
  }}
  .hero-sub {{
    font-size: 15px;
    color: var(--sub);
    line-height: 1.5;
    margin: 0 0 24px;
  }}
  .primary-btn {{
    width: 100%;
    border: 0;
    border-radius: 16px;
    padding: 16px 20px;
    font-size: 16px;
    font-weight: 700;
    cursor: pointer;
    background: var(--blue);
    color: #ffffff;
    transition: background 0.15s ease, transform 0.1s ease;
  }}
  .primary-btn:hover {{ background: var(--blue-hover); }}
  .primary-btn:active {{ transform: scale(0.99); }}
  .primary-btn.running {{
    background: #f2f4f6;
    color: var(--sub);
  }}
  .primary-btn.running:hover {{ background: #e5e8eb; }}

  .section-title {{
    font-size: 16px;
    font-weight: 700;
    margin: 0 0 18px;
    letter-spacing: -0.02em;
  }}
  .setting-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 4px 0;
  }}
  .setting-row + .setting-row {{
    margin-top: 20px;
    padding-top: 20px;
    border-top: 1px solid var(--divider);
  }}
  .setting-name {{
    font-size: 15px;
    font-weight: 600;
    color: var(--fg);
  }}
  .setting-desc {{
    font-size: 13px;
    color: var(--muted);
    margin-top: 3px;
  }}

  /* Toss-style Toggle Switch */
  .switch {{
    position: relative;
    width: 50px;
    height: 30px;
    flex-shrink: 0;
  }}
  .switch input {{ opacity: 0; width: 0; height: 0; }}
  .slider-toggle {{
    position: absolute;
    inset: 0;
    background: var(--track);
    border-radius: 999px;
    cursor: pointer;
    transition: background 0.2s ease;
  }}
  .slider-toggle::before {{
    content: "";
    position: absolute;
    width: 24px;
    height: 24px;
    left: 3px;
    top: 3px;
    background: #ffffff;
    border-radius: 50%;
    box-shadow: 0 2px 4px rgba(0,0,0,0.12);
    transition: transform 0.2s ease;
  }}
  .switch input:checked + .slider-toggle {{ background: var(--blue); }}
  .switch input:checked + .slider-toggle::before {{ transform: translateX(20px); }}

  .bw-wrap {{
    margin-top: 14px;
  }}
  .bw-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 10px;
  }}
  .bw-val {{
    font-size: 16px;
    font-weight: 700;
    color: var(--blue);
  }}
  input[type=range] {{
    -webkit-appearance: none;
    width: 100%;
    height: 6px;
    border-radius: 999px;
    background: var(--track);
    outline: none;
  }}
  input[type=range]::-webkit-slider-thumb {{
    -webkit-appearance: none;
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: #ffffff;
    border: 2px solid var(--blue);
    box-shadow: 0 2px 6px rgba(49,130,246,0.25);
    cursor: pointer;
  }}

  details {{
    background: var(--card);
    border-radius: 20px;
    padding: 18px 22px;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.03);
  }}
  summary {{
    font-size: 14px;
    font-weight: 600;
    color: var(--sub);
    cursor: pointer;
    list-style: none;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  summary::after {{
    content: "열기";
    font-size: 13px;
    color: var(--muted);
  }}
  details[open] summary::after {{ content: "닫기"; }}
  .meta-list {{
    margin: 14px 0 12px;
    padding: 0;
    list-style: none;
    font-size: 13px;
    color: var(--sub);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .meta-list li {{
    display: flex;
    justify-content: space-between;
  }}
  .meta-list span:first-child {{ color: var(--muted); }}
  pre {{
    background: #f9fafb;
    border-radius: 12px;
    padding: 12px;
    font-size: 12px;
    color: var(--sub);
    max-height: 150px;
    overflow: auto;
    margin: 0;
    line-height: 1.5;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div class="brand">Why?</div>
    <div class="sec-badge">내 PC 전용 · 보안 연결</div>
  </div>

  <div class="card">
    <div class="status-dot-row">
      <span id="statusDot" class="dot"></span>
      <span id="statusLabel" class="status-label">잠시 쉬는 중</span>
    </div>
    <h1 id="heroTitle" class="hero-title">내 PC로 AI 학습에<br/>참여할 준비가 됐어요</h1>
    <p id="heroSub" class="hero-sub">하드웨어를 확인하고 있어요...</p>
    <button id="toggleBtn" class="primary-btn" onclick="toggleRun()">참여 시작하기</button>
  </div>

  <div class="card">
    <div class="section-title">내 PC 보호 설정</div>

    <div class="setting-row">
      <div>
        <div class="setting-name">게임·작업할 때 자동으로 멈추기</div>
        <div class="setting-desc">GPU를 쓰기 시작하면 바로 속도를 줄여요</div>
      </div>
      <label class="switch">
        <input id="idleCheck" type="checkbox" checked onchange="toggleIdle()" />
        <span class="slider-toggle"></span>
      </label>
    </div>

    <div class="setting-row" style="display:block;">
      <div class="bw-head">
        <div>
          <div class="setting-name">인터넷 업로드 속도 제한</div>
          <div class="setting-desc">다른 인터넷 사용이 느려지지 않게 조절해요</div>
        </div>
        <div class="bw-val"><span id="bwLabel">40</span> Mbps</div>
      </div>
      <div class="bw-wrap">
        <input id="bwSlider" type="range" min="10" max="80" step="5" value="40"
               oninput="document.getElementById('bwLabel').textContent=this.value"
               onchange="setBw(this.value)" />
      </div>
    </div>
  </div>

  <details>
    <summary>상세 정보 및 활동 기록</summary>
    <ul class="meta-list">
      <li><span>배정 역할</span><strong id="roleVal">-</strong></li>
      <li><span>감지된 장치</span><strong id="hwVal">-</strong></li>
      <li><span>노드 정보</span><strong id="nodeVal">-</strong></li>
    </ul>
    <pre id="logBox">기록을 불러오는 중...</pre>
  </details>
</div>
<script>
const TOKEN = "{session_token}";
let state = {{}};
async function api(path, body) {{
  const opts = body
    ? {{ method:'POST', headers:{{'Content-Type':'application/json','X-Why-Token':TOKEN}}, body:JSON.stringify(body) }}
    : {{ headers:{{'X-Why-Token':TOKEN}} }};
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return r.json();
}}
function friendlyRole(role) {{
  if (role.includes('pretrain')) return '128B 모델 사전학습';
  if (role.includes('quality')) return '데이터 품질 검증';
  return '데이터 수집 및 정리';
}}
function render(s) {{
  state = s;
  const on = !!s.running;
  const roleKo = friendlyRole(s.assigned_role || '');
  const vram = s.hardware.vram_gib || 0;
  const hwName = vram > 0 ? (vram + 'GB GPU') : 'CPU';

  document.getElementById('statusDot').className = 'dot' + (on ? ' on' : '');
  const lbl = document.getElementById('statusLabel');
  lbl.textContent = on ? '참여 중' : '잠시 쉬는 중';
  lbl.className = 'status-label' + (on ? ' on' : '');

  document.getElementById('heroTitle').innerHTML = on
    ? roleKo + '에<br/>참여하고 있어요'
    : '내 PC로 ' + roleKo + '에<br/>참여할 수 있어요';
  document.getElementById('heroSub').textContent = on
    ? hwName + '로 안전하게 기여하는 중이에요. 언제든 멈출 수 있어요.'
    : hwName + '가 감지됐어요. 버튼을 누르면 바로 시작돼요.';

  const btn = document.getElementById('toggleBtn');
  btn.textContent = on ? '잠시 쉬기' : '참여 시작하기';
  btn.className = 'primary-btn' + (on ? ' running' : '');

  document.getElementById('idleCheck').checked = !!s.gaming_idle_mode;
  document.getElementById('bwSlider').value = s.upload_cap_mbps;
  document.getElementById('bwLabel').textContent = s.upload_cap_mbps;

  document.getElementById('roleVal').textContent = s.assigned_role;
  document.getElementById('hwVal').textContent = (s.hardware.gpu_name || 'CPU') + ' (' + vram + ' GiB)';
  document.getElementById('nodeVal').textContent = s.node_id + ' · ' + s.platform;
  document.getElementById('logBox').textContent = (s.events || []).join('\\n') || '기록 없음';
}}
async function refresh() {{ render(await api('/api/status')); }}
async function toggleRun() {{ render(await api('/api/control', {{ running: !state.running }})); }}
async function toggleIdle() {{ render(await api('/api/control', {{ gaming_idle_mode: document.getElementById('idleCheck').checked }})); }}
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
