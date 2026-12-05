"""Evo Trader web service: dashboard + engine in one process (made for the hub's Linux services).

Environment variables (set them in the hub's service settings, never in files):
  ANTHROPIC_API_KEY    your Claude API key (secret). Without it, only free test runs work.
  DASHBOARD_PASSWORD   password for the dashboard (secret). Without it the page is read-only (no controls),
  ALLOW_CONTROLS_WITHOUT_PASSWORD=1   ...unless this is set: controls on with no password, for hosts that already
                       protect the service with their own login (e.g. the hub's "Only me").
  PORT                 port to listen on (default 8000)
  DATA_DIR             where runs are saved (default /data if it exists, else ./service_data). Mount persistent storage here.
  DATA_REFRESH_HOURS   how often to refresh chart data from Yahoo (default 24, 0 = never)
  AUTOSTART_RUN / AUTOSTART_BUDGET / AUTOSTART_MODE   optional: create and start a run on first boot
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def pick_data_dir() -> Path:
    if os.environ.get("DATA_DIR"):
        return Path(os.environ["DATA_DIR"])
    d = Path("/data")
    if d.is_dir() and os.access(d, os.W_OK):
        return d
    return ROOT / "service_data"


PASSWORD = os.environ.get("DASHBOARD_PASSWORD", "")
# On a host that already puts its own login in front of the service (like the hub's "Only me"), controls can be
# turned on without a password. Without an API key, the service can only run free test runs anyway.
OPEN_CONTROLS = not PASSWORD and os.environ.get("ALLOW_CONTROLS_WITHOUT_PASSWORD") == "1"
TOKEN = hmac.new(PASSWORD.encode(), b"evo-trader-session-v1", hashlib.sha256).hexdigest() if PASSWORD else ""
WEB = ROOT / "web"

LOGIN_PAGE = """<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Evo Trader: sign in</title><style>body{margin:0;font:15px system-ui,-apple-system,Segoe UI,sans-serif;background:#f6f6f4;color:#191919;display:grid;place-items:center;min-height:100vh}
@media (prefers-color-scheme:dark){body{background:#191919;color:#efefef}form{background:#222221!important}input{background:#191919;color:#efefef;border-color:#333!important}}
form{background:#fff;padding:28px;border-radius:14px;width:300px;box-shadow:0 2px 12px rgba(0,0,0,.08)}h1{font-size:20px;margin:0 0 14px}
input{width:100%;box-sizing:border-box;padding:9px 10px;border:1px solid #ddd;border-radius:8px;font:inherit;margin:6px 0 12px}
button{width:100%;padding:9px;border:0;border-radius:8px;background:#257de0;color:#fff;font:inherit;cursor:pointer}.e{color:#c62828;font-size:13px;min-height:18px}</style></head>
<body><form method=post action="login"><h1>Evo Trader</h1><label>Password<input type=password name=password autofocus required></label>
<div class=e>%ERR%</div><button>Sign in</button></form></body></html>"""


def make_handler(ctrl):
    from evo import charts

    class Handler(BaseHTTPRequestHandler):
        server_version = "EvoTrader/1.0"

        def log_message(self, fmt, *args):  # keep the service log for the engine, not every request
            pass

        # ---------------- helpers
        def authed(self) -> bool:
            if not PASSWORD:
                return True
            for part in self.headers.get("Cookie", "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == "evo_session" and hmac.compare_digest(v, TOKEN):
                    return True
            return False

        def send(self, code: int, body, ctype="application/json", headers=None):
            data = body if isinstance(body, bytes) else (json.dumps(body, default=float) if ctype == "application/json" else body).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "same-origin")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def run_file(self, name: str) -> Path | None:
            if not ctrl.run_name:
                return None
            p = ctrl.runs_dir / ctrl.run_name / name
            return p if p.exists() else None

        # ---------------- GET
        def do_GET(self):
            u = urlparse(self.path)
            path = u.path.rstrip("/") or "/"
            q = parse_qs(u.query)
            try:
                if path in ("/health", "/healthz"):
                    return self.send(200, {"ok": True, "state": ctrl.state})
                if path == "/logout":
                    return self.send(303, b"", "text/plain", {"Location": "./", "Set-Cookie": "evo_session=; Max-Age=0; Path=/; HttpOnly; SameSite=Strict"})
                if not self.authed():
                    if path.startswith("/api/"):
                        return self.send(401, {"error": "login required"})
                    return self.send(200, LOGIN_PAGE.replace("%ERR%", ""), "text/html")
                if path == "/":
                    return self.send(200, (WEB / "dashboard.html").read_bytes(), "text/html")
                if path == "/api/status":
                    return self.send(200, ctrl.status())
                if path == "/api/markets":
                    cat = ctrl.markets_catalog()
                    in_run = set(ctrl.cfg.get("train_markets", [])) if ctrl.cfg else set()
                    import yaml
                    base = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
                    refreshed = None
                    rj = ctrl.fresh_data / "refreshed.json"
                    if rj.exists():
                        refreshed = json.loads(rj.read_text(encoding="utf-8")).get("at")
                    return self.send(200, {
                        "markets": charts.overview(cat, ctrl.data_file, in_run), "broker": cat["broker"],
                        "defaults": {"train_markets": base.get("train_markets", []), "leverage": base.get("leverage"),
                                     "account_type": base.get("account_type", "standard")},
                        "refreshed": refreshed})
                if path == "/api/chart":
                    name = (q.get("m") or [""])[0]
                    if name not in ctrl.markets_catalog()["markets"]:
                        return self.send(404, {"error": "unknown market"})
                    return self.send(200, charts.series(ctrl.data_file(name), (q.get("range") or ["1M"])[0]) or {})
                if path == "/report":
                    f = self.run_file("report.html")
                    return self.send(200, f.read_bytes() if f else b"<p>No report yet.</p>", "text/html")
                if path == "/champion":
                    f = self.run_file("champion.md")
                    return self.send(200, f.read_text(encoding="utf-8") if f else "No validated champion yet.", "text/plain")
                if path == "/backup":
                    f = ctrl.make_backup()
                    try:
                        data = f.read_bytes()
                    finally:
                        f.unlink(missing_ok=True)
                    stamp = time.strftime("%Y%m%d-%H%M")
                    return self.send(200, data, "application/zip",
                                     {"Content-Disposition": f'attachment; filename="evo-trader-backup-{stamp}.zip"'})
                if path == "/final-exam":
                    f = self.run_file("final_exam.json")
                    return self.send(200, json.loads(f.read_text(encoding="utf-8")) if f else {"error": "not taken yet"})
                return self.send(404, {"error": "not found"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                ctrl.log(f"! web error on {path}: {type(e).__name__}: {e}")
                try:
                    self.send(500, {"error": str(e)})
                except Exception:
                    pass

        # ---------------- POST
        def do_POST(self):
            u = urlparse(self.path)
            path = u.path.rstrip("/")
            if path == "/restore":
                return self.restore()
            n = min(int(self.headers.get("Content-Length") or 0), 100_000)
            raw = self.rfile.read(n) if n else b""
            if path == "/login":
                pw = parse_qs(raw.decode(errors="replace")).get("password", [""])[0]
                if PASSWORD and hmac.compare_digest(pw.encode(), PASSWORD.encode()):
                    return self.send(303, b"", "text/plain", {
                        "Location": "./",
                        "Set-Cookie": f"evo_session={TOKEN}; Max-Age=2592000; Path=/; HttpOnly; SameSite=Strict"})
                time.sleep(1.0)  # slow down guessing
                return self.send(200, LOGIN_PAGE.replace("%ERR%", "Wrong password." if PASSWORD else
                                                         "No DASHBOARD_PASSWORD is set on the server."), "text/html")
            if path == "/api/action":
                if not PASSWORD and not OPEN_CONTROLS:
                    return self.send(403, {"ok": False, "message": "Controls are off: set DASHBOARD_PASSWORD for this service."})
                if not self.authed():
                    return self.send(401, {"ok": False, "message": "Please sign in again."})
                if self.headers.get("X-Evo") != "1":
                    return self.send(403, {"ok": False, "message": "Bad request."})
                try:
                    body = json.loads(raw or b"{}")
                    action = str(body.pop("action", ""))
                    msg = ctrl.submit(action, body)
                    return self.send(200, {"ok": True, "message": msg})
                except (ValueError, TypeError) as e:
                    return self.send(400, {"ok": False, "message": str(e)})
            return self.send(404, {"error": "not found"})

        def restore(self):
            import tempfile
            if not PASSWORD and not OPEN_CONTROLS:
                return self.send(403, {"ok": False, "message": "Controls are off: set DASHBOARD_PASSWORD for this service."})
            if not self.authed() or self.headers.get("X-Evo") != "1":
                return self.send(401, {"ok": False, "message": "Please sign in again."})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 500_000_000:
                return self.send(400, {"ok": False, "message": "Pick a backup file (max 500 MB)."})
            fd, tmp = tempfile.mkstemp(suffix=".zip")
            with os.fdopen(fd, "wb") as out:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    out.write(chunk)
                    left -= len(chunk)
            return self.send(200, {"ok": True, "message": ctrl.submit("restore", {"path": tmp})})

    return Handler


def main() -> None:
    from evo.service import Controller
    port = int(os.environ.get("PORT", "8000"))
    ctrl = Controller(ROOT, pick_data_dir())
    httpd = ThreadingHTTPServer(("0.0.0.0", port), make_handler(ctrl))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True, name="web").start()
    ctrl.log(f"Dashboard listening on port {port}.")
    try:
        asyncio.run(ctrl.run_forever())
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    main()
