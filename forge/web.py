"""Zero-dependency live Web Viewer & telemetry API for DeepPeak Forge."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import threading
import time
from typing import Any
import urllib.parse
import urllib.request

from .config import DeepPeakConfig
from .db import SCHEMA
from .slots import SLOTS


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _read_meminfo() -> dict[str, float | None]:
    p = Path("/proc/meminfo")
    if not p.exists():
        return {"total_gib": None, "available_gib": None, "used_gib": None}
    vals: dict[str, int] = {}
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            vals[parts[0].rstrip(":")] = int(parts[1])
    tot = vals.get("MemTotal")
    avail = vals.get("MemAvailable")
    if tot is None or avail is None:
        return {"total_gib": None, "available_gib": None, "used_gib": None}
    tot_g = round(tot / (1024.0 * 1024.0), 1)
    avail_g = round(avail / (1024.0 * 1024.0), 1)
    return {"total_gib": tot_g, "available_gib": avail_g, "used_gib": round(max(0.0, tot_g - avail_g), 1)}


def _read_loadavg() -> list[float]:
    p = Path("/proc/loadavg")
    if not p.exists():
        return []
    try:
        parts = p.read_text(encoding="utf-8").split()
        return [round(float(x), 2) for x in parts[:3]]
    except Exception:
        return []


def _read_gpus() -> list[dict[str, Any]]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    out: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 7:
            continue

        def _f(v: str) -> float | None:
            try:
                return float(v)
            except ValueError:
                return None

        out.append(
            {
                "index": int(parts[0]) if parts[0].isdigit() else parts[0],
                "name": parts[1],
                "util_pct": _f(parts[2]),
                "mem_used_mib": _f(parts[3]),
                "mem_total_mib": _f(parts[4]),
                "temp_c": _f(parts[5]),
                "power_w": _f(parts[6]),
            }
        )
    return out


def _check_engine_http(base_url: str) -> dict[str, Any]:
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/health", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            if 200 <= resp.status < 300:
                body = resp.read().decode("utf-8", errors="replace")
                try:
                    obj = json.loads(body)
                    return {"online": True, "status": obj.get("status", "ok"), "model": obj.get("model", "")}
                except json.JSONDecodeError:
                    return {"online": True, "status": "ok", "model": ""}
    except Exception:
        pass
    return {"online": False, "status": "offline", "model": ""}


def _read_git_info(repo_root: Path) -> dict[str, str]:
    def _g(*args: str) -> str:
        try:
            p = subprocess.run(
                ["git", *args],
                cwd=str(repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            return p.stdout.strip() if p.returncode == 0 else ""
        except Exception:
            return ""

    return {
        "branch": _g("rev-parse", "--abbrev-ref", "HEAD"),
        "sha": _g("rev-parse", "--short", "HEAD"),
        "subject": _g("log", "-1", "--pretty=%s"),
    }


def _read_stream_chunk(path: Path | None, offset: int, max_bytes: int = 131072) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"offset": 0, "size": 0, "reset": offset > 0, "text": "", "file": str(path) if path else ""}
    try:
        size = path.stat().st_size
    except OSError:
        return {"offset": 0, "size": 0, "reset": False, "text": "", "file": str(path)}

    reset = False
    start = offset
    if start < 0 or start > size:
        # File truncated/reset (e.g. new attempt started) or initial tail request
        reset = offset > 0
        start = max(0, size - max_bytes)
    elif offset == 0 and size > max_bytes:
        start = size - max_bytes
        reset = True

    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(max_bytes)
    new_offset = start + len(data)
    return {
        "offset": new_offset,
        "size": size,
        "reset": reset,
        "text": data.decode("utf-8", errors="replace"),
        "file": path.name,
    }


class DashboardData:
    """Thread-safe read-only state provider for the web viewer."""

    def __init__(self, cfg: DeepPeakConfig) -> None:
        self.cfg = cfg
        self._sys_lock = threading.Lock()
        self._sys_cache: dict[str, Any] = {}
        self._sys_ts = 0.0
        self._git_cache: dict[str, str] = {}
        self._git_ts = 0.0

    def _open_db(self) -> sqlite3.Connection | None:
        if not self.cfg.db_path.exists():
            return None
        conn = sqlite3.connect(str(self.cfg.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        conn.executescript(SCHEMA)
        return conn

    def _get_kv(self, conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
        row = conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return row["value"]

    def system_telemetry(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._sys_lock:
            if now - self._sys_ts < 2.0 and self._sys_cache:
                return dict(self._sys_cache)
        data = {
            "gpus": _read_gpus(),
            "memory": _read_meminfo(),
            "loadavg": _read_loadavg(),
            "engine": _check_engine_http(self.cfg.engine.base_url),
        }
        with self._sys_lock:
            self._sys_cache = data
            self._sys_ts = now
        return dict(data)

    def git_info(self) -> dict[str, str]:
        now = time.monotonic()
        with self._sys_lock:
            if now - self._git_ts < 4.0 and self._git_cache:
                return dict(self._git_cache)
        data = _read_git_info(self.cfg.repo_root)
        with self._sys_lock:
            self._git_cache = data
            self._git_ts = now
        return dict(data)

    def live_state(self) -> dict[str, Any]:
        p = self.cfg.paths.state_dir / "live_state.json"
        if not p.exists():
            return {
                "running": False,
                "phase": "idle",
                "phase_label": "Idle — run `./deeppeak run` to start Forge",
                "phase_started_at": "",
                "slot_id": "",
                "attempt_id": None,
                "fix_index": 0,
                "loop_index": 0,
                "wins_session": 0,
                "title": "",
                "hypothesis": "",
                "detail": "",
                "author_chunks": 0,
                "author_reasoning_chars": 0,
                "author_content_chars": 0,
            }
        try:
            st = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return {"running": False, "phase": "idle", "phase_label": "Idle"}
        if st.get("running") and not _pid_alive(st.get("pid")):
            st["running"] = False
            st["phase"] = "stopped"
            st["phase_label"] = "Stopped (process exited)"
        return st

    def recent_events(self, limit: int = 200) -> list[dict[str, Any]]:
        p = self.cfg.paths.state_dir / "live_events.jsonl"
        if not p.exists():
            return []
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
        except OSError:
            return []
        out: list[dict[str, Any]] = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        return out

    def latest_engine_log(self) -> Path | None:
        st = self.live_state()
        eng_log = st.get("engine_log")
        if eng_log and Path(eng_log).exists():
            return Path(eng_log)
        if not self.cfg.logs_dir.exists():
            return None
        logs = sorted(self.cfg.logs_dir.glob("engine-*.log"), key=lambda x: x.stat().st_mtime, reverse=True)
        return logs[0] if logs else None

    def stream_chunk(self, kind: str, offset: int) -> dict[str, Any]:
        if kind == "author":
            return _read_stream_chunk(self.cfg.paths.state_dir / "live_author.txt", offset)
        if kind == "build":
            return _read_stream_chunk(self.cfg.paths.state_dir / "live_build.log", offset)
        if kind == "engine":
            return _read_stream_chunk(self.latest_engine_log(), offset)
        return {"offset": 0, "size": 0, "reset": False, "text": "", "file": ""}

    def snapshot(self) -> dict[str, Any]:
        live = self.live_state()
        sys_info = self.system_telemetry()
        git = self.git_info()

        initial_base = None
        current_base = None
        last_good_sha = ""
        gpu_halted = False
        gpu_halted_reason = ""
        counts: dict[str, int] = {}
        attempts: list[dict[str, Any]] = []
        db_slots: dict[str, dict[str, Any]] = {}

        conn = self._open_db()
        if conn is not None:
            try:
                initial_base = self._get_kv(conn, "initial_baseline_metrics")
                current_base = self._get_kv(conn, "baseline_metrics")
                last_good_sha = str(self._get_kv(conn, "last_good_sha") or "")
                gpu_halted = bool(self._get_kv(conn, "gpu_halted", False))
                gpu_halted_reason = str(self._get_kv(conn, "gpu_halted_reason") or "")
                for r in conn.execute("SELECT status, COUNT(*) AS n FROM attempts GROUP BY status").fetchall():
                    counts[str(r["status"])] = int(r["n"])
                attempts = [
                    dict(r)
                    for r in conn.execute("SELECT * FROM attempts ORDER BY id DESC LIMIT 80").fetchall()
                ]
                for r in conn.execute("SELECT * FROM slots").fetchall():
                    db_slots[str(r["slot_id"])] = dict(r)
            finally:
                conn.close()

        # Build chart time series (chronological baseline -> measured attempts)
        series: list[dict[str, Any]] = []
        if initial_base:
            series.append(
                {
                    "label": "Base",
                    "attempt_id": 0,
                    "ms": initial_base.get("primary_ms"),
                    "tps": initial_base.get("tps_median"),
                    "status": "baseline",
                    "slot_id": "baseline",
                    "title": "Initial --tp 2 baseline",
                }
            )
        for a in reversed(attempts):
            if a.get("primary_ms_after") is not None:
                series.append(
                    {
                        "label": f"#{a['id']}",
                        "attempt_id": a["id"],
                        "ms": a["primary_ms_after"],
                        "tps": a.get("tps_after"),
                        "status": a.get("status"),
                        "slot_id": a.get("slot_id"),
                        "title": a.get("title") or a.get("slot_id"),
                    }
                )

        total_gain_pct = None
        if initial_base and current_base and initial_base.get("primary_ms"):
            b0 = float(initial_base["primary_ms"])
            b1 = float(current_base["primary_ms"])
            if b0 > 0:
                total_gain_pct = round(((b0 - b1) / b0) * 100.0, 2)

        slot_list: list[dict[str, Any]] = []
        configured_order = list(self.cfg.loop.slots)
        for sid in configured_order:
            if sid not in SLOTS:
                continue
            spec = SLOTS[sid]
            st = db_slots.get(sid, {"state": "open", "wins": 0, "attempts": 0, "consecutive_failures": 0, "last_attempt_at": None})
            slot_list.append(
                {
                    "id": spec.id,
                    "priority": spec.priority,
                    "kind": spec.kind,
                    "title": spec.title,
                    "editable_files": list(spec.editable_files),
                    "state": st.get("state", "open"),
                    "wins": int(st.get("wins", 0)),
                    "attempts": int(st.get("attempts", 0)),
                    "consecutive_failures": int(st.get("consecutive_failures", 0)),
                    "last_attempt_at": st.get("last_attempt_at"),
                }
            )

        return {
            "server_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": {
                "name": self.cfg.model.name,
                "quant": self.cfg.model.quant,
                "tp": self.cfg.engine.tensor_parallel,
                "cpu_threads": self.cfg.engine.cpu_threads,
                "max_context": self.cfg.engine.max_context,
            },
            "live": live,
            "metrics": {
                "initial": initial_base,
                "current": current_base,
                "total_gain_pct": total_gain_pct,
                "counts": counts,
                "total_attempts": sum(counts.values()),
                "series": series,
            },
            "gpu_halted": gpu_halted,
            "gpu_halted_reason": gpu_halted_reason,
            "system": sys_info,
            "git": {**git, "last_good_sha": last_good_sha[:8] if last_good_sha else "", "work_branch": self.cfg.git.work_branch},
            "slots": slot_list,
            "attempts": attempts,
            "events": self.recent_events(limit=200),
        }

    def attempt_detail(self, attempt_id: int) -> dict[str, Any] | None:
        conn = self._open_db()
        if conn is None:
            return None
        try:
            row = conn.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
            if row is None:
                return None
            attempt = dict(row)
            lessons = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, outcome, summary, detail, created_at FROM lessons WHERE attempt_id = ? ORDER BY id ASC",
                    (attempt_id,),
                ).fetchall()
            ]
        finally:
            conn.close()

        adir = self.cfg.attempts_dir / f"attempt-{attempt_id:04d}"

        def _read_opt(name: str, limit: int = 200_000) -> str:
            p = adir / name
            if not p.exists():
                return ""
            try:
                return p.read_text(encoding="utf-8", errors="replace")[:limit]
            except OSError:
                return ""

        return {
            "attempt": attempt,
            "diff": _read_opt("patch.diff"),
            "author_raw": _read_opt("author_raw.txt"),
            "author_reasoning": _read_opt("author_reasoning.txt"),
            "build_log": _read_opt("build.log"),
            "lessons": lessons,
        }


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class WebViewerServer:
    """Embedded or standalone HTTP dashboard server for DeepPeak Forge."""

    def __init__(self, cfg: DeepPeakConfig, host: str | None = None, port: int | None = None) -> None:
        self.cfg = cfg
        self.host = host if host is not None else cfg.web.host
        self.port = port if port is not None else cfg.web.port
        self.data = DashboardData(cfg)
        self._html_path = Path(__file__).resolve().parent / "web_ui.html"
        self._httpd: _QuietThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.bound_port: int = self.port

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        data = self.data
        html_path = self._html_path
        results_path = self.cfg.paths.results_md

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_json(self, code: int, obj: Any) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_html(self, html_bytes: bytes) -> None:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                qs = urllib.parse.parse_qs(parsed.query)

                if path in ("/", "/index.html"):
                    try:
                        self._send_html(html_path.read_bytes())
                    except OSError as exc:
                        self._send_json(500, {"error": str(exc)})
                    return

                if path == "/api/snapshot":
                    self._send_json(200, data.snapshot())
                    return

                if path.startswith("/api/stream/"):
                    kind = path.split("/api/stream/", 1)[1].strip("/")
                    try:
                        offset = int((qs.get("offset") or ["0"])[0])
                    except ValueError:
                        offset = 0
                    self._send_json(200, data.stream_chunk(kind, offset))
                    return

                if path.startswith("/api/attempt/"):
                    raw_id = path.split("/api/attempt/", 1)[1].strip("/")
                    if not raw_id.isdigit():
                        self._send_json(400, {"error": "invalid attempt id"})
                        return
                    detail = data.attempt_detail(int(raw_id))
                    if detail is None:
                        self._send_json(404, {"error": f"attempt #{raw_id} not found"})
                        return
                    self._send_json(200, detail)
                    return

                if path == "/api/results":
                    txt = results_path.read_text(encoding="utf-8", errors="replace") if results_path.exists() else ""
                    self._send_json(200, {"markdown": txt})
                    return

                self._send_json(404, {"error": f"not found: {path}"})

        return Handler

    def start(self) -> str:
        """Start the web viewer in a background daemon thread and return its display URL."""
        if self._httpd is not None:
            return self.url
        self._httpd = _QuietThreadingHTTPServer((self.host, self.port), self._make_handler())
        self.bound_port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.4}, daemon=True)
        self._thread.start()
        return self.url

    def serve_forever(self) -> None:
        """Run the web viewer in the foreground until Ctrl+C."""
        self._httpd = _QuietThreadingHTTPServer((self.host, self.port), self._make_handler())
        self.bound_port = int(self._httpd.server_address[1])
        print(f"DeepPeak Web Viewer running at {self.url} (Ctrl+C to stop)", flush=True)
        try:
            self._httpd.serve_forever(poll_interval=0.4)
        except KeyboardInterrupt:
            print("\nStopping Web Viewer...", flush=True)
        finally:
            self.stop()

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        self._thread = None

    @property
    def url(self) -> str:
        h = "127.0.0.1" if self.host in ("0.0.0.0", "", "::") else self.host
        return f"http://{h}:{self.bound_port}"
