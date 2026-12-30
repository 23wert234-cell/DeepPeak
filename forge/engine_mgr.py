"""Direct maya-ds4 process manager (via engine/serve/server.py --engine maya) with safe rollback."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from .config import DeepPeakConfig


FATAL_LOG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CUDA error", re.compile(r"CUDA error|cudaError|illegal memory access|device-side assert", re.I)),
    ("Illegal instruction / crash", re.compile(r"Illegal instruction|\bSIGILL\b|\bSIGSEGV\b|\bSIGABRT\b|Segmentation fault|Aborted \(core dumped\)", re.I)),
    ("Engine watchdog fault", re.compile(r"no progress for \d+ s during a request|a GPU's state is unknown", re.I)),
    ("Out of memory", re.compile(r"\bout of memory\b|std::bad_alloc|\bOOM\b", re.I)),
    ("NaN/Inf detected", re.compile(r"\bnan\b.*\blogit|\binf\b.*\blogit|non-finite logits", re.I)),
)

FALLBACK_LOG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CPU kernel parity fallback", re.compile(r"differ from its dot|ggml check failed|falling back to ggml", re.I)),
)

XID_RE = re.compile(r"NVRM: Xid \(PCI:[^)]+\):\s*(\d+)")


@dataclass
class HealthReport:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    xid_detected: bool = False
    free_ram_gib: float | None = None
    log_tail: str = ""


def read_free_ram_gib() -> float | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / (1024.0 * 1024.0)
    return None


def read_dmesg_xids() -> list[str]:
    """Best-effort check for NVIDIA Xid lines in dmesg; returns empty list if unreadable."""
    dmesg = shutil.which("dmesg")
    if not dmesg:
        return []
    try:
        proc = subprocess.run(
            [dmesg, "--time-format=iso"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            timeout=10,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if XID_RE.search(line)]


class EngineManager:
    def __init__(self, cfg: DeepPeakConfig) -> None:
        self.cfg = cfg
        self.proc: subprocess.Popen[bytes] | None = None
        self.log_path: Path | None = None
        self._log_file = None
        self._baseline_xid_count: int = 0

    def _resolve_python(self) -> str:
        if self.cfg.engine.python:
            return str(Path(self.cfg.engine.python).expanduser())
        maya_venv = Path("~/deepseek/maya/.venv/bin/python").expanduser()
        if maya_venv.exists():
            return str(maya_venv)
        local_venv = self.cfg.repo_root / ".venv" / "bin" / "python"
        if local_venv.exists():
            return str(local_venv)
        return sys.executable

    def _write_serve_config(self, binary_path: Path, log_path: Path) -> Path:
        pack_dir = self.cfg.model.pack_dir
        tokenizer_dir = pack_dir / "tokenizer"
        if not (tokenizer_dir / "vocab.json").exists() and (pack_dir.parent / "tokenizer" / "vocab.json").exists():
            tokenizer_dir = pack_dir.parent / "tokenizer"

        args = [
            "--serve",
            "--pack",
            str(pack_dir),
            "--gpus",
            ",".join(str(g) for g in self.cfg.engine.gpus),
            "--tp",
            str(self.cfg.engine.tensor_parallel),
            "--cpu-threads",
            str(self.cfg.engine.cpu_threads),
            "--max-context",
            str(self.cfg.engine.max_context),
            "--parallel",
            str(self.cfg.engine.parallel),
            "--dspark",
            self.cfg.engine.dspark,
            "--layer-split",
            self.cfg.engine.layer_split,
            "--reserve-mib",
            str(self.cfg.engine.reserve_mib),
        ]
        if str(self.cfg.model.ablate_path) and self.cfg.model.ablate_path.exists():
            args.extend(
                [
                    "--ablate",
                    str(self.cfg.model.ablate_path),
                    "--ablate-default",
                    self.cfg.model.ablate_default,
                ]
            )

        serve_cfg = {
            "exe": str(binary_path.resolve()),
            "args": args,
            "cwd": str((self.cfg.repo_root / "engine").resolve()),
            "tokenizer": str(tokenizer_dir),
            "model_name": self.cfg.model.name,
            "host": self.cfg.engine.host,
            "port": self.cfg.engine.port,
            "gpu": ",".join(str(g) for g in self.cfg.engine.gpus),
            "layer_split": self.cfg.engine.layer_split,
            "log": str(log_path.resolve()),
            "web_ui": False,
            "env": dict(self.cfg.engine.env),
        }
        cfg_path = self.cfg.paths.state_dir / "serve_config.json"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(serve_cfg, indent=2), encoding="utf-8")
        return cfg_path

    def _port_open(self) -> bool:
        host = "127.0.0.1" if self.cfg.engine.host in ("0.0.0.0", "", "::") else self.cfg.engine.host
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            return s.connect_ex((host, self.cfg.engine.port)) == 0

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def backup_good_binary(self, source: Path | None = None) -> Path:
        src = source or self.cfg.engine_binary
        if not src.exists():
            raise FileNotFoundError(f"Cannot back up missing binary: {src}")
        dst = self.cfg.good_binary
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".good.tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        return dst

    def install_binary(self, source: Path) -> Path:
        """Atomically replace build/maya-ds4 with source binary."""
        if not source.exists():
            raise FileNotFoundError(f"Missing binary to install: {source}")
        dst = self.cfg.engine_binary
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".swap.tmp")
        shutil.copy2(source, tmp)
        os.chmod(tmp, 0o755)
        os.replace(tmp, dst)
        return dst

    def restore_good_binary(self) -> Path:
        if not self.cfg.good_binary.exists():
            raise FileNotFoundError(f"No known-good backup binary at {self.cfg.good_binary}")
        return self.install_binary(self.cfg.good_binary)

    def stop(self) -> None:
        """Stop the managed engine process group cleanly and wait for port release."""
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + self.cfg.engine.shutdown_timeout_s
                while self.proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.25)
                if self.proc.poll() is None:
                    try:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        self.proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
            self.proc = None

        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

        # Wait briefly for port to close
        deadline = time.monotonic() + 15.0
        while self._port_open() and time.monotonic() < deadline:
            time.sleep(0.25)

    def _http_healthy(self) -> bool:
        headers = {}
        if self.cfg.author.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.author.api_key}"
        for path in ("/health", "/v1/models"):
            url = self.cfg.engine.base_url + path
            try:
                req = urllib.request.Request(url, headers=headers, method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    if 200 <= resp.status < 300:
                        body = resp.read().decode("utf-8", errors="replace")
                        if path == "/health":
                            # serve/server.py returns {"status": "ok"} when ready
                            if '"loading"' in body.lower():
                                return False
                        return True
            except urllib.error.HTTPError as exc:
                # 503 means still loading
                if exc.code == 503:
                    return False
            except Exception:
                continue
        return False

    def log_size(self) -> int:
        if self.log_path is None or not self.log_path.exists():
            return 0
        return self.log_path.stat().st_size

    def read_log_since(self, offset: int) -> str:
        if self.log_path is None or not self.log_path.exists():
            return ""
        with open(self.log_path, "rb") as f:
            f.seek(max(0, offset))
            return f.read().decode("utf-8", errors="replace")

    def start(self, tag: str, binary_path: Path | None = None) -> HealthReport:
        """Start the engine with the given binary (default build/maya-ds4) and wait for readiness."""
        self.stop()

        if self.cfg.checks.check_dmesg_xid:
            self._baseline_xid_count = len(read_dmesg_xids())

        bin_path = binary_path or self.cfg.engine_binary
        if not bin_path.exists() and not self.cfg.engine.server_cmd_override:
            return HealthReport(ok=False, reasons=[f"Engine binary not found: {bin_path}"])

        self.cfg.logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        self.log_path = self.cfg.logs_dir / f"engine-{stamp}-{tag}.log"

        env = os.environ.copy()
        env.update(self.cfg.engine.env)
        env["DEEPPEAK_ENGINE_BINARY"] = str(bin_path.resolve())
        env["DEEPPEAK_ENGINE_PORT"] = str(self.cfg.engine.port)
        env["DEEPPEAK_ENGINE_LOG"] = str(self.log_path.resolve())

        if self.cfg.engine.server_cmd_override:
            cmd = [
                part.replace("{binary}", str(bin_path.resolve()))
                .replace("{port}", str(self.cfg.engine.port))
                .replace("{host}", self.cfg.engine.host)
                .replace("{log}", str(self.log_path.resolve()))
                for part in self.cfg.engine.server_cmd_override
            ]
            cwd = self.cfg.repo_root
        else:
            serve_cfg = self._write_serve_config(bin_path, self.log_path)
            env.setdefault("MAYA_SERVER_LOG", "0")
            py = self._resolve_python()
            cmd = [
                py,
                "-m",
                "serve.server",
                "--engine",
                "maya",
                "--config",
                str(serve_cfg),
                "--host",
                self.cfg.engine.host,
                "--port",
                str(self.cfg.engine.port),
            ]
            if self.cfg.author.api_key:
                cmd.extend(["--api-key", self.cfg.author.api_key])
            cwd = self.cfg.repo_root / "engine"

        self._log_file = open(self.log_path, "ab", buffering=0)
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        deadline = time.monotonic() + self.cfg.engine.startup_timeout_s
        while time.monotonic() < deadline:
            rc = self.proc.poll()
            if rc is not None:
                tail = self.read_log_since(0)[-4000:]
                return HealthReport(
                    ok=False,
                    reasons=[f"Engine exited prematurely during startup (exit {rc})"],
                    log_tail=tail,
                )
            if self._http_healthy():
                return self.check_health(log_offset=0)
            time.sleep(self.cfg.engine.health_poll_s)

        tail = self.read_log_since(0)[-4000:]
        self.stop()
        return HealthReport(
            ok=False,
            reasons=[f"Engine failed to become ready within {self.cfg.engine.startup_timeout_s}s"],
            log_tail=tail,
        )

    def restart_with(self, tag: str, candidate_binary: Path) -> HealthReport:
        """Stop current engine, swap candidate_binary into build/maya-ds4, and start."""
        self.stop()
        installed = self.install_binary(candidate_binary)
        return self.start(tag=tag, binary_path=installed)

    def rollback_and_restart(self, tag: str = "rollback") -> HealthReport:
        """Stop broken engine, restore .deeppeak/maya-ds4.good, and start healthy engine."""
        self.stop()
        restored = self.restore_good_binary()
        return self.start(tag=tag, binary_path=restored)

    def check_health(self, log_offset: int = 0) -> HealthReport:
        """Verify process liveness, HTTP health, absence of fatal/fallback logs, Xid errors, and RAM reserve."""
        reasons: list[str] = []
        xid_detected = False

        if not self.is_running():
            rc = self.proc.returncode if self.proc else None
            reasons.append(f"Engine process is not running (exit={rc})")
        elif not self._http_healthy():
            reasons.append("Engine HTTP /health check failed")

        log_text = self.read_log_since(log_offset)
        for label, pat in FATAL_LOG_PATTERNS:
            m = pat.search(log_text)
            if m:
                ls = log_text.rfind("\n", 0, m.start()) + 1
                le = log_text.find("\n", m.end())
                line = log_text[ls : len(log_text) if le < 0 else le].strip()
                reasons.append(f"Fatal log pattern ({label}): {line[:200]}")

        if self.cfg.checks.fail_on_fallback_log:
            for label, pat in FALLBACK_LOG_PATTERNS:
                m = pat.search(log_text)
                if m:
                    ls = log_text.rfind("\n", 0, m.start()) + 1
                    le = log_text.find("\n", m.end())
                    line = log_text[ls : len(log_text) if le < 0 else le].strip()
                    reasons.append(f"Kernel fallback detected ({label}): {line[:200]}")

        if self.cfg.checks.check_dmesg_xid:
            xids = read_dmesg_xids()
            if len(xids) > self._baseline_xid_count:
                xid_detected = True
                reasons.append(f"New NVIDIA Xid error detected in dmesg: {xids[-1]}")

        free_gib = read_free_ram_gib()
        if free_gib is not None and self.cfg.engine.min_free_ram_gib > 0:
            # Only enforce when the real engine is running (not tiny mock overrides on low-RAM dev hosts)
            if not self.cfg.engine.server_cmd_override and free_gib < self.cfg.engine.min_free_ram_gib:
                reasons.append(
                    f"Available RAM {free_gib:.1f} GiB fell below safety reserve {self.cfg.engine.min_free_ram_gib} GiB"
                )

        return HealthReport(
            ok=not reasons,
            reasons=reasons,
            xid_detected=xid_detected,
            free_ram_gib=free_gib,
            log_tail=log_text[-4000:],
        )
