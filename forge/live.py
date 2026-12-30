"""Live status, event stream, and token/build-log writers for DeepPeak Web Viewer."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LiveTracker:
    """Thread-safe file-backed live state so embedded or standalone web UIs can observe Forge in real time."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.state_dir / "live_state.json"
        self.events_path = self.state_dir / "live_events.jsonl"
        self.author_path = self.state_dir / "live_author.txt"
        self.build_path = self.state_dir / "live_build.log"
        self._lock = threading.Lock()
        self._author_last_flush = 0.0
        self._author_reasoning: list[str] = []
        self._author_content: list[str] = []
        self._author_chunks = 0
        self._state: dict[str, Any] = {
            "pid": os.getpid(),
            "running": False,
            "started_at": utcnow(),
            "updated_at": utcnow(),
            "phase": "idle",
            "phase_label": "Idle",
            "phase_started_at": utcnow(),
            "loop_index": 0,
            "wins_session": 0,
            "slot_id": "",
            "attempt_id": None,
            "fix_index": 0,
            "title": "",
            "hypothesis": "",
            "detail": "",
            "engine_log": "",
            "author_chunks": 0,
            "author_reasoning_chars": 0,
            "author_content_chars": 0,
        }

    def _write_state_unlocked(self) -> None:
        self._state["updated_at"] = utcnow()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def start_session(self) -> None:
        with self._lock:
            now = utcnow()
            self._state.update(
                {
                    "pid": os.getpid(),
                    "running": True,
                    "started_at": now,
                    "phase": "starting",
                    "phase_label": "Starting Forge session",
                    "phase_started_at": now,
                    "detail": "",
                }
            )
            self._write_state_unlocked()

    def end_session(self, detail: str = "Stopped") -> None:
        with self._lock:
            now = utcnow()
            self._state.update(
                {
                    "running": False,
                    "phase": "stopped",
                    "phase_label": detail,
                    "phase_started_at": now,
                    "detail": detail,
                }
            )
            self._write_state_unlocked()

    def set_phase(
        self,
        phase: str,
        label: str,
        detail: str = "",
        **extra: Any,
    ) -> None:
        with self._lock:
            now = utcnow()
            if self._state.get("phase") != phase or self._state.get("phase_label") != label:
                self._state["phase_started_at"] = now
            self._state["phase"] = phase
            self._state["phase_label"] = label
            self._state["detail"] = detail
            for k, v in extra.items():
                self._state[k] = v
            self._write_state_unlocked()

    def update(self, **fields: Any) -> None:
        with self._lock:
            self._state.update(fields)
            self._write_state_unlocked()

    def emit_event(self, message: str, level: str = "info", phase: str | None = None) -> None:
        with self._lock:
            rec = {
                "ts": utcnow(),
                "level": level,
                "phase": phase or self._state.get("phase", ""),
                "slot_id": self._state.get("slot_id", ""),
                "attempt_id": self._state.get("attempt_id"),
                "message": message,
            }
            self.state_dir.mkdir(parents=True, exist_ok=True)
            with open(self.events_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            # Keep event log bounded (~2000 lines max)
            try:
                if self.events_path.stat().st_size > 512 * 1024:
                    lines = self.events_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    self.events_path.write_text("\n".join(lines[-800:]) + "\n", encoding="utf-8")
            except OSError:
                pass

    def reset_author_stream(self, header: str = "") -> None:
        with self._lock:
            self._author_reasoning = []
            self._author_content = []
            self._author_chunks = 0
            self._author_last_flush = 0.0
            self.state_dir.mkdir(parents=True, exist_ok=True)
            text = (header.rstrip() + "\n\n") if header else ""
            self.author_path.write_text(text, encoding="utf-8")
            self._state["author_chunks"] = 0
            self._state["author_reasoning_chars"] = 0
            self._state["author_content_chars"] = 0
            self._write_state_unlocked()

    def append_author_chunk(self, kind: str, chunk: str, force_flush: bool = False) -> None:
        if not chunk and not force_flush:
            return
        with self._lock:
            if chunk:
                self._author_chunks += 1
                if kind == "reasoning":
                    self._author_reasoning.append(chunk)
                else:
                    self._author_content.append(chunk)

            now = time.monotonic()
            if not force_flush and (now - self._author_last_flush) < 0.25:
                return
            self._author_last_flush = now
            self._flush_author_unlocked()

    def finish_author_stream(self) -> tuple[str, str]:
        with self._lock:
            self._flush_author_unlocked()
            return "".join(self._author_reasoning), "".join(self._author_content)

    def _flush_author_unlocked(self) -> None:
        reasoning = "".join(self._author_reasoning)
        content = "".join(self._author_content)
        parts: list[str] = []
        if reasoning:
            parts.append("=== REASONING ===\n" + reasoning)
        if content:
            parts.append("=== PROPOSAL / CODE ===\n" + content)
        body = "\n\n".join(parts)
        tmp = self.author_path.with_suffix(".txt.tmp")
        tmp.write_text(body, encoding="utf-8")
        os.replace(tmp, self.author_path)
        self._state["author_chunks"] = self._author_chunks
        self._state["author_reasoning_chars"] = len(reasoning)
        self._state["author_content_chars"] = len(content)
        self._write_state_unlocked()

    def reset_build_log(self, header: str = "") -> None:
        with self._lock:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            self.build_path.write_text((header.rstrip() + "\n") if header else "", encoding="utf-8")

    def append_build_log(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            with open(self.build_path, "a", encoding="utf-8") as f:
                f.write(text)
