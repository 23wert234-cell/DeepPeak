"""Local DeepSeek kernel author & failure-driven fixer for DeepPeak Forge."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Callable
import urllib.error
import urllib.request

from .config import DeepPeakConfig
from .slots import FileSlice, SlotSpec


@dataclass
class FileEdit:
    file: str
    search: str = ""
    replace: str = ""
    content: str | None = None


@dataclass
class Proposal:
    title: str
    hypothesis: str
    skip_slot: bool = False
    skip_reason: str = ""
    edits: list[FileEdit] = field(default_factory=list)
    raw_response: str = ""
    reasoning: str = ""


@dataclass
class FailureFeedback:
    stage: str
    reason: str
    log_tail: str = ""
    previous_diff: str = ""
    attempt_number: int = 1


SYSTEM_PROMPT = """You are DeepPeak Forge's autonomous kernel optimization engineer.
You write ONE focused, high-impact optimization at a time for THIS exact server.

Hard Rules:
1. Correctness comes BEFORE speed. CPU kernels must be bit-for-bit identical to ggml-cpu.
2. NEVER use instructions unsupported by the target hardware (on Xeon Gold 6138: NO VNNI, NO VBMI, NO VBMI2, NO BITALG, NO VPOPCNTDQ, NO BF16/AMX; on Volta V100 sm_70: NO ldmatrix, NO cp.async, NO INT8/BF16 tensor cores).
3. You may ONLY edit files listed in Editable Files for this slot.
4. No system(), popen(), fork(), exec*(), file I/O, or rdtsc/rdtscp timing cheats.
5. Make clean, surgical, self-contained edits. Verify every search snippet matches the file text verbatim.
6. If you are fixing a failed attempt, carefully diagnose the exact root cause from the failure log and previous diff, and fix it cleanly (do NOT repeat the same broken code).
7. Output ONLY a single JSON object (inside a ```json ... ``` fence) with this exact schema:
```json
{
  "title": "short imperative summary (max 65 chars)",
  "hypothesis": "concise technical explanation of the change and expected speedup/fix",
  "skip_slot": false,
  "skip_reason": "",
  "edits": [
    {
      "file": "relative/path/from/repo/root",
      "search": "exact verbatim existing lines to replace",
      "replace": "exact replacement lines"
    }
  ]
}
```
If the slot is genuinely exhausted (at its hardware floor), set `"skip_slot": true` with `"edits": []` and explain why in `"skip_reason"`.
For small files you may alternatively use `"content": "<complete file contents>"` instead of `"search"`/`"replace"`.
"""


def _read_slice(repo_root: Path, sl: FileSlice, max_lines: int = 380) -> str:
    p = repo_root / sl.path
    if not p.exists():
        return f"### {sl.path} (MISSING)\n"
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, sl.start_line)
    end = len(lines) if sl.end_line <= 0 else min(len(lines), sl.end_line)
    if end - start + 1 > max_lines:
        end = start + max_lines - 1
    numbered = [f"{i:4d}: {lines[i - 1]}" for i in range(start, end + 1)]
    header = f"### {sl.path} (lines {start}-{end} of {len(lines)})\n"
    return header + "```\n" + "\n".join(numbered) + "\n```\n"


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Robustly extract the JSON proposal object from an LLM response."""
    cleaned = _strip_think_tags(raw_text)

    # 1. Try fenced ```json ... ``` blocks (prefer the last valid one)
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    for block in reversed(fenced):
        try:
            obj = json.loads(block)
            if isinstance(obj, dict) and ("edits" in obj or "skip_slot" in obj):
                return obj
        except json.JSONDecodeError:
            continue

    # 2. Try direct parse of whole cleaned text
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # 3. Scan for balanced top-level JSON objects from the end
    starts = [i for i, ch in enumerate(cleaned) if ch == "{"]
    for pos in reversed(starts):
        depth = 0
        in_str = False
        esc = False
        for j in range(pos, len(cleaned)):
            ch = cleaned[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = cleaned[pos : j + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict) and ("edits" in obj or "skip_slot" in obj):
                                return obj
                        except json.JSONDecodeError:
                            break
                        break

    raise ValueError(f"Could not parse valid JSON proposal from model output: {cleaned[:500]}")


class KernelAuthor:
    def __init__(self, cfg: DeepPeakConfig) -> None:
        self.cfg = cfg

    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> tuple[str, str]:
        url = self.cfg.author.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.cfg.author.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.author.api_key}"

        body: dict[str, Any] = {
            "model": self.cfg.author.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": self.cfg.author.max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if self.cfg.author.reasoning_effort:
            body["reasoning_effort"] = self.cfg.author.reasoning_effort

        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.author.timeout_s) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" not in ctype:
                    # Fallback for non-streaming / mock OpenAI servers that return a single JSON response
                    raw_body = resp.read().decode("utf-8", errors="replace")
                    if not raw_body.lstrip().startswith("data:"):
                        data = json.loads(raw_body)
                        choices = data.get("choices") or []
                        if not choices:
                            raise RuntimeError(f"Author LLM returned no choices: {str(data)[:300]}")
                        msg = choices[0].get("message") or {}
                        reasoning = str(msg.get("reasoning_content") or "")
                        content = str(msg.get("content") or "")
                        if on_chunk:
                            if reasoning:
                                on_chunk("reasoning", reasoning)
                            if content:
                                on_chunk("content", content)
                        if not content.strip():
                            raise RuntimeError("Author LLM returned empty message content")
                        return content, reasoning
                    lines_iter = (ln.encode("utf-8") for ln in raw_body.splitlines())
                else:
                    lines_iter = resp

                reasoning_parts: list[str] = []
                content_parts: list[str] = []
                for raw_line in lines_iter:
                    if not raw_line.startswith(b"data:"):
                        continue
                    payload = raw_line[5:].strip()
                    if not payload or payload == b"[DONE]":
                        if payload == b"[DONE]":
                            break
                        continue
                    ev = json.loads(payload)
                    if ev.get("error"):
                        raise RuntimeError(f"Author LLM stream error: {str(ev['error'])[:300]}")
                    choices = ev.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    delta = ch.get("delta") or ch.get("message") or {}
                    rc = delta.get("reasoning_content")
                    if rc:
                        s = str(rc)
                        reasoning_parts.append(s)
                        if on_chunk:
                            on_chunk("reasoning", s)
                    ct = delta.get("content")
                    if ct:
                        s = str(ct)
                        content_parts.append(s)
                        if on_chunk:
                            on_chunk("content", s)
        except urllib.error.HTTPError as exc:
            err = exc.read()[:500].decode("utf-8", errors="replace")
            raise RuntimeError(f"Author LLM HTTP {exc.code}: {err}") from exc

        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        if not content.strip():
            raise RuntimeError("Author LLM returned empty message content")
        return content, reasoning

    def build_prompt(
        self,
        slot: SlotSpec,
        baseline_summary: str,
        lessons: list[dict[str, Any]],
        feedback: FailureFeedback | None = None,
    ) -> str:
        parts: list[str] = [
            f"## Target Slot: `{slot.id}`",
            f"**Goal:** {slot.title}",
            f"**Current Baseline:** {baseline_summary}",
            "",
            "## Target Hardware",
            slot.hardware_brief,
            "",
            "## Technical Guidance",
            slot.starter_guidance,
            "",
            "## Editable Files (strict allowlist)",
            "\n".join(f"- `{f}`" for f in slot.editable_files),
            "",
        ]

        if lessons:
            parts.append("## Recent Lessons For This Slot (do not repeat failed approaches)")
            for ls in lessons:
                parts.append(f"- [{ls['outcome']}] {ls['summary']}")
            parts.append("")

        if feedback is not None:
            parts.extend(
                [
                    f"## FIX REQUIRED (Repair Attempt #{feedback.attempt_number})",
                    "Your previous attempt did NOT work and was reverted back to the last known-good state.",
                    f"- **Failed Stage:** `{feedback.stage}`",
                    f"- **Failure Reason:** {feedback.reason}",
                    "",
                ]
            )
            if feedback.log_tail.strip():
                parts.extend(
                    [
                        "### Error / Diagnostic Output",
                        "```",
                        feedback.log_tail[-3000:],
                        "```",
                        "",
                    ]
                )
            if feedback.previous_diff.strip():
                parts.extend(
                    [
                        "### Reverted Previous Patch",
                        "```diff",
                        feedback.previous_diff[:4000],
                        "```",
                        "",
                    ]
                )
            parts.append(
                "Analyze why it failed above, fix the bug or choose a better approach, and return a new complete JSON proposal."
            )
            parts.append("")

        parts.append("## Current Source Files (on last known-good commit)")
        for sl in slot.context_slices:
            parts.append(_read_slice(self.cfg.repo_root, sl))

        return "\n".join(parts)

    def propose(
        self,
        slot: SlotSpec,
        baseline_summary: str,
        lessons: list[dict[str, Any]],
        feedback: FailureFeedback | None = None,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> Proposal:
        prompt = self.build_prompt(slot, baseline_summary, lessons, feedback=feedback)
        temp = self.cfg.author.fix_temperature if feedback is not None else self.cfg.author.temperature
        raw, reasoning = self._call_llm(SYSTEM_PROMPT, prompt, temperature=temp, on_chunk=on_chunk)
        obj = extract_json_payload(raw)

        edits: list[FileEdit] = []
        for item in obj.get("edits") or []:
            if not isinstance(item, dict) or not item.get("file"):
                continue
            edits.append(
                FileEdit(
                    file=str(item["file"]).strip().lstrip("./"),
                    search=str(item.get("search", "")),
                    replace=str(item.get("replace", "")),
                    content=str(item["content"]) if item.get("content") is not None else None,
                )
            )

        return Proposal(
            title=str(obj.get("title") or f"optimize {slot.id}")[:80],
            hypothesis=str(obj.get("hypothesis") or "")[:600],
            skip_slot=bool(obj.get("skip_slot", False)),
            skip_reason=str(obj.get("skip_reason") or "")[:400],
            edits=edits,
            raw_response=raw,
            reasoning=reasoning,
        )

    def apply_edits(self, slot: SlotSpec, edits: list[FileEdit]) -> list[str]:
        """Apply candidate edits strictly to allowlisted files in repo_root; returns modified file list."""
        if not edits:
            raise ValueError("Proposal contained no edits")
        allowed = set(slot.editable_files)
        modified: list[str] = []

        for idx, ed in enumerate(edits):
            rel = ed.file
            if rel not in allowed:
                raise PermissionError(f"Edit #{idx + 1} targets disallowed file '{rel}' (allowed: {sorted(allowed)})")
            target = (self.cfg.repo_root / rel).resolve()
            if not str(target).startswith(str(self.cfg.repo_root.resolve())):
                raise PermissionError(f"Path escape blocked: '{rel}'")
            if not target.exists():
                raise FileNotFoundError(f"Target file does not exist: '{rel}'")

            text = target.read_text(encoding="utf-8")
            if ed.content is not None:
                new_text = ed.content
            else:
                if not ed.search:
                    raise ValueError(f"Edit #{idx + 1} on '{rel}' has empty 'search' and no 'content'")
                count = text.count(ed.search)
                if count == 0:
                    raise ValueError(
                        f"Edit #{idx + 1} on '{rel}': search snippet not found verbatim:\n{ed.search[:240]}"
                    )
                if count > 1:
                    raise ValueError(
                        f"Edit #{idx + 1} on '{rel}': search snippet matched {count} times (must be unique)"
                    )
                new_text = text.replace(ed.search, ed.replace, 1)

            if new_text != text:
                target.write_text(new_text, encoding="utf-8")
                if rel not in modified:
                    modified.append(rel)

        if not modified:
            raise ValueError("Applying edits produced zero changes")
        return modified
