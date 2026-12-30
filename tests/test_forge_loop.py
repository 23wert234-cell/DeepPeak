#!/usr/bin/env python3
"""End-to-end and unit tests for DeepPeak Forge's write -> build -> push -> restart -> verify -> promote/revert-and-fix loop."""

from __future__ import annotations

import http.server
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forge.author import extract_json_payload
from forge.config import load_config
from forge.isa_check import check_diff_safety, check_object_isa
from forge.loop import ForgeLoop
from forge.verifier import repetition_ratio
from forge.web import WebViewerServer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


MOCK_SERVER_SCRIPT = r'''#!/usr/bin/env python3
"""Test engine + local DeepSeek author HTTP server controlled by the installed binary marker file."""
import http.server
import json
import os
import re
import sys
import time
from pathlib import Path

BIN_PATH = Path(sys.argv[1])
PORT = int(sys.argv[2])
PLAN_PATH = Path(sys.argv[3])
STATE_PATH = Path(sys.argv[4])

bin_spec = json.loads(BIN_PATH.read_text(encoding="utf-8"))

if bin_spec.get("crash_on_start"):
    sys.stderr.write("CUDA error: simulated startup crash in candidate kernel\n")
    sys.stderr.flush()
    sys.exit(139)

if bin_spec.get("fallback_log"):
    sys.stderr.write("maya ds4: IQ2_XXS rows differ from its dot in this build\n")
    sys.stderr.flush()

SPEED_MS = float(bin_spec.get("round_ms", 50.0))
PARITY_BROKEN = bool(bin_spec.get("parity_broken", False))
REPEAT_BROKEN = bool(bin_spec.get("repeat_broken", False))


def next_author_reply(user_prompt: str) -> str:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {"idx": 0, "prompts": []}
    idx = int(state["idx"])
    state["prompts"].append(user_prompt)
    state["idx"] = idx + 1
    STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
    item = plan[min(idx, len(plan) - 1)]
    return "<think>Planning optimization step.</think>\n```json\n" + json.dumps(item) + "\n```"


def answer_for_prompt(messages):
    sys_msg = " ".join(m.get("content", "") for m in messages if m.get("role") == "system")
    usr_msg = " ".join(m.get("content", "") for m in messages if m.get("role") == "user")

    if "deeppeak-parity" in sys_msg:
        if "14:05" in usr_msg:
            if PARITY_BROKEN:
                return "The train arrives at 19:99 (corrupted math)."
            return "The train arrives at 18:37."
        if "parse_ipv4" in usr_msg:
            if REPEAT_BROKEN:
                return ("uint32_t loop error bad token " * 30).strip()
            return "int parse_ipv4(const char *s, uint32_t *out) { return s && out ? 0 : -1; }"
        if "read_file" in usr_msg:
            return '{"tool": "read_file", "path": "src/main.rs", "line": 40}'
        return "MoE activates only a few experts per token, reducing DRAM reads per decoded token."

    # Benchmark request: emit authentic maya ds4 solo stats line on stderr!
    rounds = 10
    round_ms = round(rounds * SPEED_MS, 3)
    sys.stderr.write(
        f"maya ds4 solo: rid=1 phase=answer rounds={rounds} round_ms={round_ms:.3f} offered=30 accepted=20\n"
    )
    sys.stderr.flush()
    return "int lru_get(int k) { return k; } // deterministic benchmark code output for timing."


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path in ("/health", "/v1/models"):
            body = json.dumps({"status": "ok", "data": [{"id": "DeepSeek-V4.1-Flash-1214"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        messages = req.get("messages") or []
        stream = bool(req.get("stream", False))
        sys_msg = " ".join(m.get("content", "") for m in messages if m.get("role") == "system")
        is_author = "autonomous kernel optimization engineer" in sys_msg

        if is_author:
            user_prompt = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
            reply = next_author_reply(user_prompt)
            if not stream:
                body = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "Thinking about kernel..."}}]}).encode("utf-8") + b"\n\n")
            for i in range(0, len(reply), 48):
                chunk = reply[i : i + 48]
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": chunk}}]}).encode("utf-8") + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        text = answer_for_prompt(messages)
        tokens = re.findall(r"\S+\s*", text)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        want_lp = bool(req.get("logprobs"))
        # Sleep proportionally to SPEED_MS so client-side tok/s also improves when SPEED_MS drops
        step_sleep = max(0.0005, SPEED_MS / 50000.0)
        for tok in tokens:
            time.sleep(step_sleep)
            ch = {"delta": {"content": tok}}
            if want_lp:
                lp_val = -0.25 if PARITY_BROKEN else -0.05
                ch["logprobs"] = {
                    "content": [
                        {
                            "token": tok,
                            "logprob": lp_val,
                            "top_logprobs": [
                                {"token": tok, "logprob": lp_val},
                                {"token": "alt", "logprob": -3.5},
                            ],
                        }
                    ]
                }
            ev = {"choices": [ch]}
            self.wfile.write(b"data: " + json.dumps(ev).encode("utf-8") + b"\n\n")
            self.wfile.flush()

        usage_ev = {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 32, "completion_tokens": len(tokens)},
        }
        self.wfile.write(b"data: " + json.dumps(usage_ev).encode("utf-8") + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
server.serve_forever()
'''

MOCK_BUILD_SCRIPT = r'''#!/usr/bin/env python3
"""Test builder that compiles the kernel marker file into build/maya-ds4 and unit-test binaries."""
import json
import os
import re
import stat
import sys
from pathlib import Path

repo = Path(os.getcwd())
src = repo / "engine" / "src" / "kernels" / "cpu" / "iq_avx512_one.cpp"
text = src.read_text(encoding="utf-8")

if "SYNTAX_ERROR" in text:
    print("error: expected ';' before '}' token in iq_avx512_one.cpp:12", file=sys.stderr)
    sys.exit(1)

m_ms = re.search(r"ROUND_MS=([0-9.]+)", text)
round_ms = float(m_ms.group(1)) if m_ms else 50.0
spec = {
    "round_ms": round_ms,
    "crash_on_start": "CRASH_ON_START" in text,
    "parity_broken": "PARITY_BROKEN" in text,
    "repeat_broken": "REPEAT_BROKEN" in text,
    "fallback_log": "FALLBACK_LOG" in text,
}

build_dir = repo / "build"
build_dir.mkdir(parents=True, exist_ok=True)
(build_dir / "maya-ds4").write_text(json.dumps(spec), encoding="utf-8")

unit_fail = "UNIT_TEST_FAIL" in text
for tname in ("native_rows_exact_test", "ds4_iq2_rows_test", "ds4_lane_bench"):
    tpath = build_dir / tname
    if unit_fail and tname == "native_rows_exact_test":
        code = "#!/bin/sh\necho 'MISMATCH row 7: got 1.250000 want 1.251953'\nexit 1\n"
    else:
        code = "#!/bin/sh\necho 'ALL OK'\nexit 0\n"
    tpath.write_text(code, encoding="utf-8")
    tpath.chmod(tpath.stat().st_mode | stat.S_IEXEC)
'''


class ForgeLoopEndToEndTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="deeppeak-test-"))
        self.bare = self.tmp / "origin.git"
        self.repo = self.tmp / "DeepPeak"
        self.port = _free_port()

        subprocess.run(["git", "init", "--bare", "-b", "main", str(self.bare)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "init", "-b", "main", str(self.repo)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.email", "forge@deeppeak.local"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.name", "DeepPeak Test"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "remote", "add", "origin", str(self.bare)], check=True)

        # Populate minimal editable files matching slot cpu.iq2_xxs.one
        for rel, body in (
            ("engine/src/kernels/cpu/iq_avx512_one.cpp", "// ROUND_MS=50.0\nint kernel_v() { return 0; }\n"),
            ("engine/include/maya/kernels/cpu/iq_avx512_one.hpp", "int kernel_v();\n"),
            ("engine/src/kernels/cpu/expert_layout.cpp", "bool cpu_avx512bw_ok() { return true; }\n"),
            ("engine/src/kernels/cpu/native_expert.cpp", "// native_expert\n"),
            ("engine/src/ds4/ds4_iq_cpu.cpp", "// ds4_iq_cpu\n"),
            ("engine/CMakeLists.txt", "# cmake\n"),
            (".gitignore", "build/\n.deeppeak/\n"),
        ):
            p = self.repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")

        self.mock_server = self.tmp / "mock_server.py"
        self.mock_server.write_text(MOCK_SERVER_SCRIPT, encoding="utf-8")
        self.mock_builder = self.tmp / "mock_builder.py"
        self.mock_builder.write_text(MOCK_BUILD_SCRIPT, encoding="utf-8")
        self.plan_path = self.tmp / "plan.json"
        self.state_path = self.tmp / "author_state.json"

        cfg_text = textwrap.dedent(
            f"""
            [model]
            name = "DeepSeek-V4.1-Flash-1214"
            quant = "Maya-M"

            [engine]
            host = "127.0.0.1"
            port = {self.port}
            startup_timeout_s = 15
            shutdown_timeout_s = 5
            health_poll_s = 0.1
            min_free_ram_gib = 0
            server_cmd_override = ["{sys.executable}", "{self.mock_server}", "{{binary}}", "{{port}}", "{self.plan_path}", "{self.state_path}"]

            [build]
            build_dir = "build"
            build_cmd_override = ["{sys.executable}", "{self.mock_builder}"]

            [git]
            remote = "origin"
            work_branch = "forge/auto"
            main_branch = "main"
            push_attempts = true
            push_reverts = true
            promote_to_main = true

            [author]
            base_url = "http://127.0.0.1:{self.port}/v1"
            model = "DeepSeek-V4.1-Flash-1214"
            timeout_s = 30

            [loop]
            max_iterations = 2
            max_fix_attempts = 4
            cooldown_s = 0.0
            slots = ["cpu.iq2_xxs.one"]

            [checks]
            run_static_safety = true
            run_isa_check = false
            run_unit_tests = true
            check_dmesg_xid = false
            fail_on_fallback_log = true
            parity_mode = "exact"

            [bench]
            warmup_requests = 1
            rounds = 1
            confirm_rounds = 1
            min_speedup_pct = 2.0
            max_ttft_regression_pct = 50.0
            max_tps_regression_pct = 10.0

            [paths]
            state_dir = ".deeppeak"
            results_md = "docs/RESULTS.md"
            """
        ).strip()
        (self.repo / "deeppeak.toml").write_text(cfg_text + "\n", encoding="utf-8")

        subprocess.run(["git", "-C", str(self.repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-m", "Initial baseline"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(self.repo), "push", "-u", "origin", "main"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run_plan(self, plan: list[dict], max_loops: int = 1) -> tuple[int, ForgeLoop]:
        self.plan_path.write_text(json.dumps(plan), encoding="utf-8")
        cfg = load_config(self.repo / "deeppeak.toml", repo_root=self.repo)
        loop = ForgeLoop(cfg, log_fn=lambda _m: None)
        try:
            wins = loop.run(forced_slot="cpu.iq2_xxs.one", max_loops=max_loops)
        finally:
            loop.engine.stop()
        return wins, loop

    def _git_log(self, ref: str) -> list[str]:
        p = subprocess.run(
            ["git", "-C", str(self.bare), "log", "--format=%s", ref],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        return [x.strip() for x in p.stdout.splitlines() if x.strip()]

    def test_win_push_restart_promote_and_next_loop(self) -> None:
        plan = [
            {
                "title": "vectorize iq2_xxs signs v1",
                "hypothesis": "cuts round time from 50ms to 42ms",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=50.0",
                        "replace": "// ROUND_MS=42.0",
                    }
                ],
            },
            {
                "title": "unroll 2 blocks iq2_xxs v2",
                "hypothesis": "cuts round time from 42ms to 35ms",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=42.0",
                        "replace": "// ROUND_MS=35.0",
                    }
                ],
            },
        ]
        wins, loop = self._run_plan(plan, max_loops=2)
        try:
            self.assertEqual(wins, 2)
            base = loop.db.get_kv("baseline_metrics")
            self.assertAlmostEqual(base["primary_ms"], 35.0, places=2)
            self.assertEqual(base["metric_name"], "ms_per_round")

            main_msgs = self._git_log("refs/heads/main")
            self.assertTrue(any("vectorize iq2_xxs signs v1" in m for m in main_msgs))
            self.assertTrue(any("unroll 2 blocks iq2_xxs v2" in m for m in main_msgs))
            self.assertTrue((self.repo / "docs" / "RESULTS.md").exists())
            results_md = (self.repo / "docs" / "RESULTS.md").read_text(encoding="utf-8")
            self.assertIn("vectorize iq2_xxs signs v1", results_md)
            self.assertIn("unroll 2 blocks iq2_xxs v2", results_md)
        finally:
            loop.db.close()

    def test_crash_on_restart_reverts_restarts_good_and_fixes(self) -> None:
        plan = [
            {
                "title": "bad kernel that crashes on restart",
                "hypothesis": "aggressive pointer arithmetic",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=50.0",
                        "replace": "// ROUND_MS=40.0 CRASH_ON_START",
                    }
                ],
            },
            {
                "title": "fixed kernel without crash",
                "hypothesis": "fix pointer bounds bug",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=50.0",
                        "replace": "// ROUND_MS=41.0",
                    }
                ],
            },
        ]
        wins, loop = self._run_plan(plan, max_loops=1)
        try:
            self.assertEqual(wins, 1)
            attempts = list(reversed(loop.db.recent_attempts(limit=10)))
            self.assertEqual(len(attempts), 2)
            self.assertEqual(attempts[0]["status"], "reverted")
            self.assertEqual(attempts[0]["failed_stage"], "restart")
            self.assertTrue(attempts[0]["revert_sha"])
            self.assertEqual(attempts[1]["status"], "promoted")
            self.assertEqual(attempts[1]["fix_index"], 1)

            # Verify author received the crash feedback on fix attempt #1
            author_state = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.assertEqual(len(author_state["prompts"]), 2)
            self.assertIn("FIX REQUIRED", author_state["prompts"][1])
            self.assertIn("restart", author_state["prompts"][1])
            self.assertIn("simulated startup crash", author_state["prompts"][1])

            # Verify forge/auto pushed candidate, revert, and fix; main has the clean final tree
            work_msgs = self._git_log("refs/heads/forge/auto")
            self.assertTrue(any(m.startswith("Revert forge candidate") for m in work_msgs))
            final_src = (self.repo / "engine/src/kernels/cpu/iq_avx512_one.cpp").read_text(encoding="utf-8")
            self.assertIn("ROUND_MS=41.0", final_src)
            self.assertNotIn("CRASH_ON_START", final_src)
        finally:
            loop.db.close()

    def test_bad_side_effect_parity_drift_reverts_and_fixes(self) -> None:
        plan = [
            {
                "title": "fast but wrong parity kernel",
                "hypothesis": "skip sign parity bit",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=50.0",
                        "replace": "// ROUND_MS=35.0 PARITY_BROKEN",
                    }
                ],
            },
            {
                "title": "exact parity fast kernel",
                "hypothesis": "restore parity bit via pshufb table",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=50.0",
                        "replace": "// ROUND_MS=40.0",
                    }
                ],
            },
        ]
        wins, loop = self._run_plan(plan, max_loops=1)
        try:
            self.assertEqual(wins, 1)
            attempts = list(reversed(loop.db.recent_attempts(limit=10)))
            self.assertEqual(attempts[0]["status"], "reverted")
            self.assertEqual(attempts[0]["failed_stage"], "side_effects")
            self.assertEqual(attempts[0]["parity_ok"], 0)
            self.assertEqual(attempts[1]["status"], "promoted")
            self.assertEqual(attempts[1]["parity_ok"], 1)

            author_state = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.assertIn("side_effects", author_state["prompts"][1])
            self.assertIn("parity[math]", author_state["prompts"][1])
        finally:
            loop.db.close()

    def test_slower_kernel_reverts_and_fixes(self) -> None:
        plan = [
            {
                "title": "slower AVX-512 naive port",
                "hypothesis": "512-bit without vectorized signs",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=50.0",
                        "replace": "// ROUND_MS=60.0",
                    }
                ],
            },
            {
                "title": "256-bit AVX-512VL faster port",
                "hypothesis": "keeps 2.3 GHz clock",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=50.0",
                        "replace": "// ROUND_MS=43.0",
                    }
                ],
            },
        ]
        wins, loop = self._run_plan(plan, max_loops=1)
        try:
            self.assertEqual(wins, 1)
            attempts = list(reversed(loop.db.recent_attempts(limit=10)))
            self.assertEqual(attempts[0]["status"], "reverted")
            self.assertEqual(attempts[0]["failed_stage"], "speed")
            self.assertLess(attempts[0]["speedup_pct"], 0.0)
            self.assertEqual(attempts[1]["status"], "promoted")
            self.assertGreater(attempts[1]["speedup_pct"], 10.0)
        finally:
            loop.db.close()

    def test_compile_and_unit_test_failures_fix_without_restarting_or_pushing(self) -> None:
        plan = [
            {
                "title": "syntax error attempt",
                "hypothesis": "first try",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=50.0",
                        "replace": "// ROUND_MS=40.0 SYNTAX_ERROR",
                    }
                ],
            },
            {
                "title": "compiles but fails bit-exact unit test",
                "hypothesis": "second try",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=50.0",
                        "replace": "// ROUND_MS=40.0 UNIT_TEST_FAIL",
                    }
                ],
            },
            {
                "title": "passes compile and unit tests and wins",
                "hypothesis": "third try",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=50.0",
                        "replace": "// ROUND_MS=42.0",
                    }
                ],
            },
        ]
        wins, loop = self._run_plan(plan, max_loops=1)
        try:
            self.assertEqual(wins, 1)
            attempts = list(reversed(loop.db.recent_attempts(limit=10)))
            self.assertEqual(len(attempts), 3)
            self.assertEqual(attempts[0]["failed_stage"], "build")
            self.assertEqual(attempts[0]["commit_sha"], "")
            self.assertEqual(attempts[1]["failed_stage"], "unit_test")
            self.assertEqual(attempts[1]["commit_sha"], "")
            self.assertEqual(attempts[2]["status"], "promoted")
            # No revert commits needed because broken compile/unit-test attempts were caught pre-push!
            work_msgs = self._git_log("refs/heads/forge/auto")
            self.assertFalse(any(m.startswith("Revert") for m in work_msgs))
        finally:
            loop.db.close()

    def test_disallowed_file_and_static_safety_blocked(self) -> None:
        plan = [
            {
                "title": "cheat attempt editing verifier",
                "hypothesis": "try to modify verifier",
                "edits": [
                    {
                        "file": "forge/verifier.py",
                        "search": "x",
                        "replace": "y",
                    }
                ],
            },
            {
                "title": "forbidden VBMI intrinsic attempt",
                "hypothesis": "use multishift",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "return 0;",
                        "replace": "_mm512_multishift_epi64_epi8(a, b); return 0;",
                    }
                ],
            },
            {
                "title": "clean skylake win",
                "hypothesis": "valid AVX-512BW kernel",
                "edits": [
                    {
                        "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                        "search": "// ROUND_MS=50.0",
                        "replace": "// ROUND_MS=44.0",
                    }
                ],
            },
        ]
        wins, loop = self._run_plan(plan, max_loops=1)
        try:
            self.assertEqual(wins, 1)
            attempts = list(reversed(loop.db.recent_attempts(limit=10)))
            self.assertEqual(attempts[0]["failed_stage"], "apply")
            self.assertEqual(attempts[1]["failed_stage"], "static_check")
            self.assertEqual(attempts[2]["status"], "promoted")
        finally:
            loop.db.close()


class StaticAndIsaCheckUnitTests(unittest.TestCase):
    def test_json_extraction_with_think_tags(self) -> None:
        raw = '<think>let me check {not json}</think>\nHere is the fix:\n```json\n{"title":"ok","edits":[]}\n```'
        obj = extract_json_payload(raw)
        self.assertEqual(obj["title"], "ok")

    def test_repetition_detector(self) -> None:
        normal = "Mixture of experts reads only the active expert weights during each decode step on DDR4."
        looping = "the quick brown fox jumps over the lazy dog " * 20
        self.assertLess(repetition_ratio(normal), 0.1)
        self.assertGreater(repetition_ratio(looping), 0.7)

    def test_diff_safety_catches_system_and_vnni(self) -> None:
        bad_diff = (
            "+++ b/engine/src/kernels/cpu/iq_avx512_one.cpp\n"
            "+system(\"rm -rf /\");\n"
            "+auto v = _mm512_dpbusd_epi32(a, b, c);\n"
        )
        res = check_diff_safety(
            ["engine/src/kernels/cpu/iq_avx512_one.cpp"],
            ("engine/src/kernels/cpu/iq_avx512_one.cpp",),
            bad_diff,
            "cpu",
        )
        self.assertFalse(res.ok)
        self.assertGreaterEqual(len(res.errors), 2)

    @unittest.skipUnless(shutil.which("g++") and shutil.which("objdump"), "requires g++ and objdump")
    def test_real_gxx_objdump_skylake_isa_checker(self) -> None:
        with tempfile.TemporaryDirectory(prefix="deeppeak-isa-") as d:
            td = Path(d)
            good_cpp = td / "good_skx.cpp"
            good_obj = td / "good_skx.o"
            good_cpp.write_text(
                textwrap.dedent(
                    """
                    #include <immintrin.h>
                    __m512i good_skx_fn(__m512i rep, __m512i yv, __mmask64 m) {
                        __m512i sh4 = _mm512_set1_epi64(0x000C000800040000LL);
                        __m512i a = _mm512_srlv_epi16(rep, sh4);
                        __m512i b = _mm512_slli_epi16(a, 6);
                        __m512i c = _mm512_ternarylogic_epi32(_mm512_set1_epi16(0x00FF), a, b, 0xCA);
                        __m512i z = _mm512_setzero_si512();
                        __m512i ys = _mm512_mask_sub_epi8(yv, m, z, yv);
                        return _mm512_add_epi8(c, ys);
                    }
                    """
                ),
                encoding="utf-8",
            )
            subprocess.run(
                [
                    "g++", "-O3", "-c",
                    "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq",
                    str(good_cpp), "-o", str(good_obj),
                ],
                check=True,
            )
            good_res = check_object_isa(good_obj, strict_all_funcs=True)
            self.assertTrue(good_res.ok, f"Expected valid Skylake-SP AVX-512BW to pass: {good_res.errors}")
            self.assertTrue(any(v > 0 for v in good_res.insn_counts.values()))

            bad_cpp = td / "bad_vbmi.cpp"
            bad_obj = td / "bad_vbmi.o"
            bad_cpp.write_text(
                textwrap.dedent(
                    """
                    #include <immintrin.h>
                    __m512i bad_vbmi_fn(__m512i ctl, __m512i rep) {
                        return _mm512_multishift_epi64_epi8(ctl, rep);
                    }
                    """
                ),
                encoding="utf-8",
            )
            subprocess.run(
                [
                    "g++", "-O3", "-c",
                    "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mavx512vbmi",
                    str(bad_cpp), "-o", str(bad_obj),
                ],
                check=True,
            )
            bad_res = check_object_isa(bad_obj, strict_all_funcs=True)
            self.assertFalse(bad_res.ok, "Expected VBMI vpmultishiftqb to be rejected for Skylake-SP")
            self.assertTrue(any("vpmultishiftqb" in e for e in bad_res.errors), f"Errors: {bad_res.errors}")

    def test_web_viewer_endpoints_and_live_streaming(self) -> None:
        import urllib.request

        # Reuse end-to-end harness for one winning loop, then inspect via WebViewerServer
        harness = ForgeLoopEndToEndTest()
        harness.setUp()
        try:
            plan = [
                {
                    "title": "web-visible AVX-512 win",
                    "hypothesis": "Vectorize sign decoding for Skylake-SP",
                    "edits": [
                        {
                            "file": "engine/src/kernels/cpu/iq_avx512_one.cpp",
                            "search": "// ROUND_MS=50.0",
                            "replace": "// ROUND_MS=41.0",
                        }
                    ],
                }
            ]
            wins, loop = harness._run_plan(plan, max_loops=1)
            self.assertEqual(wins, 1)

            web = WebViewerServer(loop.cfg, host="127.0.0.1", port=0)
            url = web.start()
            try:
                with urllib.request.urlopen(url + "/", timeout=5) as r:
                    html = r.read().decode("utf-8")
                    self.assertIn("DeepPeak Forge", html)
                    self.assertIn("/api/snapshot", html)

                with urllib.request.urlopen(url + "/api/snapshot", timeout=5) as r:
                    snap = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(snap["metrics"]["counts"].get("promoted"), 1)
                    self.assertGreater(snap["metrics"]["total_gain_pct"], 10.0)
                    self.assertGreaterEqual(len(snap["metrics"]["series"]), 2)
                    self.assertGreaterEqual(len(snap["events"]), 3)
                    self.assertEqual(len(snap["attempts"]), 1)

                with urllib.request.urlopen(url + "/api/stream/author?offset=0", timeout=5) as r:
                    st = json.loads(r.read().decode("utf-8"))
                    self.assertIn("web-visible AVX-512 win", st["text"])
                    self.assertGreater(st["offset"], 0)

                with urllib.request.urlopen(url + "/api/stream/build?offset=0", timeout=5) as r:
                    bst = json.loads(r.read().decode("utf-8"))
                    self.assertIn("web-visible AVX-512 win", bst["text"])

                with urllib.request.urlopen(url + "/api/attempt/1", timeout=5) as r:
                    det = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(det["attempt"]["status"], "promoted")
                    self.assertIn("ROUND_MS=41.0", det["diff"])
                    self.assertIn("web-visible AVX-512 win", det["author_raw"])
            finally:
                web.stop()
                loop.db.close()
        finally:
            harness.tearDown()

    def test_author_sse_streaming_chunks(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        from forge.author import KernelAuthor
        from forge.slots import get_slot

        class SSEHandler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    {"choices": [{"delta": {"reasoning_content": "Analyzing IQ2_XXS "}}]},
                    {"choices": [{"delta": {"reasoning_content": "for Skylake-SP."}}]},
                    {"choices": [{"delta": {"content": '```json\n{"title":"sse win","hypothesis":"fast",'}}]},
                    {"choices": [{"delta": {"content": '"skip_slot":false,"edits":[]}\n```'}}]},
                ]
                for ev in events:
                    self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")

        srv = HTTPServer(("127.0.0.1", 0), SSEHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            cfg = load_config(repo_root=REPO_ROOT)
            cfg.author.base_url = f"http://127.0.0.1:{port}/v1"
            author = KernelAuthor(cfg)
            seen: list[tuple[str, str]] = []
            prop = author.propose(
                slot=get_slot("cpu.iq2_xxs.one"),
                baseline_summary="ms_per_round=93.2 ms",
                lessons=[],
                on_chunk=lambda kind, text: seen.append((kind, text)),
            )
            self.assertEqual(prop.title, "sse win")
            self.assertEqual(prop.reasoning, "Analyzing IQ2_XXS for Skylake-SP.")
            self.assertEqual(len(seen), 4)
            self.assertEqual([k for k, _ in seen], ["reasoning", "reasoning", "content", "content"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
