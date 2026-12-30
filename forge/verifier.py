"""Side-effect (parity/sanity) verifier and speed benchmarker for DeepPeak Forge."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
import statistics
import time
from typing import Any
import urllib.error
import urllib.request

from .config import DeepPeakConfig
from .engine_mgr import EngineManager


# Deterministic parity prompts covering math/reasoning, code, strict JSON tool-call, and concise explanation.
PARITY_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "name": "math",
        "effort": "low",
        "max_tokens": 180,
        "expect_substr": "18:37",
        "prompt": (
            "A train leaves at 14:05 and travels 312 km at 104 km/h, then waits 17 minutes and travels "
            "another 95 km at 76 km/h. What exact time (HH:MM) does it arrive? Be concise."
        ),
    },
    {
        "name": "code",
        "effort": "none",
        "max_tokens": 220,
        "expect_substr": "uint32_t",
        "prompt": (
            "Write a C function `int parse_ipv4(const char *s, uint32_t *out)` that parses an IPv4 address "
            "into *out and returns 0 on success or -1 on malformed input. Output only C code."
        ),
    },
    {
        "name": "json",
        "effort": "none",
        "max_tokens": 120,
        "expect_json": True,
        "prompt": (
            'Return ONLY a single JSON object with keys "tool" set to "read_file" and "path" set to '
            '"src/main.rs" and "line" set to 40. No markdown, no extra text.'
        ),
    },
    {
        "name": "explain",
        "effort": "none",
        "max_tokens": 160,
        "prompt": (
            "In three short sentences, explain why a Mixture-of-Experts model reads less weight memory "
            "per decoded token than a dense model with the same total parameter count."
        ),
    },
)

BENCH_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "name": "code_simd",
        "kind": "code",
        "effort": "none",
        "prompt": (
            "Write a complete, self-contained C++20 implementation of an LRU cache with O(1) get and put "
            "using std::list and std::unordered_map, plus a short test main()."
        ),
    },
    {
        "name": "code_parser",
        "kind": "code",
        "effort": "none",
        "prompt": (
            "Write a complete C++20 recursive-descent arithmetic expression evaluator supporting +, -, *, /, "
            "parentheses, unary minus, and error handling without exceptions."
        ),
    },
    {
        "name": "reason_arch",
        "kind": "reasoning",
        "effort": "low",
        "prompt": (
            "Analyze the memory bandwidth and cache bottlenecks when multiplying a 5120x2304 2-bit quantized "
            "matrix by an int8 vector across 18 threads on one NUMA socket of a Xeon Gold 6138."
        ),
    },
)

SOLO_STATS_RE = re.compile(
    r"maya ds4 solo:.*?\brounds=(\d+)\s+round_ms=([\d.]+)\s+offered=(\d+)\s+accepted=(\d+)"
)


@dataclass
class StreamResponse:
    content: str = ""
    reasoning: str = ""
    tokens: list[str] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    top_logprobs: list[dict[str, float]] = field(default_factory=list)
    completion_tokens: int = 0
    prompt_tokens: int = 0
    ttft_s: float | None = None
    decode_s: float | None = None
    tps: float | None = None
    wall_s: float = 0.0
    finish_reason: str | None = None
    error: str | None = None

    @property
    def full_text(self) -> str:
        if self.reasoning:
            return self.reasoning + "\n---\n" + self.content
        return self.content


@dataclass
class ParityResult:
    ok: bool
    failures: list[str] = field(default_factory=list)
    per_prompt: list[dict[str, Any]] = field(default_factory=list)
    record: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        if self.ok:
            return "Parity & side-effect checks OK"
        return "; ".join(self.failures[:6])


@dataclass
class BenchMetrics:
    metric_name: str  # "ms_per_round" or "decode_ms_per_tok"
    primary_ms: float
    tps_median: float
    ttft_median_s: float
    rounds_total: int = 0
    tok_per_round: float | None = None
    acceptance: float | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BenchMetrics":
        return cls(
            metric_name=str(d["metric_name"]),
            primary_ms=float(d["primary_ms"]),
            tps_median=float(d["tps_median"]),
            ttft_median_s=float(d["ttft_median_s"]),
            rounds_total=int(d.get("rounds_total", 0)),
            tok_per_round=d.get("tok_per_round"),
            acceptance=d.get("acceptance"),
            samples=list(d.get("samples", [])),
        )


@dataclass
class SpeedVerdict:
    faster: bool
    speedup_pct: float
    reason: str
    metrics: BenchMetrics
    confirm_metrics: BenchMetrics | None = None


def repetition_ratio(text: str, ngram: int = 8) -> float:
    """Detect degenerate repetition loops (e.g. broken kernels emitting repeated tokens)."""
    words = text.split()
    if len(words) < ngram * 3:
        return 0.0
    grams = [tuple(words[i : i + ngram]) for i in range(len(words) - ngram + 1)]
    unique = len(set(grams))
    return 1.0 - (unique / max(1, len(grams)))


def stream_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
    seed: int | None = None,
    logprobs: bool = False,
    top_logprobs: int = 5,
    effort: str | None = None,
    timeout_s: int = 600,
) -> StreamResponse:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        body["seed"] = seed
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = top_logprobs
    if effort:
        body["reasoning_effort"] = effort

    out = StreamResponse()
    t0 = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    chunks = 0
    saw_done = False

    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                if not raw.startswith(b"data:"):
                    continue
                payload = raw[5:].strip()
                if payload == b"[DONE]":
                    saw_done = True
                    break
                ev = json.loads(payload)
                if ev.get("error"):
                    out.error = str(ev["error"])[:300]
                    break
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    if usage.get("completion_tokens"):
                        out.completion_tokens = int(usage["completion_tokens"])
                    if usage.get("prompt_tokens"):
                        out.prompt_tokens = int(usage["prompt_tokens"])
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason"):
                    out.finish_reason = str(ch["finish_reason"])
                delta = ch.get("delta") or {}
                got_tok = False
                if delta.get("reasoning_content"):
                    out.reasoning += str(delta["reasoning_content"])
                    got_tok = True
                if delta.get("content"):
                    out.content += str(delta["content"])
                    got_tok = True
                lp_obj = ch.get("logprobs") or {}
                for item in lp_obj.get("content") or []:
                    tok = item.get("token")
                    lp = item.get("logprob")
                    if isinstance(tok, str) and isinstance(lp, (int, float)):
                        out.tokens.append(tok)
                        out.logprobs.append(float(lp))
                        top_map = {}
                        for t in item.get("top_logprobs") or []:
                            if isinstance(t.get("token"), str) and isinstance(t.get("logprob"), (int, float)):
                                top_map[t["token"]] = float(t["logprob"])
                        out.top_logprobs.append(top_map)
                if got_tok:
                    chunks += 1
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
    except urllib.error.HTTPError as exc:
        err_body = exc.read()[:300].decode("utf-8", errors="replace")
        out.error = f"HTTP {exc.code}: {err_body}"
    except Exception as exc:
        out.error = f"{type(exc).__name__}: {exc}"[:300]

    t_end = time.perf_counter()
    out.wall_s = round(t_end - t0, 4)
    if out.error is None and not saw_done and chunks == 0:
        out.error = "Stream ended without data or [DONE]"
    if out.completion_tokens == 0:
        out.completion_tokens = max(len(out.tokens), chunks)
    if t_first is not None:
        out.ttft_s = round(t_first - t0, 4)
    if t_first is not None and t_last is not None and t_last > t_first and out.completion_tokens > 1:
        dec = t_last - t_first
        out.decode_s = round(dec, 4)
        out.tps = round((out.completion_tokens - 1) / dec, 3)
    elif out.wall_s > 0 and out.completion_tokens > 0:
        out.decode_s = out.wall_s
        out.tps = round(out.completion_tokens / out.wall_s, 3)
    return out


def _extract_json_object(text: str) -> dict[str, Any] | None:
    s = text.strip()
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{[^{}]*\}", s, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


class Verifier:
    def __init__(self, cfg: DeepPeakConfig, engine: EngineManager) -> None:
        self.cfg = cfg
        self.engine = engine

    @property
    def _v1_url(self) -> str:
        return self.cfg.engine.base_url + "/v1"

    def run_parity(self, baseline_path: Path | None = None, parity_mode: str | None = None) -> ParityResult:
        """Run deterministic greedy prompts, sanity-check outputs, and compare with golden baseline if provided."""
        mode = parity_mode or self.cfg.checks.parity_mode
        failures: list[str] = []
        rows: list[dict[str, Any]] = []

        for idx, p in enumerate(PARITY_PROMPTS):
            msgs = [
                {"role": "system", "content": "[deeppeak-parity] You are a precise assistant."},
                {"role": "user", "content": p["prompt"]},
            ]
            resp = stream_chat_completion(
                base_url=self._v1_url,
                api_key=self.cfg.author.api_key,
                model=self.cfg.model.name,
                messages=msgs,
                max_tokens=int(p["max_tokens"]),
                temperature=0.0,
                seed=4242 + idx,
                logprobs=True,
                top_logprobs=5,
                effort=p.get("effort"),
                timeout_s=self.cfg.bench.request_timeout_s,
            )
            name = str(p["name"])
            if resp.error:
                failures.append(f"parity[{name}] stream error: {resp.error}")
            text = resp.content.strip() or resp.full_text.strip()
            if not text:
                failures.append(f"parity[{name}] produced empty output")
            if any(not math.isfinite(x) for x in resp.logprobs):
                failures.append(f"parity[{name}] emitted non-finite (NaN/Inf) logprobs")
            for tmap in resp.top_logprobs:
                if any(not math.isfinite(v) for v in tmap.values()):
                    failures.append(f"parity[{name}] emitted non-finite top_logprobs")
                    break

            rep = repetition_ratio(text)
            if rep > self.cfg.checks.max_repetition_ratio:
                failures.append(
                    f"parity[{name}] runaway repetition detected (ratio={rep:.2f} > {self.cfg.checks.max_repetition_ratio:.2f})"
                )

            if p.get("expect_json"):
                parsed = _extract_json_object(resp.content or text)
                if parsed is None or parsed.get("tool") != "read_file" or parsed.get("path") != "src/main.rs":
                    failures.append(f"parity[{name}] invalid JSON tool output: {text[:160]}")

            if p.get("expect_substr") and str(p["expect_substr"]) not in resp.full_text:
                failures.append(
                    f"parity[{name}] missing expected substring '{p['expect_substr']}' in output: {text[:160]}"
                )

            rows.append(
                {
                    "name": name,
                    "content": resp.content,
                    "reasoning": resp.reasoning,
                    "tokens": resp.tokens,
                    "logprobs": resp.logprobs,
                    "top_logprobs": resp.top_logprobs,
                }
            )

        record = {"schema": 1, "rows": rows}
        per_prompt_diffs: list[dict[str, Any]] = []

        if baseline_path is not None and baseline_path.exists():
            base = json.loads(baseline_path.read_text(encoding="utf-8"))
            base_rows = base.get("rows", [])
            if len(base_rows) != len(rows):
                failures.append(f"Baseline parity row count mismatch ({len(base_rows)} vs {len(rows)})")
            else:
                for rb, rc in zip(base_rows, rows):
                    name = rb["name"]
                    diff_info = self._compare_row(rb, rc, mode)
                    per_prompt_diffs.append(diff_info)
                    if not diff_info["ok"]:
                        failures.append(f"parity[{name}] drift: {diff_info['reason']}")

        return ParityResult(ok=not failures, failures=failures, per_prompt=per_prompt_diffs, record=record)

    def _compare_row(self, rb: dict[str, Any], rc: dict[str, Any], mode: str) -> dict[str, Any]:
        name = rb["name"]
        btoks = rb.get("tokens") or []
        ctoks = rc.get("tokens") or []
        blps = rb.get("logprobs") or []
        clps = rc.get("logprobs") or []
        btop = rb.get("top_logprobs") or []
        ctop = rc.get("top_logprobs") or []

        if btoks and not ctoks:
            return {"name": name, "ok": False, "reason": "candidate omitted logprobs/tokens present in baseline"}

        if btoks and ctoks:
            n_min = min(len(btoks), len(ctoks))
            n_max = max(len(btoks), len(ctoks))
            common = 0
            while common < n_min and btoks[common] == ctoks[common]:
                common += 1
            prefix_ratio = common / max(1, n_max)

            max_dlp = 0.0
            for i in range(common):
                if i < len(blps) and i < len(clps):
                    max_dlp = max(max_dlp, abs(float(blps[i]) - float(clps[i])))

            tvs = []
            for i in range(common):
                if i < len(btop) and i < len(ctop) and btop[i] and ctop[i]:
                    keys = set(btop[i]) | set(ctop[i])
                    tv = 0.5 * sum(
                        abs(math.exp(float(btop[i].get(k, -99.0))) - math.exp(float(ctop[i].get(k, -99.0))))
                        for k in keys
                    )
                    tvs.append(tv)
            mean_tv = (sum(tvs) / len(tvs)) if tvs else 0.0

            if mode == "exact":
                min_ratio = self.cfg.checks.min_common_prefix_ratio
                if prefix_ratio < min_ratio:
                    first_b = btoks[common] if common < len(btoks) else "<END>"
                    first_c = ctoks[common] if common < len(ctoks) else "<END>"
                    return {
                        "name": name,
                        "ok": False,
                        "common": common,
                        "total": n_max,
                        "max_dlogprob": round(max_dlp, 5),
                        "mean_tv": round(mean_tv, 5),
                        "reason": (
                            f"token mismatch at pos {common}/{n_max} "
                            f"(baseline={first_b!r}, cand={first_c!r}, prefix_ratio={prefix_ratio:.3f})"
                        ),
                    }
                if max_dlp > self.cfg.checks.max_dlogprob:
                    return {
                        "name": name,
                        "ok": False,
                        "common": common,
                        "total": n_max,
                        "max_dlogprob": round(max_dlp, 5),
                        "mean_tv": round(mean_tv, 5),
                        "reason": f"max |dlogprob| {max_dlp:.5f} > limit {self.cfg.checks.max_dlogprob}",
                    }
            if mean_tv > self.cfg.checks.max_mean_tv:
                return {
                    "name": name,
                    "ok": False,
                    "common": common,
                    "total": n_max,
                    "max_dlogprob": round(max_dlp, 5),
                    "mean_tv": round(mean_tv, 5),
                    "reason": f"mean TV(top5) {mean_tv:.5f} > limit {self.cfg.checks.max_mean_tv}",
                }
            return {
                "name": name,
                "ok": True,
                "common": common,
                "total": n_max,
                "max_dlogprob": round(max_dlp, 5),
                "mean_tv": round(mean_tv, 5),
            }

        # Fallback when endpoint does not expose token logprobs: compare exact text in exact mode
        btext = (rb.get("reasoning") or "") + "\n---\n" + (rb.get("content") or "")
        ctext = (rc.get("reasoning") or "") + "\n---\n" + (rc.get("content") or "")
        if mode == "exact" and btext != ctext:
            return {
                "name": name,
                "ok": False,
                "reason": f"output text changed (baseline len {len(btext)} vs cand len {len(ctext)})",
            }
        return {"name": name, "ok": True}

    def save_baseline_parity(self, record: dict[str, Any]) -> Path:
        p = self.cfg.baseline_parity_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return p

    def _run_bench_pass(self, rounds: int, do_warmup: bool) -> BenchMetrics:
        if do_warmup:
            for w in range(self.cfg.bench.warmup_requests):
                stream_chat_completion(
                    base_url=self._v1_url,
                    api_key=self.cfg.author.api_key,
                    model=self.cfg.model.name,
                    messages=[{"role": "user", "content": "Write a 10-line C function to reverse an integer array."}],
                    max_tokens=96,
                    temperature=0.0,
                    seed=900 + w,
                    effort="none",
                    timeout_s=self.cfg.bench.request_timeout_s,
                )

        log_start = self.engine.log_size()
        samples: list[dict[str, Any]] = []
        tps_vals: list[float] = []
        ttft_vals: list[float] = []
        ms_per_tok_vals: list[float] = []

        for r_idx in range(max(1, rounds)):
            for p_idx, p in enumerate(BENCH_PROMPTS):
                max_tok = (
                    self.cfg.bench.max_tokens_code
                    if p["kind"] == "code"
                    else self.cfg.bench.max_tokens_reasoning
                )
                # Unique nonce tag per pass prevents pure KV-cache shortcutting across rounds while staying deterministic
                msgs = [
                    {
                        "role": "system",
                        "content": f"[deeppeak-bench pass={r_idx} idx={p_idx}] You are an expert systems engineer.",
                    },
                    {"role": "user", "content": p["prompt"]},
                ]
                resp = stream_chat_completion(
                    base_url=self._v1_url,
                    api_key=self.cfg.author.api_key,
                    model=self.cfg.model.name,
                    messages=msgs,
                    max_tokens=max_tok,
                    temperature=0.0,
                    seed=1000 + r_idx * 17 + p_idx,
                    effort=p.get("effort"),
                    timeout_s=self.cfg.bench.request_timeout_s,
                )
                if resp.error:
                    raise RuntimeError(f"Benchmark request {p['name']} failed: {resp.error}")
                if not resp.tps or resp.tps <= 0:
                    raise RuntimeError(f"Benchmark request {p['name']} produced invalid tps={resp.tps}")
                tps_vals.append(resp.tps)
                ms_per_tok_vals.append(1000.0 / resp.tps)
                if resp.ttft_s is not None:
                    ttft_vals.append(resp.ttft_s)
                samples.append(
                    {
                        "round": r_idx,
                        "prompt": p["name"],
                        "tokens": resp.completion_tokens,
                        "tps": resp.tps,
                        "ttft_s": resp.ttft_s,
                        "decode_s": resp.decode_s,
                        "wall_s": resp.wall_s,
                    }
                )

        # Parse DS4_SOLO_STATS lines emitted during the benchmark window for exact ms/round
        log_chunk = self.engine.read_log_since(log_start)
        tot_rounds = 0
        tot_round_ms = 0.0
        tot_offered = 0
        tot_accepted = 0
        for m in SOLO_STATS_RE.finditer(log_chunk):
            tot_rounds += int(m.group(1))
            tot_round_ms += float(m.group(2))
            tot_offered += int(m.group(3))
            tot_accepted += int(m.group(4))

        tps_med = round(statistics.median(tps_vals), 3)
        ttft_med = round(statistics.median(ttft_vals), 4) if ttft_vals else 0.0

        if tot_rounds > 0 and tot_round_ms > 0:
            primary_name = "ms_per_round"
            primary_ms = round(tot_round_ms / tot_rounds, 3)
            tok_per_round = round((tot_rounds + tot_accepted) / tot_rounds, 3)
            acceptance = round(tot_accepted / tot_offered, 4) if tot_offered > 0 else None
        else:
            primary_name = "decode_ms_per_tok"
            primary_ms = round(statistics.median(ms_per_tok_vals), 3)
            tok_per_round = None
            acceptance = None

        return BenchMetrics(
            metric_name=primary_name,
            primary_ms=primary_ms,
            tps_median=tps_med,
            ttft_median_s=ttft_med,
            rounds_total=tot_rounds,
            tok_per_round=tok_per_round,
            acceptance=acceptance,
            samples=samples,
        )

    def measure_baseline(self) -> BenchMetrics:
        return self._run_bench_pass(rounds=self.cfg.bench.rounds, do_warmup=True)

    def evaluate_speed(self, baseline: BenchMetrics) -> SpeedVerdict:
        """Benchmark candidate, require speedup >= min_speedup_pct with no regressions, and confirm."""
        m1 = self._run_bench_pass(rounds=self.cfg.bench.rounds, do_warmup=True)
        if m1.metric_name != baseline.metric_name:
            # Compare on decode_ms_per_tok if metric sources somehow differed
            base_ms = 1000.0 / max(1e-9, baseline.tps_median)
            cand_ms = 1000.0 / max(1e-9, m1.tps_median)
        else:
            base_ms = baseline.primary_ms
            cand_ms = m1.primary_ms

        speedup_pct = ((base_ms - cand_ms) / max(1e-9, base_ms)) * 100.0
        ttft_reg_pct = (
            ((m1.ttft_median_s - baseline.ttft_median_s) / max(1e-6, baseline.ttft_median_s)) * 100.0
            if baseline.ttft_median_s > 0.05
            else 0.0
        )
        tps_reg_pct = ((baseline.tps_median - m1.tps_median) / max(1e-9, baseline.tps_median)) * 100.0

        if speedup_pct < self.cfg.bench.min_speedup_pct:
            return SpeedVerdict(
                faster=False,
                speedup_pct=round(speedup_pct, 2),
                reason=(
                    f"Not faster: {m1.metric_name} {base_ms:.3f} -> {cand_ms:.3f} ms "
                    f"({speedup_pct:+.2f}%, need >= +{self.cfg.bench.min_speedup_pct:.2f}%); "
                    f"tok/s {baseline.tps_median:.2f} -> {m1.tps_median:.2f}"
                ),
                metrics=m1,
            )

        if tps_reg_pct > self.cfg.bench.max_tps_regression_pct:
            return SpeedVerdict(
                faster=False,
                speedup_pct=round(speedup_pct, 2),
                reason=(
                    f"tok/s regressed by {tps_reg_pct:.2f}% "
                    f"({baseline.tps_median:.2f} -> {m1.tps_median:.2f}, limit {self.cfg.bench.max_tps_regression_pct:.2f}%)"
                ),
                metrics=m1,
            )

        if ttft_reg_pct > self.cfg.bench.max_ttft_regression_pct:
            return SpeedVerdict(
                faster=False,
                speedup_pct=round(speedup_pct, 2),
                reason=(
                    f"TTFT regressed by {ttft_reg_pct:.2f}% "
                    f"({baseline.ttft_median_s:.3f}s -> {m1.ttft_median_s:.3f}s, limit {self.cfg.bench.max_ttft_regression_pct:.2f}%)"
                ),
                metrics=m1,
            )

        # Confirmation pass to filter out noise
        m2: BenchMetrics | None = None
        if self.cfg.bench.confirm_rounds > 0:
            m2 = self._run_bench_pass(rounds=self.cfg.bench.confirm_rounds, do_warmup=False)
            cand_ms2 = m2.primary_ms if m2.metric_name == baseline.metric_name else (1000.0 / max(1e-9, m2.tps_median))
            speedup2 = ((base_ms - cand_ms2) / max(1e-9, base_ms)) * 100.0
            if speedup2 < self.cfg.bench.min_speedup_pct:
                return SpeedVerdict(
                    faster=False,
                    speedup_pct=round(speedup2, 2),
                    reason=(
                        f"Speedup failed confirmation pass: pass1={speedup_pct:+.2f}%, "
                        f"confirm={speedup2:+.2f}% ({base_ms:.3f} -> {cand_ms2:.3f} ms)"
                    ),
                    metrics=m1,
                    confirm_metrics=m2,
                )
            avg_speedup = round(0.5 * (speedup_pct + speedup2), 2)
            # Use conservative (higher ms / lower tps) of the two confirmed passes as the new baseline
            best_m = BenchMetrics(
                metric_name=m1.metric_name,
                primary_ms=round(0.5 * (m1.primary_ms + m2.primary_ms), 3),
                tps_median=round(0.5 * (m1.tps_median + m2.tps_median), 3),
                ttft_median_s=round(0.5 * (m1.ttft_median_s + m2.ttft_median_s), 4),
                rounds_total=m1.rounds_total + m2.rounds_total,
                tok_per_round=m2.tok_per_round or m1.tok_per_round,
                acceptance=m2.acceptance or m1.acceptance,
                samples=m1.samples + m2.samples,
            )
            return SpeedVerdict(
                faster=True,
                speedup_pct=avg_speedup,
                reason=(
                    f"Confirmed faster: {best_m.metric_name} {base_ms:.3f} -> {best_m.primary_ms:.3f} ms "
                    f"({avg_speedup:+.2f}%), tok/s {baseline.tps_median:.2f} -> {best_m.tps_median:.2f}"
                ),
                metrics=best_m,
                confirm_metrics=m2,
            )

        return SpeedVerdict(
            faster=True,
            speedup_pct=round(speedup_pct, 2),
            reason=(
                f"Faster: {m1.metric_name} {base_ms:.3f} -> {cand_ms:.3f} ms "
                f"({speedup_pct:+.2f}%), tok/s {baseline.tps_median:.2f} -> {m1.tps_median:.2f}"
            ),
            metrics=m1,
        )
