"""Main autonomous Forge loop: write -> build/check -> push -> restart -> verify -> promote or revert-and-fix."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import signal
import time
from typing import Callable

from .author import FailureFeedback, KernelAuthor
from .builder import Builder
from .config import DeepPeakConfig
from .db import ForgeDB, utcnow
from .engine_mgr import EngineManager
from .git_ops import GitOps
from .isa_check import check_diff_safety
from .live import LiveTracker
from .slots import SlotSpec, get_slot
from .verifier import BenchMetrics, Verifier


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[deeppeak {ts}] {msg}", flush=True)


class ForgeLoop:
    def __init__(
        self,
        cfg: DeepPeakConfig,
        db: ForgeDB | None = None,
        git: GitOps | None = None,
        builder: Builder | None = None,
        engine: EngineManager | None = None,
        verifier: Verifier | None = None,
        author: KernelAuthor | None = None,
        live: LiveTracker | None = None,
        log_fn: Callable[[str], None] = _log,
    ) -> None:
        self.cfg = cfg
        self.db = db or ForgeDB(cfg.db_path)
        self.git = git or GitOps(cfg.repo_root, cfg.git)
        self.builder = builder or Builder(cfg)
        self.engine = engine or EngineManager(cfg)
        self.verifier = verifier or Verifier(cfg, self.engine)
        self.author = author or KernelAuthor(cfg)
        self.live = live or LiveTracker(cfg.paths.state_dir)
        self._raw_log = log_fn
        self._stop_requested = False

    def log(self, msg: str, level: str = "info") -> None:
        self._raw_log(msg)
        self.live.emit_event(msg, level=level)

    def _sync_engine_log(self) -> None:
        if self.engine.log_path is not None:
            self.live.update(engine_log=str(self.engine.log_path))

    def request_stop(self, *_args: object) -> None:
        if self._stop_requested:
            self.log("Second stop signal received; aborting immediately and stopping engine...")
            raise KeyboardInterrupt
        self._stop_requested = True
        self.log("Stop signal received; stopping after current step (press Ctrl+C again to abort immediately)...")

    def _baseline_metrics(self) -> BenchMetrics | None:
        raw = self.db.get_kv("baseline_metrics")
        if isinstance(raw, dict) and "primary_ms" in raw:
            return BenchMetrics.from_dict(raw)
        return None

    def _baseline_summary(self, m: BenchMetrics) -> str:
        extra = ""
        if m.tok_per_round is not None:
            extra = f", {m.tok_per_round:.2f} tok/round"
        return f"{m.metric_name}={m.primary_ms:.3f} ms, {m.tps_median:.2f} tok/s, ttft={m.ttft_median_s:.3f}s{extra}"

    def _append_results_md(
        self,
        attempt_id: int,
        slot: SlotSpec,
        title: str,
        sha: str,
        before: BenchMetrics,
        after: BenchMetrics,
        speedup_pct: float,
    ) -> Path:
        p = self.cfg.paths.results_md
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_text(
                "# DeepPeak Results\n\n"
                "| UTC | Attempt | Slot | Commit | Change | Metric | Before | After | Gain | tok/s |\n"
                "|---|---:|---|---|---|---|---:|---:|---:|---:|\n",
                encoding="utf-8",
            )
        row = (
            f"| {utcnow()} | #{attempt_id} | `{slot.id}` | `{sha[:8]}` | "
            f"{title.replace('|', '/')} | `{after.metric_name}` | "
            f"{before.primary_ms:.3f} ms | {after.primary_ms:.3f} ms | "
            f"**{speedup_pct:+.2f}%** | {before.tps_median:.2f} -> {after.tps_median:.2f} |\n"
        )
        with open(p, "a", encoding="utf-8") as f:
            f.write(row)
        return p

    def ensure_baseline(self, rebuild_if_missing: bool = True) -> BenchMetrics:
        """Ensure work branch is ready, maya-ds4.good exists, engine is running, and golden parity + speed are recorded."""
        head = self.git.ensure_work_branch()
        if not self.cfg.engine_binary.exists():
            if not rebuild_if_missing:
                raise RuntimeError(f"Engine binary missing at {self.cfg.engine_binary}. Run `./deeppeak build` first.")
            self.log("Engine binary missing; building baseline maya-ds4...")
            bres = self.builder.build_targets(("maya-ds4",), stage_candidate=False)
            if not bres.ok:
                raise RuntimeError(f"Baseline build failed: {bres.summary}\n{bres.log_tail[-1500:]}")

        if not self.cfg.good_binary.exists():
            self.engine.backup_good_binary(self.cfg.engine_binary)
        if not self.db.get_kv("last_good_sha"):
            self.db.set_kv("last_good_sha", head)

        if not self.engine.is_running():
            self.live.set_phase("starting_engine", "Starting baseline maya-ds4 (--tp 2)")
            self.log("Starting baseline maya-ds4...")
            health = self.engine.start(tag="baseline", binary_path=self.cfg.engine_binary)
            self._sync_engine_log()
            if not health.ok:
                raise RuntimeError(f"Baseline engine failed to start: {'; '.join(health.reasons)}\n{health.log_tail[-1500:]}")

        if not self.cfg.baseline_parity_path.exists():
            self.live.set_phase("baseline_parity", "Recording golden parity outputs")
            self.log("Recording baseline golden parity outputs (side-effect reference)...")
            pres = self.verifier.run_parity(baseline_path=None)
            if not pres.ok:
                raise RuntimeError(f"Baseline parity sanity failed: {pres.summary()}")
            self.verifier.save_baseline_parity(pres.record)

        base = self._baseline_metrics()
        if base is None:
            self.live.set_phase("baseline_bench", "Measuring baseline decode speed")
            self.log("Measuring baseline speed...")
            base = self.verifier.measure_baseline()
            self.db.set_kv("baseline_metrics", base.to_dict())
            self.db.set_kv("initial_baseline_metrics", base.to_dict())
            self.log(f"Baseline recorded: {self._baseline_summary(base)}")
        else:
            self.log(f"Loaded existing baseline: {self._baseline_summary(base)}")

        return base

    def _pick_next_slot(self, forced_slot: str | None, cursor: int) -> tuple[SlotSpec | None, int]:
        if forced_slot:
            st = self.db.get_slot(forced_slot)
            if st["state"] == "closed":
                return None, cursor
            return get_slot(forced_slot), cursor

        slot_ids = self.cfg.loop.slots
        if not slot_ids:
            return None, cursor

        gpu_halted = bool(self.db.get_kv("gpu_halted", False))
        for offset in range(len(slot_ids)):
            idx = (cursor + offset) % len(slot_ids)
            sid = slot_ids[idx]
            spec = get_slot(sid)
            if gpu_halted and spec.kind == "gpu":
                continue
            st = self.db.get_slot(sid)
            if st["state"] == "open":
                return spec, (idx + 1) % len(slot_ids)
        return None, cursor

    def _rollback_candidate(
        self,
        attempt_id: int,
        slot: SlotSpec,
        cand_sha: str,
        last_good_sha: str,
        stage: str,
        reason: str,
        log_tail: str = "",
        xid: bool = False,
    ) -> str:
        """Stop bad engine, revert commit on forge/auto & push, restore maya-ds4.good, restart healthy engine."""
        self.live.set_phase("reverting", f"Reverting attempt #{attempt_id} ({stage})", detail=reason[:200])
        self.log(f"ROLLBACK attempt #{attempt_id} ({stage}): {reason}", level="warn")
        self.engine.stop()

        if xid and self.cfg.loop.stop_gpu_on_xid and slot.kind == "gpu":
            self.db.set_kv("gpu_halted", True)
            self.db.set_kv("gpu_halted_reason", reason)
            self.log("GPU work halted due to NVIDIA Xid error (clear gpu_halted in forge.db to resume GPU slots).", level="error")

        revert_sha = self.git.revert_and_push(cand_sha, last_good_sha, reason)
        self.log(f"Reverted {cand_sha[:8]} -> {revert_sha[:8]} on {self.cfg.git.work_branch}")

        # Instant rollback using backed-up known-good binary, so local DeepSeek comes back online to fix it
        self.live.set_phase("restarting", f"Restoring known-good maya-ds4 after rollback #{attempt_id}")
        rhealth = self.engine.rollback_and_restart(tag=f"rollback-{attempt_id}")
        self._sync_engine_log()
        if not rhealth.ok:
            raise RuntimeError(
                f"CRITICAL: known-good engine failed to restart after rollback: "
                f"{'; '.join(rhealth.reasons)}\n{rhealth.log_tail[-1500:]}"
            )

        self.db.update_attempt(
            attempt_id,
            status="reverted",
            failed_stage=stage,
            reason=reason[:1000],
            revert_sha=revert_sha,
            finished_at=utcnow(),
        )
        self.db.record_slot_outcome(slot.id, won=False)
        self.db.add_lesson(slot.id, attempt_id, f"reverted:{stage}", reason[:300], log_tail[:3000])
        return revert_sha

    def _run_slot_cycle(self, slot: SlotSpec) -> bool:
        """Run one optimization cycle on slot with up to max_fix_attempts repair turns. Returns True if a win landed."""
        baseline = self._baseline_metrics()
        assert baseline is not None
        last_good_sha = str(self.db.get_kv("last_good_sha") or self.git.head_sha())

        feedback: FailureFeedback | None = None
        parent_attempt_id: int | None = None
        max_tries = 1 + max(0, self.cfg.loop.max_fix_attempts)

        for fix_idx in range(max_tries):
            if self._stop_requested:
                return False

            # Ensure local DeepSeek is healthy before asking it to write/fix code
            if not self.engine.is_running():
                self.live.set_phase("starting_engine", "Restarting healthy maya-ds4 before author turn")
                h = self.engine.start(tag="recover", binary_path=self.cfg.engine_binary)
                self._sync_engine_log()
                if not h.ok:
                    raise RuntimeError(f"Engine down before author turn: {'; '.join(h.reasons)}")

            attempt_id = self.db.create_attempt(
                slot_id=slot.id,
                fix_index=fix_idx,
                parent_attempt_id=parent_attempt_id,
            )
            if parent_attempt_id is None:
                parent_attempt_id = attempt_id

            attempt_dir = self.cfg.attempts_dir / f"attempt-{attempt_id:04d}"
            attempt_dir.mkdir(parents=True, exist_ok=True)

            mode_label = f"fix #{fix_idx}" if fix_idx > 0 else "new kernel"
            self.log(f"--- Attempt #{attempt_id} [{slot.id}] ({mode_label}) ---")
            self.live.set_phase(
                "authoring",
                f"DeepSeek writing {mode_label} for {slot.id}",
                detail=f"Attempt #{attempt_id} — streaming response from local DeepSeek",
                slot_id=slot.id,
                attempt_id=attempt_id,
                fix_index=fix_idx,
                title="",
                hypothesis="",
            )
            self.live.reset_author_stream(f"# Attempt #{attempt_id} [{slot.id}] ({mode_label})")

            # 1. Ask DeepSeek to write or fix the kernel (streaming live chunks to web viewer + periodic terminal updates)
            lessons = self.db.recent_lessons(slot.id, limit=8)
            author_t0 = time.monotonic()
            last_progress_log = author_t0
            chunk_counter = [0]

            def _on_author_chunk(kind: str, text: str) -> None:
                nonlocal last_progress_log
                chunk_counter[0] += 1
                self.live.append_author_chunk(kind, text)
                now = time.monotonic()
                if now - last_progress_log >= 10.0:
                    last_progress_log = now
                    self._raw_log(
                        f"  ... DeepSeek streaming ({kind}): {chunk_counter[0]} chunks ({now - author_t0:.0f}s)"
                    )

            try:
                proposal = self.author.propose(
                    slot=slot,
                    baseline_summary=self._baseline_summary(baseline),
                    lessons=lessons,
                    feedback=feedback,
                    on_chunk=_on_author_chunk,
                )
                self.live.finish_author_stream()
            except Exception as exc:
                self.live.finish_author_stream()
                reason = f"Author proposal/parse failed: {exc}"
                self.log(reason, level="error")
                self.db.update_attempt(
                    attempt_id, status="failed", failed_stage="author", reason=reason[:1000], finished_at=utcnow()
                )
                self.db.record_slot_outcome(slot.id, won=False)
                feedback = FailureFeedback(stage="author", reason=reason, attempt_number=fix_idx + 1)
                continue

            (attempt_dir / "author_raw.txt").write_text(proposal.raw_response, encoding="utf-8")
            if proposal.reasoning:
                (attempt_dir / "author_reasoning.txt").write_text(proposal.reasoning, encoding="utf-8")
            self.db.update_attempt(attempt_id, title=proposal.title, hypothesis=proposal.hypothesis)
            self.live.update(title=proposal.title, hypothesis=proposal.hypothesis)

            if self._stop_requested:
                self.db.update_attempt(
                    attempt_id, status="skipped", reason="Stopped by user before applying edits", finished_at=utcnow()
                )
                return False

            if proposal.skip_slot:
                self.log(f"Author closed slot {slot.id}: {proposal.skip_reason}")
                self.db.set_slot_state(slot.id, "closed")
                self.db.update_attempt(
                    attempt_id,
                    status="skipped",
                    reason=proposal.skip_reason[:1000],
                    finished_at=utcnow(),
                )
                self.db.add_lesson(slot.id, attempt_id, "closed", proposal.skip_reason[:300])
                return False

            # 2. Apply edits strictly to allowlisted files
            try:
                modified_files = self.author.apply_edits(slot, proposal.edits)
            except Exception as exc:
                self.git.restore_working_tree()
                reason = f"Edit application failed: {exc}"
                self.log(reason)
                self.db.update_attempt(
                    attempt_id, status="failed", failed_stage="apply", reason=reason[:1000], finished_at=utcnow()
                )
                self.db.record_slot_outcome(slot.id, won=False)
                self.db.add_lesson(slot.id, attempt_id, "failed:apply", reason[:300])
                feedback = FailureFeedback(stage="apply", reason=reason, attempt_number=fix_idx + 1)
                continue

            diff_text = self.git.working_diff()
            diff_path = attempt_dir / "patch.diff"
            diff_path.write_text(diff_text, encoding="utf-8")
            self.db.update_attempt(attempt_id, diff_path=str(diff_path))

            # 3. Static safety & source ISA check
            if self.cfg.checks.run_static_safety:
                changed = self.git.changed_files()
                sres = check_diff_safety(changed, slot.editable_files, diff_text, slot.kind)
                if not sres.ok:
                    self.git.restore_working_tree()
                    reason = f"Static safety/ISA check failed: {sres.summary()}"
                    self.log(reason)
                    self.db.update_attempt(
                        attempt_id,
                        status="failed",
                        failed_stage="static_check",
                        reason=reason[:1000],
                        finished_at=utcnow(),
                    )
                    self.db.record_slot_outcome(slot.id, won=False)
                    self.db.add_lesson(slot.id, attempt_id, "failed:static_check", reason[:300])
                    feedback = FailureFeedback(
                        stage="static_check",
                        reason=reason,
                        log_tail="\n".join(sres.errors),
                        previous_diff=diff_text,
                        attempt_number=fix_idx + 1,
                    )
                    continue

            # 4. Incremental build into staging binary + objdump ISA check + unit tests (while good engine stays up!)
            self.live.set_phase("building", f"Building candidate: {proposal.title}", detail=", ".join(slot.build_targets))
            self.live.reset_build_log(f"# Attempt #{attempt_id} [{slot.id}]: {proposal.title}")
            self.log(f"Building & pre-checking candidate: {proposal.title}")
            bres = self.builder.build_and_precheck(
                slot,
                on_output=self.live.append_build_log,
                on_stage=lambda st, desc: self.live.set_phase(st, desc, detail=proposal.title),
            )
            (attempt_dir / "build.log").write_text(bres.log_tail, encoding="utf-8")
            if not bres.ok:
                self.git.restore_working_tree()
                if self.cfg.good_binary.exists():
                    self.engine.restore_good_binary()
                self.log(f"Pre-restart gate failed ({bres.stage}): {bres.summary}", level="warn")
                self.db.update_attempt(
                    attempt_id,
                    status="failed",
                    failed_stage=bres.stage,
                    reason=bres.summary[:1000],
                    finished_at=utcnow(),
                )
                self.db.record_slot_outcome(slot.id, won=False)
                self.db.add_lesson(slot.id, attempt_id, f"failed:{bres.stage}", bres.summary[:300], bres.log_tail)
                feedback = FailureFeedback(
                    stage=bres.stage,
                    reason=bres.summary,
                    log_tail=bres.log_tail,
                    previous_diff=diff_text,
                    attempt_number=fix_idx + 1,
                )
                continue

            # 5. Commit & push candidate to forge/auto
            self.live.set_phase("pushing", f"Committing & pushing candidate to {self.cfg.git.work_branch}", detail=proposal.title)
            commit_msg = (
                f"forge({slot.id}): {proposal.title}\n\n"
                f"Attempt: #{attempt_id} (fix_index={fix_idx})\n"
                f"Hypothesis: {proposal.hypothesis}"
            )
            cand_sha = self.git.commit_and_push_candidate(modified_files, commit_msg)
            self.db.update_attempt(attempt_id, commit_sha=cand_sha)
            self.log(f"Committed & pushed candidate {cand_sha[:8]} to {self.cfg.git.work_branch}")

            # 6. Restart maya-ds4 with the newly built candidate binary
            assert bres.candidate_binary is not None
            self.live.set_phase("restarting", f"Restarting maya-ds4 with {cand_sha[:8]}", detail=proposal.title)
            self.log(f"Restarting maya-ds4 with candidate binary ({cand_sha[:8]})...")
            health = self.engine.restart_with(tag=f"attempt-{attempt_id}-{cand_sha[:8]}", candidate_binary=bres.candidate_binary)
            self._sync_engine_log()
            if not health.ok:
                reason = "; ".join(health.reasons)
                self._rollback_candidate(
                    attempt_id, slot, cand_sha, last_good_sha, "restart", reason, health.log_tail, health.xid_detected
                )
                feedback = FailureFeedback(
                    stage="restart",
                    reason=reason,
                    log_tail=health.log_tail,
                    previous_diff=diff_text,
                    attempt_number=fix_idx + 1,
                )
                continue

            # 7. Side-effect checks: greedy parity, sanity, logs, Xid, RAM
            self.live.set_phase("parity", f"Checking greedy parity & side effects ({cand_sha[:8]})", detail=proposal.title)
            self.log("Running side-effect & greedy parity verification...")
            log_mark = self.engine.log_size()
            pres = self.verifier.run_parity(
                baseline_path=self.cfg.baseline_parity_path,
                parity_mode=slot.parity_mode,
            )
            post_parity_health = self.engine.check_health(log_offset=log_mark)
            if not pres.ok or not post_parity_health.ok:
                reasons = list(pres.failures) + list(post_parity_health.reasons)
                reason = "; ".join(reasons)
                self.db.update_attempt(attempt_id, parity_ok=0)
                self._rollback_candidate(
                    attempt_id,
                    slot,
                    cand_sha,
                    last_good_sha,
                    "side_effects",
                    reason,
                    post_parity_health.log_tail,
                    post_parity_health.xid_detected,
                )
                feedback = FailureFeedback(
                    stage="side_effects",
                    reason=reason,
                    log_tail=post_parity_health.log_tail,
                    previous_diff=diff_text,
                    attempt_number=fix_idx + 1,
                )
                continue

            self.db.update_attempt(attempt_id, parity_ok=1)
            self.live.set_phase("benchmarking", f"Benchmarking decode speed ({cand_sha[:8]})", detail=proposal.title)
            self.log("Side-effect & parity checks PASSED. Measuring speed...")

            # 8. Speed check (with confirmation pass if faster)
            log_mark = self.engine.log_size()
            try:
                verdict = self.verifier.evaluate_speed(baseline)
            except Exception as exc:
                reason = f"Benchmark error: {exc}"
                post_h = self.engine.check_health(log_offset=log_mark)
                self._rollback_candidate(
                    attempt_id,
                    slot,
                    cand_sha,
                    last_good_sha,
                    "bench",
                    reason,
                    post_h.log_tail,
                    post_h.xid_detected,
                )
                feedback = FailureFeedback(
                    stage="bench",
                    reason=reason,
                    log_tail=post_h.log_tail,
                    previous_diff=diff_text,
                    attempt_number=fix_idx + 1,
                )
                continue

            post_bench_health = self.engine.check_health(log_offset=log_mark)
            if not post_bench_health.ok:
                reason = "; ".join(post_bench_health.reasons)
                self._rollback_candidate(
                    attempt_id,
                    slot,
                    cand_sha,
                    last_good_sha,
                    "post_bench_health",
                    reason,
                    post_bench_health.log_tail,
                    post_bench_health.xid_detected,
                )
                feedback = FailureFeedback(
                    stage="post_bench_health",
                    reason=reason,
                    log_tail=post_bench_health.log_tail,
                    previous_diff=diff_text,
                    attempt_number=fix_idx + 1,
                )
                continue

            self.db.update_attempt(
                attempt_id,
                metric_name=verdict.metrics.metric_name,
                primary_ms_before=baseline.primary_ms,
                primary_ms_after=verdict.metrics.primary_ms,
                speedup_pct=verdict.speedup_pct,
                tps_before=baseline.tps_median,
                tps_after=verdict.metrics.tps_median,
            )

            if not verdict.faster:
                self._rollback_candidate(
                    attempt_id,
                    slot,
                    cand_sha,
                    last_good_sha,
                    "speed",
                    verdict.reason,
                    post_bench_health.log_tail,
                )
                feedback = FailureFeedback(
                    stage="speed",
                    reason=verdict.reason,
                    previous_diff=diff_text,
                    attempt_number=fix_idx + 1,
                )
                continue

            # 9. WINNER! Faster and zero bad side effects -> keep, update baseline, promote to main, next loop!
            self.live.set_phase("promoting", f"Promoting win #{attempt_id} ({verdict.speedup_pct:+.2f}%) to {self.cfg.git.main_branch}", detail=proposal.title)
            self.log(f"WIN attempt #{attempt_id}: {verdict.reason}", level="win")
            self.engine.backup_good_binary(self.cfg.engine_binary)

            results_path = self._append_results_md(
                attempt_id=attempt_id,
                slot=slot,
                title=proposal.title,
                sha=cand_sha,
                before=baseline,
                after=verdict.metrics,
                speedup_pct=verdict.speedup_pct,
            )
            rel_results = str(results_path.relative_to(self.cfg.repo_root))
            final_sha = self.git.commit_file_on_work_branch(
                rel_results,
                f"results({slot.id}): +{verdict.speedup_pct:.2f}% ({verdict.metrics.primary_ms:.3f} ms) [skip ci]",
            )

            promoted_sha = self.git.promote_to_main(
                final_sha,
                f"{slot.id}: {proposal.title} ({verdict.speedup_pct:+.2f}%)",
            )
            self.log(f"Promoted verified win to {self.cfg.git.main_branch} ({promoted_sha[:8]})")

            self.db.set_kv("last_good_sha", final_sha)
            self.db.set_kv("baseline_metrics", verdict.metrics.to_dict())
            self.db.update_attempt(
                attempt_id,
                status="promoted",
                promoted_sha=promoted_sha,
                finished_at=utcnow(),
            )
            self.db.record_slot_outcome(slot.id, won=True)
            self.db.add_lesson(
                slot.id,
                attempt_id,
                "won",
                f"{proposal.title}: {verdict.reason}",
                proposal.hypothesis,
            )
            return True

        self.log(f"Exhausted {max_tries} attempt(s) on slot {slot.id}; moving on to next loop.")
        return False

    def run(self, forced_slot: str | None = None, max_loops: int | None = None) -> int:
        """Run the continuous autonomous loop. Returns number of promoted wins."""
        limit = self.cfg.loop.max_iterations if max_loops is None else max_loops

        # Install clean Ctrl+C / SIGTERM handlers when running in main thread
        try:
            signal.signal(signal.SIGINT, self.request_stop)
            signal.signal(signal.SIGTERM, self.request_stop)
        except ValueError:
            pass

        self.live.start_session()
        wins = 0
        cursor = 0
        loop_idx = 0

        try:
            self.ensure_baseline()
            while not self._stop_requested:
                if limit > 0 and loop_idx >= limit:
                    self.log(f"Reached max_loops={limit}; stopping cleanly.")
                    break
                slot, cursor = self._pick_next_slot(forced_slot, cursor)
                if slot is None:
                    self.log("No open slots remaining; stopping cleanly.")
                    break
                loop_idx += 1
                self.live.update(loop_index=loop_idx, wins_session=wins, slot_id=slot.id)
                self.log(f"=== Loop #{loop_idx} (slot={slot.id}, wins_so_far={wins}) ===")
                if self._run_slot_cycle(slot):
                    wins += 1
                    self.live.update(wins_session=wins)
                if not self._stop_requested and self.cfg.loop.cooldown_s > 0:
                    self.live.set_phase("cooldown", f"Cooling down ({self.cfg.loop.cooldown_s:.0f}s) before next loop")
                    time.sleep(self.cfg.loop.cooldown_s)
        finally:
            self.log(f"Campaign finished: {loop_idx} loop(s), {wins} promoted win(s).")
            self.live.end_session(f"Finished: {loop_idx} loop(s), {wins} win(s)")
        return wins
