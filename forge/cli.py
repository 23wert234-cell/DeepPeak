"""Command-line interface for DeepPeak Forge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .builder import Builder
from .config import load_config
from .db import ForgeDB
from .engine_mgr import EngineManager
from .loop import ForgeLoop
from .probe import write_probe
from .slots import SLOTS
from .web import WebViewerServer


def _cmd_probe(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out = write_probe(cfg.repo_root)
    print(f"Wrote hardware probe to {out}")
    print(out.read_text(encoding="utf-8"))
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    builder = Builder(cfg)
    targets = tuple(args.targets) if args.targets else ("maya-ds4", "ds4_lane_bench", "ds4_iq512_rows_test", "ds4_iq2_rows_test", "native_rows_exact_test")
    res = builder.build_targets(targets, stage_candidate=False)
    print(res.summary)
    if not res.ok:
        print(res.log_tail[-3000:], file=sys.stderr)
        return 1
    return 0


def _cmd_baseline(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    loop = ForgeLoop(cfg)
    try:
        if args.reset:
            if cfg.baseline_parity_path.exists():
                cfg.baseline_parity_path.unlink()
            loop.db.conn.execute("DELETE FROM kv WHERE key = 'baseline_metrics'")
            loop.db.conn.commit()
        base = loop.ensure_baseline(rebuild_if_missing=not args.no_build)
        print("Baseline ready:", json.dumps(base.to_dict(), indent=2))
        return 0
    finally:
        if not args.keep_running:
            loop.engine.stop()
        loop.db.close()


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.no_push:
        cfg.git.push_attempts = False
        cfg.git.push_reverts = False
        cfg.git.promote_to_main = False
    if args.author_url:
        cfg.author.base_url = args.author_url
    if args.author_model:
        cfg.author.model = args.author_model
    if args.author_key:
        cfg.author.api_key = args.author_key
    if args.max_fixes is not None:
        cfg.loop.max_fix_attempts = args.max_fixes
    if args.no_web:
        cfg.web.enabled = False
    if args.web_host:
        cfg.web.host = args.web_host
    if args.web_port is not None:
        cfg.web.port = args.web_port

    web: WebViewerServer | None = None
    if cfg.web.enabled:
        web = WebViewerServer(cfg, host=cfg.web.host, port=cfg.web.port)
        try:
            url = web.start()
            print(f"[deeppeak] Web Viewer live at {url} (bound {cfg.web.host}:{web.bound_port})", flush=True)
        except OSError as exc:
            print(f"[deeppeak] Web Viewer skipped ({exc}; port {cfg.web.port} may already be running `./deeppeak ui`)", flush=True)
            web = None

    loop = ForgeLoop(cfg)
    try:
        wins = loop.run(forced_slot=args.slot, max_loops=args.max_loops)
        print(f"Done. Promoted wins: {wins}")
        return 0
    except KeyboardInterrupt:
        print("Aborted by user; shutting down engine cleanly.")
        return 130
    finally:
        if web is not None:
            web.stop()
        if not args.keep_running:
            loop.engine.stop()
        loop.db.close()


def _cmd_ui(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    host = args.host or cfg.web.host
    port = args.port if args.port is not None else cfg.web.port
    web = WebViewerServer(cfg, host=host, port=port)
    web.serve_forever()
    return 0


def _cmd_rollback(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    mgr = EngineManager(cfg)
    health = mgr.rollback_and_restart(tag="manual-rollback")
    if not health.ok:
        print(f"Rollback failed: {'; '.join(health.reasons)}", file=sys.stderr)
        print(health.log_tail[-2000:], file=sys.stderr)
        return 1
    print(f"Restored {cfg.good_binary} -> {cfg.engine_binary} and started engine on {cfg.engine.base_url}")
    if not args.keep_running:
        mgr.stop()
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if not cfg.db_path.exists():
        print(f"No Forge database yet at {cfg.db_path}. Run `./deeppeak baseline` or `./deeppeak run`.")
        return 0
    db = ForgeDB(cfg.db_path)
    try:
        base = db.get_kv("baseline_metrics")
        init_base = db.get_kv("initial_baseline_metrics")
        last_good = db.get_kv("last_good_sha")
        gpu_halted = db.get_kv("gpu_halted", False)
        counts = db.summary_counts()
        print(f"Repo:          {cfg.repo_root}")
        print(f"Work branch:   {cfg.git.work_branch} (promote -> {cfg.git.main_branch})")
        print(f"Last good SHA: {last_good or '-'}")
        if init_base:
            print(
                f"Initial base:  {init_base['metric_name']}={init_base['primary_ms']} ms, "
                f"{init_base['tps_median']} tok/s"
            )
        if base:
            print(
                f"Current best:  {base['metric_name']}={base['primary_ms']} ms, "
                f"{base['tps_median']} tok/s"
            )
        print(f"Attempt stats: {counts}")
        if gpu_halted:
            print(f"GPU halted:    YES ({db.get_kv('gpu_halted_reason', '')})")
        print("\nRecent attempts:")
        for row in db.recent_attempts(limit=args.limit):
            sp = f"{row['speedup_pct']:+.2f}%" if row["speedup_pct"] is not None else "-"
            print(
                f"  #{row['id']:3d} [{row['status']:8s}] {row['slot_id']:18s} "
                f"fix={row['fix_index']} gain={sp:7s} {row['title'][:45]} "
                f"{('(' + row['failed_stage'] + ': ' + row['reason'][:60] + ')') if row['failed_stage'] else ''}"
            )
        return 0
    finally:
        db.close()


def _cmd_slots(_args: argparse.Namespace) -> int:
    for sid, spec in sorted(SLOTS.items(), key=lambda kv: kv[1].priority):
        print(f"{spec.priority}. {sid:20s} [{spec.kind}] {spec.title}")
        print(f"   editable: {', '.join(spec.editable_files)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="deeppeak", description="DeepPeak autonomous self-improving kernel loop")
    ap.add_argument("--config", type=Path, default=None, help="Path to deeppeak.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Probe hardware and write data/hw/<date>.json")
    p_probe.set_defaults(func=_cmd_probe)

    p_build = sub.add_parser("build", help="Build maya-ds4 and CPU test targets")
    p_build.add_argument("targets", nargs="*", help="Optional CMake targets to build")
    p_build.set_defaults(func=_cmd_build)

    p_base = sub.add_parser("baseline", help="Start maya-ds4 (--tp 2), record golden parity and baseline speed")
    p_base.add_argument("--reset", action="store_true", help="Re-record golden parity and baseline speed")
    p_base.add_argument("--no-build", action="store_true", help="Fail instead of building if binary is missing")
    p_base.add_argument("--keep-running", action="store_true", help="Leave engine running after recording baseline")
    p_base.set_defaults(func=_cmd_baseline)

    p_run = sub.add_parser("run", help="Run the autonomous write -> build -> push -> restart -> verify loop")
    p_run.add_argument("--slot", default=None, help="Restrict loop to a single slot id")
    p_run.add_argument("--max-loops", type=int, default=None, help="Max outer iterations (0 = infinite)")
    p_run.add_argument("--max-fixes", type=int, default=None, help="Override max fix attempts per failure")
    p_run.add_argument("--no-push", action="store_true", help="Disable git push and main promotion (local dry run)")
    p_run.add_argument("--author-url", default=None, help="Override OpenAI-compatible author base URL")
    p_run.add_argument("--author-model", default=None, help="Override author model name")
    p_run.add_argument("--author-key", default=None, help="Override author API key")
    p_run.add_argument("--keep-running", action="store_true", help="Leave maya-ds4 running when the loop exits")
    p_run.add_argument("--web-host", default=None, help="Bind host for built-in web viewer (default from deeppeak.toml)")
    p_run.add_argument("--web-port", type=int, default=None, help="Bind port for built-in web viewer (default 8090)")
    p_run.add_argument("--no-web", action="store_true", help="Disable the built-in live web viewer")
    p_run.set_defaults(func=_cmd_run)

    p_ui = sub.add_parser("ui", help="Run the standalone live web viewer dashboard")
    p_ui.add_argument("--host", default=None, help="Bind host (default 0.0.0.0)")
    p_ui.add_argument("--port", type=int, default=None, help="Bind port (default 8090)")
    p_ui.set_defaults(func=_cmd_ui)

    p_rb = sub.add_parser("rollback", help="Restore .deeppeak/maya-ds4.good and restart engine")
    p_rb.add_argument("--keep-running", action="store_true", help="Leave restored engine running")
    p_rb.set_defaults(func=_cmd_rollback)

    p_st = sub.add_parser("status", help="Show current baseline, best speed, and recent attempts")
    p_st.add_argument("--limit", type=int, default=15)
    p_st.set_defaults(func=_cmd_status)

    p_sl = sub.add_parser("slots", help="List available optimization slots")
    p_sl.set_defaults(func=_cmd_slots)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
