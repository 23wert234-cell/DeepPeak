"""Incremental builder, ISA checker, and pre-restart unit-test runner for DeepPeak Forge."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Callable

from .config import DeepPeakConfig
from .isa_check import CheckResult, check_build_objects_isa
from .slots import SlotSpec


@dataclass
class BuildResult:
    ok: bool
    stage: str  # "ok", "build", "isa", "unit_test"
    summary: str
    log_tail: str = ""
    duration_s: float = 0.0
    candidate_binary: Path | None = None
    isa_result: CheckResult | None = None
    test_outputs: dict[str, str] = field(default_factory=dict)


class Builder:
    def __init__(self, cfg: DeepPeakConfig) -> None:
        self.cfg = cfg

    def _build_command(self, targets: tuple[str, ...]) -> list[str]:
        if self.cfg.build.build_cmd_override:
            return [*self.cfg.build.build_cmd_override, *targets]
        script = self.cfg.repo_root / "scripts" / "build_deeppeak.sh"
        cmd = [str(script), "--mode", self.cfg.build.mode, "--build-dir", str(self.cfg.build.build_dir)]
        if self.cfg.build.jobs > 0:
            cmd.extend(["--jobs", str(self.cfg.build.jobs)])
        if targets:
            cmd.append("--")
            cmd.extend(targets)
        return cmd

    def _run_streaming(
        self,
        cmd: list[str],
        cwd: Path,
        env: dict[str, str],
        timeout_s: int,
        on_output: Callable[[str], None] | None = None,
    ) -> tuple[int, str, bool]:
        """Run a subprocess, streaming output chunks to on_output while enforcing timeout_s."""
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        chunks: list[str] = []
        timed_out = False

        def _kill_on_timeout() -> None:
            nonlocal timed_out
            timed_out = True
            try:
                proc.kill()
            except OSError:
                pass

        timer = threading.Timer(timeout_s, _kill_on_timeout)
        timer.daemon = True
        timer.start()
        try:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    chunks.append(line)
                    if on_output:
                        on_output(line)
            finally:
                proc.stdout.close()
            proc.wait()
        finally:
            timer.cancel()
        return int(proc.returncode or 0), "".join(chunks), timed_out

    def build_targets(
        self,
        targets: tuple[str, ...],
        stage_candidate: bool = True,
        on_output: Callable[[str], None] | None = None,
    ) -> BuildResult:
        t0 = time.monotonic()
        cmd = self._build_command(targets)
        env = os.environ.copy()
        if str(self.cfg.build.toolchain_bin):
            env["DEEPPEAK_TOOLCHAIN_BIN"] = str(self.cfg.build.toolchain_bin)
        if str(self.cfg.build.llama_cpp_dir):
            env["DEEPPEAK_LLAMA_CPP_DIR"] = str(self.cfg.build.llama_cpp_dir)
        env["DEEPPEAK_DOCKER_IMAGE"] = self.cfg.build.docker_image
        env["DEEPPEAK_CUDA_ARCH"] = self.cfg.build.cuda_arch
        env["DEEPPEAK_CXX"] = self.cfg.build.cxx
        env["DEEPPEAK_CPU_FLAGS"] = " ".join(self.cfg.build.cpu_flags)

        rc, output, timed_out = self._run_streaming(
            cmd, self.cfg.repo_root, env, self.cfg.build.build_timeout_s, on_output=on_output
        )
        dur = time.monotonic() - t0
        tail = output[-6000:]
        if timed_out:
            return BuildResult(
                ok=False,
                stage="build",
                summary=f"Build timed out after {self.cfg.build.build_timeout_s}s",
                log_tail=tail,
                duration_s=dur,
            )

        if rc != 0:
            return BuildResult(
                ok=False,
                stage="build",
                summary=f"Build failed (exit {rc})",
                log_tail=tail,
                duration_s=dur,
            )

        built_bin = self.cfg.engine_binary
        if not built_bin.exists():
            return BuildResult(
                ok=False,
                stage="build",
                summary=f"Build succeeded but binary not found at {built_bin}",
                log_tail=tail,
                duration_s=dur,
            )

        cand_path: Path | None = built_bin
        if stage_candidate:
            cand_path = self.cfg.candidate_binary
            cand_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built_bin, cand_path)

        return BuildResult(
            ok=True,
            stage="ok",
            summary=f"Built {', '.join(targets)} in {dur:.1f}s",
            log_tail=tail,
            duration_s=dur,
            candidate_binary=cand_path,
        )

    def build_and_precheck(
        self,
        slot: SlotSpec,
        on_output: Callable[[str], None] | None = None,
        on_stage: Callable[[str, str], None] | None = None,
    ) -> BuildResult:
        """Compile slot targets into staging binary, run ISA check, and run standalone unit tests."""
        if on_stage:
            on_stage("building", f"Compiling {', '.join(slot.build_targets)}")
        res = self.build_targets(slot.build_targets, stage_candidate=True, on_output=on_output)
        if not res.ok:
            return res

        # 1. Static ISA check on compiled CPU objects
        if self.cfg.checks.run_isa_check and slot.kind == "cpu" and slot.isa_check_globs:
            if on_stage:
                on_stage("isa_check", "Scanning compiled objects for unsupported Skylake-SP instructions")
            if on_output:
                on_output("\n=== Skylake-SP ISA object scan ===\n")
            isa_res = check_build_objects_isa(self.cfg.build.build_dir, slot.isa_check_globs)
            res.isa_result = isa_res
            if on_output:
                on_output(isa_res.summary() + "\n")
            if not isa_res.ok:
                return BuildResult(
                    ok=False,
                    stage="isa",
                    summary=f"Skylake-SP ISA check failed: {isa_res.summary()}",
                    log_tail="\n".join(isa_res.errors),
                    duration_s=res.duration_s,
                    isa_result=isa_res,
                )

        # 2. Standalone bit-exact unit tests BEFORE pushing/restarting live engine
        if self.cfg.checks.run_unit_tests and slot.unit_tests:
            test_outputs: dict[str, str] = {}
            for spec in slot.unit_tests:
                if on_stage:
                    on_stage("unit_tests", f"Running bit-exact test: {spec.name}")
                if on_output:
                    on_output(f"\n=== Unit test: {spec.name} ===\n")
                test_bin = self.cfg.build.build_dir / spec.binary
                if not test_bin.exists():
                    return BuildResult(
                        ok=False,
                        stage="unit_test",
                        summary=f"Unit test binary missing: {test_bin}",
                        duration_s=res.duration_s,
                        isa_result=res.isa_result,
                    )
                env = os.environ.copy()
                for k, v in spec.env:
                    env[k] = v
                rc, raw_out, timed_out = self._run_streaming(
                    [str(test_bin), *spec.args],
                    self.cfg.build.build_dir,
                    env,
                    self.cfg.checks.unit_test_timeout_s,
                    on_output=on_output,
                )
                out = raw_out[-4000:]
                test_outputs[spec.name] = out
                if timed_out:
                    return BuildResult(
                        ok=False,
                        stage="unit_test",
                        summary=f"Unit test '{spec.name}' timed out after {self.cfg.checks.unit_test_timeout_s}s",
                        log_tail=out,
                        duration_s=res.duration_s,
                        isa_result=res.isa_result,
                        test_outputs=test_outputs,
                    )
                if rc != 0:
                    return BuildResult(
                        ok=False,
                        stage="unit_test",
                        summary=f"Unit test '{spec.name}' failed (exit {rc})",
                        log_tail=out,
                        duration_s=res.duration_s,
                        isa_result=res.isa_result,
                        test_outputs=test_outputs,
                    )
            res.test_outputs = test_outputs

        return res
