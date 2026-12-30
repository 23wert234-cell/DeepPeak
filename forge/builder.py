"""Incremental builder, ISA checker, and pre-restart unit-test runner for DeepPeak Forge."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
import time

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

    def build_targets(self, targets: tuple[str, ...], stage_candidate: bool = True) -> BuildResult:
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

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.cfg.repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=self.cfg.build.build_timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            tail = (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else ""
            return BuildResult(
                ok=False,
                stage="build",
                summary=f"Build timed out after {self.cfg.build.build_timeout_s}s",
                log_tail=tail,
                duration_s=time.monotonic() - t0,
            )

        dur = time.monotonic() - t0
        tail = (proc.stdout or "")[-6000:]
        if proc.returncode != 0:
            return BuildResult(
                ok=False,
                stage="build",
                summary=f"Build failed (exit {proc.returncode})",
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

    def build_and_precheck(self, slot: SlotSpec) -> BuildResult:
        """Compile slot targets into staging binary, run ISA check, and run standalone unit tests."""
        res = self.build_targets(slot.build_targets, stage_candidate=True)
        if not res.ok:
            return res

        # 1. Static ISA check on compiled CPU objects
        if self.cfg.checks.run_isa_check and slot.kind == "cpu" and slot.isa_check_globs:
            isa_res = check_build_objects_isa(self.cfg.build.build_dir, slot.isa_check_globs)
            res.isa_result = isa_res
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
                try:
                    tproc = subprocess.run(
                        [str(test_bin), *spec.args],
                        cwd=str(self.cfg.build.build_dir),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        errors="replace",
                        timeout=self.cfg.checks.unit_test_timeout_s,
                    )
                except subprocess.TimeoutExpired as exc:
                    out = (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else ""
                    return BuildResult(
                        ok=False,
                        stage="unit_test",
                        summary=f"Unit test '{spec.name}' timed out after {self.cfg.checks.unit_test_timeout_s}s",
                        log_tail=out,
                        duration_s=res.duration_s,
                        isa_result=res.isa_result,
                        test_outputs=test_outputs,
                    )

                out = (tproc.stdout or "")[-4000:]
                test_outputs[spec.name] = out
                if tproc.returncode != 0:
                    return BuildResult(
                        ok=False,
                        stage="unit_test",
                        summary=f"Unit test '{spec.name}' failed (exit {tproc.returncode})",
                        log_tail=out,
                        duration_s=res.duration_s,
                        isa_result=res.isa_result,
                        test_outputs=test_outputs,
                    )
            res.test_outputs = test_outputs

        return res
