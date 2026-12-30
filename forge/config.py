"""Configuration loader for DeepPeak (deeppeak.toml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib
from typing import Any


def _expand(p: str, root: Path) -> Path:
    if not p:
        return Path("")
    expanded = Path(p).expanduser()
    if not expanded.is_absolute():
        return (root / expanded).resolve()
    return expanded.resolve()


@dataclass
class ModelConfig:
    name: str = "DeepSeek-V4.1-Flash-1214"
    quant: str = "Maya-M"
    pack_dir: Path = Path("")
    ablate_path: Path = Path("")
    ablate_default: str = "off"


@dataclass
class EngineConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    gpus: list[int] = field(default_factory=lambda: [0, 1])
    tensor_parallel: int = 2
    cpu_threads: int = 36
    max_context: int = 262144
    parallel: int = 1
    dspark: str = "on"
    layer_split: str = "auto"
    reserve_mib: int = 1024
    python: str = ""
    server_cmd_override: list[str] = field(default_factory=list)
    startup_timeout_s: int = 420
    shutdown_timeout_s: int = 30
    health_poll_s: float = 2.0
    min_free_ram_gib: int = 16
    env: dict[str, str] = field(default_factory=dict)

    @property
    def base_url(self) -> str:
        h = "127.0.0.1" if self.host in ("0.0.0.0", "", "::") else self.host
        return f"http://{h}:{self.port}"


@dataclass
class BuildConfig:
    mode: str = "auto"
    build_dir: Path = Path("build")
    toolchain_bin: Path = Path("")
    llama_cpp_dir: Path = Path("")
    docker_image: str = "nvidia/cuda:12.9.1-devel-ubuntu24.04"
    cuda_arch: str = "70"
    cxx: str = "g++-13"
    cpu_flags: list[str] = field(
        default_factory=lambda: ["-march=skylake-avx512", "-mprefer-vector-width=256"]
    )
    jobs: int = 0
    build_timeout_s: int = 1200
    build_cmd_override: list[str] = field(default_factory=list)


@dataclass
class GitConfig:
    remote: str = "origin"
    work_branch: str = "forge/auto"
    main_branch: str = "main"
    push_attempts: bool = True
    push_reverts: bool = True
    promote_to_main: bool = True


@dataclass
class AuthorConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = ""
    model: str = "DeepSeek-V4.1-Flash-1214"
    temperature: float = 0.25
    fix_temperature: float = 0.15
    max_tokens: int = 8192
    timeout_s: int = 600
    reasoning_effort: str = "medium"


@dataclass
class LoopConfig:
    max_iterations: int = 0
    max_fix_attempts: int = 4
    cooldown_s: float = 2.0
    stop_gpu_on_xid: bool = True
    slots: list[str] = field(
        default_factory=lambda: [
            "cpu.iq2_xxs.one",
            "cpu.iq3_xxs.rows",
            "cpu.q8k.quant",
            "cpu.iq2_xxs.multi",
            "gpu.iq.v100",
            "gpu.kernels.v100",
        ]
    )


@dataclass
class ChecksConfig:
    run_static_safety: bool = True
    run_isa_check: bool = True
    run_unit_tests: bool = True
    unit_test_timeout_s: int = 180
    check_dmesg_xid: bool = True
    fail_on_fallback_log: bool = True
    parity_mode: str = "exact"
    max_dlogprob: float = 0.05
    max_mean_tv: float = 0.005
    min_common_prefix_ratio: float = 1.0
    max_repetition_ratio: float = 0.35


@dataclass
class BenchConfig:
    warmup_requests: int = 1
    rounds: int = 2
    confirm_rounds: int = 2
    min_speedup_pct: float = 1.0
    max_ttft_regression_pct: float = 15.0
    max_tps_regression_pct: float = 2.0
    request_timeout_s: int = 600
    max_tokens_code: int = 320
    max_tokens_reasoning: int = 256


@dataclass
class PathsConfig:
    state_dir: Path = Path(".deeppeak")
    results_md: Path = Path("docs/RESULTS.md")


@dataclass
class WebConfig:
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8090


@dataclass
class DeepPeakConfig:
    repo_root: Path
    config_path: Path
    model: ModelConfig = field(default_factory=ModelConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    build: BuildConfig = field(default_factory=BuildConfig)
    git: GitConfig = field(default_factory=GitConfig)
    author: AuthorConfig = field(default_factory=AuthorConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    checks: ChecksConfig = field(default_factory=ChecksConfig)
    bench: BenchConfig = field(default_factory=BenchConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    web: WebConfig = field(default_factory=WebConfig)

    @property
    def engine_binary(self) -> Path:
        return self.build.build_dir / "maya-ds4"

    @property
    def good_binary(self) -> Path:
        return self.paths.state_dir / "maya-ds4.good"

    @property
    def candidate_binary(self) -> Path:
        return self.paths.state_dir / "staging" / "maya-ds4.cand"

    @property
    def db_path(self) -> Path:
        return self.paths.state_dir / "forge.db"

    @property
    def baseline_parity_path(self) -> Path:
        return self.paths.state_dir / "baseline_parity.json"

    @property
    def logs_dir(self) -> Path:
        return self.paths.state_dir / "logs"

    @property
    def attempts_dir(self) -> Path:
        return self.paths.state_dir / "attempts"


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    val = raw.get(name)
    return dict(val) if isinstance(val, dict) else {}


def load_config(config_path: str | Path | None = None, repo_root: str | Path | None = None) -> DeepPeakConfig:
    if repo_root is None:
        root = Path(config_path).resolve().parent if config_path else Path(__file__).resolve().parent.parent
    else:
        root = Path(repo_root).resolve()

    cfg_path = Path(config_path).resolve() if config_path else (root / "deeppeak.toml")
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))

    m = _section(raw, "model")
    e = _section(raw, "engine")
    b = _section(raw, "build")
    g = _section(raw, "git")
    a = _section(raw, "author")
    lo = _section(raw, "loop")
    c = _section(raw, "checks")
    be = _section(raw, "bench")
    p = _section(raw, "paths")
    w = _section(raw, "web")

    env_raw = e.pop("env", {})
    env_dict = {str(k): str(v) for k, v in env_raw.items()} if isinstance(env_raw, dict) else {}

    cfg = DeepPeakConfig(
        repo_root=root,
        config_path=cfg_path,
        model=ModelConfig(
            name=str(m.get("name", ModelConfig.name)),
            quant=str(m.get("quant", ModelConfig.quant)),
            pack_dir=_expand(str(m.get("pack_dir", "")), root),
            ablate_path=_expand(str(m.get("ablate_path", "")), root) if m.get("ablate_path") else Path(""),
            ablate_default=str(m.get("ablate_default", "off")),
        ),
        engine=EngineConfig(
            host=str(e.get("host", "127.0.0.1")),
            port=int(e.get("port", 8080)),
            gpus=[int(x) for x in e.get("gpus", [0, 1])],
            tensor_parallel=int(e.get("tensor_parallel", 2)),
            cpu_threads=int(e.get("cpu_threads", 36)),
            max_context=int(e.get("max_context", 262144)),
            parallel=int(e.get("parallel", 1)),
            dspark=str(e.get("dspark", "on")),
            layer_split=str(e.get("layer_split", "auto")),
            reserve_mib=int(e.get("reserve_mib", 1024)),
            python=str(e.get("python", "")),
            server_cmd_override=[str(x) for x in e.get("server_cmd_override", [])],
            startup_timeout_s=int(e.get("startup_timeout_s", 420)),
            shutdown_timeout_s=int(e.get("shutdown_timeout_s", 30)),
            health_poll_s=float(e.get("health_poll_s", 2.0)),
            min_free_ram_gib=int(e.get("min_free_ram_gib", 16)),
            env=env_dict,
        ),
        build=BuildConfig(
            mode=str(b.get("mode", "auto")),
            build_dir=_expand(str(b.get("build_dir", "build")), root),
            toolchain_bin=_expand(str(b.get("toolchain_bin", "")), root) if b.get("toolchain_bin") else Path(""),
            llama_cpp_dir=_expand(str(b.get("llama_cpp_dir", "")), root) if b.get("llama_cpp_dir") else Path(""),
            docker_image=str(b.get("docker_image", "nvidia/cuda:12.9.1-devel-ubuntu24.04")),
            cuda_arch=str(b.get("cuda_arch", "70")),
            cxx=str(b.get("cxx", "g++-13")),
            cpu_flags=[str(x) for x in b.get("cpu_flags", ["-march=skylake-avx512", "-mprefer-vector-width=256"])],
            jobs=int(b.get("jobs", 0)),
            build_timeout_s=int(b.get("build_timeout_s", 1200)),
            build_cmd_override=[str(x) for x in b.get("build_cmd_override", [])],
        ),
        git=GitConfig(
            remote=str(g.get("remote", "origin")),
            work_branch=str(g.get("work_branch", "forge/auto")),
            main_branch=str(g.get("main_branch", "main")),
            push_attempts=bool(g.get("push_attempts", True)),
            push_reverts=bool(g.get("push_reverts", True)),
            promote_to_main=bool(g.get("promote_to_main", True)),
        ),
        author=AuthorConfig(
            base_url=str(a.get("base_url", "http://127.0.0.1:8080/v1")),
            api_key=str(a.get("api_key", "")),
            model=str(a.get("model", "DeepSeek-V4.1-Flash-1214")),
            temperature=float(a.get("temperature", 0.25)),
            fix_temperature=float(a.get("fix_temperature", 0.15)),
            max_tokens=int(a.get("max_tokens", 8192)),
            timeout_s=int(a.get("timeout_s", 600)),
            reasoning_effort=str(a.get("reasoning_effort", "medium")),
        ),
        loop=LoopConfig(
            max_iterations=int(lo.get("max_iterations", 0)),
            max_fix_attempts=int(lo.get("max_fix_attempts", 4)),
            cooldown_s=float(lo.get("cooldown_s", 2.0)),
            stop_gpu_on_xid=bool(lo.get("stop_gpu_on_xid", True)),
            slots=[str(x) for x in lo.get("slots", LoopConfig().slots)],
        ),
        checks=ChecksConfig(
            run_static_safety=bool(c.get("run_static_safety", True)),
            run_isa_check=bool(c.get("run_isa_check", True)),
            run_unit_tests=bool(c.get("run_unit_tests", True)),
            unit_test_timeout_s=int(c.get("unit_test_timeout_s", 180)),
            check_dmesg_xid=bool(c.get("check_dmesg_xid", True)),
            fail_on_fallback_log=bool(c.get("fail_on_fallback_log", True)),
            parity_mode=str(c.get("parity_mode", "exact")),
            max_dlogprob=float(c.get("max_dlogprob", 0.05)),
            max_mean_tv=float(c.get("max_mean_tv", 0.005)),
            min_common_prefix_ratio=float(c.get("min_common_prefix_ratio", 1.0)),
            max_repetition_ratio=float(c.get("max_repetition_ratio", 0.35)),
        ),
        bench=BenchConfig(
            warmup_requests=int(be.get("warmup_requests", 1)),
            rounds=int(be.get("rounds", 2)),
            confirm_rounds=int(be.get("confirm_rounds", 2)),
            min_speedup_pct=float(be.get("min_speedup_pct", 1.0)),
            max_ttft_regression_pct=float(be.get("max_ttft_regression_pct", 15.0)),
            max_tps_regression_pct=float(be.get("max_tps_regression_pct", 2.0)),
            request_timeout_s=int(be.get("request_timeout_s", 600)),
            max_tokens_code=int(be.get("max_tokens_code", 320)),
            max_tokens_reasoning=int(be.get("max_tokens_reasoning", 256)),
        ),
        paths=PathsConfig(
            state_dir=_expand(str(p.get("state_dir", ".deeppeak")), root),
            results_md=_expand(str(p.get("results_md", "docs/RESULTS.md")), root),
        ),
        web=WebConfig(
            enabled=bool(w.get("enabled", True)),
            host=str(w.get("host", "0.0.0.0")),
            port=int(w.get("port", 8090)),
        ),
    )
    return cfg
