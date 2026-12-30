"""Static safety and Skylake-SP ISA checks for candidate kernel patches."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import shutil
import subprocess


# Mnemonics NOT supported on Xeon Gold 6138 (Skylake-SP has F/CD/BW/DQ/VL only).
FORBIDDEN_SKX_MNEMONICS: frozenset[str] = frozenset(
    {
        # AVX-512 VBMI
        "vpmultishiftqb",
        "vpermb",
        "vpermi2b",
        "vpermt2b",
        # AVX-512 VBMI2
        "vpcompressb",
        "vpcompressw",
        "vpexpandb",
        "vpexpandw",
        "vpshldw",
        "vpshldd",
        "vpshldq",
        "vpshrdw",
        "vpshrdd",
        "vpshrdq",
        "vpshldvw",
        "vpshldvd",
        "vpshldvq",
        "vpshrdvw",
        "vpshrdvd",
        "vpshrdvq",
        # AVX-512 VNNI
        "vpdpbusd",
        "vpdpbusds",
        "vpdpwssd",
        "vpdpwssds",
        # AVX-512 BITALG
        "vpopcntb",
        "vpopcntw",
        "vpshufbitqmb",
        # AVX-512 VPOPCNTDQ
        "vpopcntd",
        "vpopcntq",
        # AVX-512 BF16 / FP16 / AMX
        "vdpbf16ps",
        "vcvtneps2bf16",
        "vcvtne2ps2bf16",
        "tdpbf16ps",
        "tdpbssd",
    }
)

# Intrinsics / target attributes unsupported on Skylake-SP when added to Skylake kernels.
FORBIDDEN_SKX_SOURCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("VBMI multishift intrinsic", re.compile(r"\b_mm(?:512|256|)_multishift_")),
    ("VBMI byte permute intrinsic", re.compile(r"\b_mm(?:512|256|)_permutex(?:2)?var_epi8\b")),
    ("VNNI dpbusd/dpwssd intrinsic", re.compile(r"\b_mm(?:512|256|)_dp(?:busd|wssd)")),
    ("BITALG intrinsic", re.compile(r"\b_mm(?:512|256|)_bitshuffle_")),
    ("VPOPCNTDQ/BITALG popcnt intrinsic", re.compile(r"\b_mm(?:512|256|)_popcnt_")),
    ("VBMI/VNNI compiler flag", re.compile(r"-mavx512(?:vbmi|vbmi2|vnni|bitalg|vpopcntdq|bf16)\b")),
)

# Calls/instructions disallowed in added lines of kernel source files.
FORBIDDEN_SAFETY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("shell execution system()", re.compile(r"\bsystem\s*\(")),
    ("popen()", re.compile(r"\bpopen\s*\(")),
    ("exec*()", re.compile(r"\bexec(?:v|vp|vpe|l|lp|le)\s*\(")),
    ("fork()", re.compile(r"\bfork\s*\(")),
    ("direct file I/O fopen()", re.compile(r"\bfopen\s*\(")),
    ("fstream file I/O", re.compile(r"\bstd::(?:i|o|)fstream\b")),
    ("timing instruction rdtsc/rdtscp", re.compile(r"\b(?:__rdtsc|__rdtscp|_rdtsc|rdtsc|rdtscp)\b")),
    ("raw syscall", re.compile(r"\bsyscall\s*\(")),
)

# Object files whose code must be 100% free of VBMI/VNNI/BITALG/VPOPCNTDQ instructions.
STRICT_SKX_OBJECT_BASENAMES: frozenset[str] = frozenset(
    {
        "iq_avx512_one.cpp.o",
        "iq_avx512.cpp.o",
        "iq_few.cpp.o",
    }
)

_OBJDUMP_FUNC_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:")
_OBJDUMP_INSN_RE = re.compile(r"^\s+[0-9a-fA-F]+:\s+([a-z][a-z0-9_]*)\b")


@dataclass
class CheckResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    insn_counts: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        if self.ok:
            return "OK"
        return "; ".join(self.errors)


def check_diff_safety(
    changed_files: list[str],
    allowed_files: tuple[str, ...],
    unified_diff: str,
    slot_kind: str,
) -> CheckResult:
    """Validate that only allowlisted files changed and added lines obey safety + ISA rules."""
    errors: list[str] = []
    warnings: list[str] = []
    allowed = set(allowed_files)

    if not changed_files:
        errors.append("No files were modified by candidate edits.")
    for f in changed_files:
        if f not in allowed:
            errors.append(f"Disallowed file modified: {f} (allowed: {sorted(allowed)})")

    current_file = ""
    for line in unified_diff.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        code_line = line[1:]
        # Strip C++ // comments for pattern checking
        stripped = code_line.split("//", 1)[0]
        if not stripped.strip():
            continue

        is_cmake = current_file.endswith("CMakeLists.txt") or current_file.endswith(".cmake")
        if not is_cmake:
            for label, pat in FORBIDDEN_SAFETY_PATTERNS:
                if pat.search(stripped):
                    errors.append(f"Forbidden pattern ({label}) added in {current_file}: {code_line.strip()[:120]}")

        if slot_kind == "cpu":
            for label, pat in FORBIDDEN_SKX_SOURCE_PATTERNS:
                if pat.search(stripped):
                    errors.append(
                        f"Unsupported Skylake-SP ISA ({label}) added in {current_file}: {code_line.strip()[:120]}"
                    )

    return CheckResult(ok=not errors, errors=errors, warnings=warnings)


def check_object_isa(obj_path: Path, strict_all_funcs: bool = False) -> CheckResult:
    """Inspect a compiled ELF object with objdump -d for instructions unsupported on Skylake-SP."""
    objdump = shutil.which("objdump")
    if not objdump:
        return CheckResult(ok=True, warnings=["objdump not found; skipping binary ISA disassembly check"])
    if not obj_path.exists():
        return CheckResult(ok=True, warnings=[f"Object not found for ISA check: {obj_path}"])

    proc = subprocess.run(
        [objdump, "-d", "-C", "--no-show-raw-insn", str(obj_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        timeout=60,
    )
    if proc.returncode != 0:
        return CheckResult(ok=False, errors=[f"objdump failed on {obj_path.name}: {proc.stderr.strip()[:300]}"])

    errors: list[str] = []
    counts: dict[str, int] = {}
    cur_fn = ""
    skip_fn = False

    # Functions explicitly runtime-gated for newer CPUs (VNNI/VBMI/Z512) are ignored unless strict_all_funcs=True.
    newer_cpu_re = re.compile(r"(?:z512|vnni|vbmi|avx512_vnni|iq1_fast8)", re.IGNORECASE)

    for line in proc.stdout.splitlines():
        fm = _OBJDUMP_FUNC_RE.match(line)
        if fm:
            cur_fn = fm.group(1)
            skip_fn = (not strict_all_funcs) and bool(newer_cpu_re.search(cur_fn))
            counts[cur_fn] = 0
            continue
        im = _OBJDUMP_INSN_RE.match(line)
        if not im:
            continue
        mnem = im.group(1).lower()
        if cur_fn:
            counts[cur_fn] = counts.get(cur_fn, 0) + 1
        if skip_fn:
            continue
        if mnem in FORBIDDEN_SKX_MNEMONICS:
            errors.append(
                f"Forbidden Skylake-SP instruction '{mnem}' in {obj_path.name} function '{cur_fn}'"
            )
            if len(errors) >= 12:
                errors.append("... additional forbidden instructions omitted")
                break

    return CheckResult(ok=not errors, errors=errors, insn_counts=counts)


def check_build_objects_isa(build_dir: Path, globs: tuple[str, ...]) -> CheckResult:
    """Run objdump ISA verification over matching object files in build_dir."""
    all_errors: list[str] = []
    all_warnings: list[str] = []
    all_counts: dict[str, int] = {}
    seen: set[Path] = set()

    for pattern in globs:
        for obj in sorted(build_dir.glob(pattern)):
            if obj in seen or not obj.is_file():
                continue
            seen.add(obj)
            strict = obj.name in STRICT_SKX_OBJECT_BASENAMES
            res = check_object_isa(obj, strict_all_funcs=strict)
            all_errors.extend(res.errors)
            all_warnings.extend(res.warnings)
            for fn, n in res.insn_counts.items():
                if n > 0:
                    all_counts[f"{obj.name}:{fn}"] = n

    return CheckResult(ok=not all_errors, errors=all_errors, warnings=all_warnings, insn_counts=all_counts)
