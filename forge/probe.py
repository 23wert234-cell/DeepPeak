"""Read-only hardware probe for DeepPeak (writes data/hw/<date>.json)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any

from .engine_mgr import read_free_ram_gib


def _run(cmd: list[str]) -> str:
    if not shutil.which(cmd[0]):
        return ""
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=15)
        return p.stdout if p.returncode == 0 else ""
    except Exception:
        return ""


def collect_probe() -> dict[str, Any]:
    lscpu = _run(["lscpu"])
    cpu_model = ""
    sockets = 1
    cores = 0
    flags: set[str] = set()
    for line in lscpu.splitlines():
        if ":" not in line:
            continue
        k, v = [x.strip() for x in line.split(":", 1)]
        if k == "Model name":
            cpu_model = v
        elif k == "Socket(s)" and v.isdigit():
            sockets = int(v)
        elif k == "CPU(s)" and v.isdigit():
            cores = int(v)
        elif k == "Flags":
            flags = set(v.split())

    has_skx512 = {"avx512f", "avx512bw", "avx512dq", "avx512vl"}.issubset(flags)
    has_vnni = "avx512_vnni" in flags
    has_vbmi = "avx512_vbmi" in flags
    tier = "avx512_full" if (has_skx512 and has_vnni and has_vbmi) else "skx512" if has_skx512 else "avx2"

    gpus = []
    smi = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total,memory.used,pcie.link.gen.current,pcie.link.width.current,pcie.link.width.max",
            "--format=csv,noheader,nounits",
        ]
    )
    for line in smi.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 8:
            gpus.append(
                {
                    "index": int(parts[0]) if parts[0].isdigit() else parts[0],
                    "name": parts[1],
                    "driver_version": parts[2],
                    "memory_total_mib": int(parts[3]) if parts[3].isdigit() else parts[3],
                    "memory_used_mib": int(parts[4]) if parts[4].isdigit() else parts[4],
                    "pcie_gen": parts[5],
                    "pcie_width": parts[6],
                    "pcie_width_max": parts[7],
                }
            )

    free_ram = read_free_ram_gib()
    return {
        "schema": 1,
        "taken_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": platform.node(),
        "kernel": platform.release(),
        "cpu": {
            "model": cpu_model,
            "sockets": sockets,
            "logical_cpus": cores,
            "tier": tier,
            "has_avx512_skx": has_skx512,
            "has_avx512_vnni": has_vnni,
            "has_avx512_vbmi": has_vbmi,
        },
        "memory": {
            "available_gib": round(free_ram, 2) if free_ram is not None else None,
        },
        "gpus": gpus,
    }


def write_probe(repo_root: Path) -> Path:
    data = collect_probe()
    out_dir = repo_root / "data" / "hw"
    out_dir.mkdir(parents=True, exist_ok=True)
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_path = out_dir / f"{day}.json"
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return out_path
