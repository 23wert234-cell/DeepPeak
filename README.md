# DeepPeak

**Self-optimizing DeepSeek-V4.1-Flash inference on dual Skylake-SP Xeons and dual Tesla V100s.**

DeepPeak runs **DeepSeek-V4.1-Flash-1214 (`Maya-M`, Q2/Q3)** on a single server — **2× Intel Xeon Gold 6138** and **2× NVIDIA Tesla V100-PCIE-16GB** — and drives an autonomous kernel-engineering loop (**Forge**) where DeepSeek writes, compiles, tests, pushes, restarts, benchmarks, and ships faster CPU and CUDA kernels for itself.

[Specification](SPEC.md) · [Measured Baseline](#measured-baseline) · [How Forge Works](#how-forge-works) · [Target Hardware](#target-hardware) · [Optimization Slots](#optimization-slots) · [Quick Start](#quick-start)

---

## Why DeepPeak

Existing `maya-ds4` optimizations target either Broadwell Xeons (AVX2 only) or newer Xeon/Zen CPUs with AVX-512 VNNI/VBMI, leaving Skylake-SP's AVX-512 F/CD/BW/DQ/VL units mostly idle on `IQ2_XXS` and `IQ3_XXS` experts. On a 12-channel DDR4-2666 dual-socket Xeon 6138 server with two PCIe x16 V100s, both the CPU expert lane and Volta (`sm_70`) decode kernels have substantial untapped headroom.

DeepPeak focuses exclusively on maximizing real decode speed on this exact hardware while strictly preserving output quality:
- **Zero-compromise correctness:** CPU kernels must pass bit-exact unit tests against `ggml-cpu` and deterministic greedy parity checks (tokens + top-5 logprobs) before any speedup counts.
- **No blind pushes to `main`:** Candidates are committed and tested on `forge/auto`; only confirmed, side-effect-free speedups are promoted to `main`.
- **Automatic rollback and repair:** Crashes, ISA violations, parity drift, Xid errors, or regressions automatically revert on `forge/auto`, restore the last known-good binary, bring DeepSeek back online, and hand the failure diagnostics back to DeepSeek to fix.

---

## Measured Baseline

Baseline recorded on the target server (30 December 2026) running `DeepSeek-V4.1-Flash-1214` (`Maya-M`) with `--tp 2`, `36` CPU threads, `262144` context, DSpark on, `reserve_mib = 1024`, and `MAYA_VRAM_LATE_MB = 0`:

| Metric | Baseline (`--tp 2`, pre-kernel) | Goal (solo code) |
|---|---:|---:|
| **Primary: ms / decode round** | **93.279 ms** | ~45 ms |
| Median throughput | **35.70 tok/s** | ~95 tok/s |
| Tokens / round (DSpark) | **3.18** | — |
| Median TTFT | **1.240 s** | ≤ 1.2 s |
| VRAM placement | GPU 0: 923 experts (730 MiB free) · GPU 1: 875 experts (728 MiB free) | — |
| RAM expert cache | 13,946 experts pinned in RAM (147.8 GB, 2 NUMA nodes) | — |

**Primary gating metric:** `ms_per_round` (read directly from `DS4_SOLO_STATS=1`), paired with `tok/s` and `TTFT` regression guards. Because speculative draft acceptance fluctuates between runs, round latency is the cleanest measure of real kernel speed. Promoted wins are appended automatically to `docs/RESULTS.md`.

---

## Target Hardware

| Component | Spec | Engineering Constraint |
|---|---|---|
| Server | Penguin Relion XE1114GT | Single-machine optimization target |
| CPUs | 2× Intel Xeon Gold 6138 (40 cores / 80 threads, 2 NUMA nodes) | AVX-512 F/CD/BW/DQ/VL only — **no VNNI, VBMI, VBMI2, BITALG, VPOPCNTDQ, BF16, or AMX** |
| Turbo clocks | 2.7 GHz scalar · 2.3 GHz AVX2 / 256-bit AVX-512VL · 1.9 GHz 512-bit ZMM | 512-bit kernels must beat the 2.3 → 1.9 GHz clock drop |
| Memory | 384 GB DDR4-2666 (24× 16 GB, all 12 channels populated, no swap) | Full bandwidth (~128 GB/s theoretical per socket); strict RAM reserve enforced |
| GPUs | 2× Tesla V100-PCIE-16GB (`sm_70`, driver R580, CUDA 12.9.1) | Both PCIe 3.0 x16 (one per NUMA socket); FP16 MMA & INT8 `dp4a` only — **no `ldmatrix`, `cp.async`, or INT8/BF16 tensor cores** |
| Model | `DeepSeek-V4.1-Flash-1214` (`Maya-M`, ~172 GB + 161 GB Engram) | Gate/Up: `IQ2_XXS` (57% of expert bytes) · Down: `IQ3_XXS` (43%) · Dense: `Q8_0` |

---

## How Forge Works

```mermaid
flowchart LR
    A["1. Local DeepSeek<br/>writes or fixes kernel"] --> B["2. Build + ISA scan<br/>+ bit-exact unit tests"]
    B -- fail --> A
    B -- pass --> C["3. Commit & push<br/>to forge/auto"]
    C --> D["4. Swap binary &<br/>restart maya-ds4"]
    D --> E["5. Health, parity<br/>& 2-pass speed check"]
    E -- "faster & clean" --> F["6a. Promote to main<br/>& advance loop"]
    F --> A
    E -- "crash / drift / slower" --> G["6b. Revert & push,<br/>restore last good binary"]
    G --> A
```

1. **Author / Repair (`forge/author.py`)** — Queries local DeepSeek (`http://127.0.0.1:8080/v1`) with hardware rules, the active slot's source slices, and past attempt lessons. Edits are strictly confined to each slot's allowlisted files and checked for banned constructs.
2. **Pre-restart Build & Checks (`forge/builder.py`, `forge/isa_check.py`)** — Builds `maya-ds4` and the slot's standalone test binaries (`scripts/build_deeppeak.sh`, auto-detecting local CUDA 12 or Docker), disassembles compiled CPU objects with `objdump` to reject unsupported Skylake-SP instructions (`vpmultishiftqb`, `vpdpbusd`, etc.), and runs bit-exact CPU tests (`native_rows_exact_test`, `ds4_iq2_rows_test`, `ds4_iq512_rows_test`, `ds4_lane_bench --check`) before touching the running server.
3. **Commit & Push (`forge/git_ops.py`)** — Commits compiling, unit-tested candidates to `forge/auto` and pushes to `origin`.
4. **Restart (`forge/engine_mgr.py`)** — Atomically swaps in the staged binary and restarts `maya-ds4` (`--tp 2`, `DS4_SOLO_STATS=1`) while keeping `.deeppeak/maya-ds4.good` backed up for zero-rebuild rollback.
5. **Side-Effect & Speed Gate (`forge/verifier.py`)** — Verifies `/health`, fatal/fallback log patterns, `dmesg` NVIDIA Xid errors, RAM reserve, deterministic greedy parity (exact tokens, top-5 logprobs, JSON/math/repetition sanity against `.deeppeak/baseline_parity.json`), and a two-pass benchmark with confirmation (`ms/round`, `tok/s`, `TTFT`).
6. **Promote or Revert-and-Fix (`forge/loop.py`)** — Confirmed wins update `.deeppeak/maya-ds4.good` and `.deeppeak/forge.db`, append to `docs/RESULTS.md`, merge & push to `main`, and move on. Any failure reverts cleanly on `forge/auto`, restores `.deeppeak/maya-ds4.good`, restarts the healthy engine, and sends the diagnostics and reverted patch back to DeepSeek (up to `max_fix_attempts = 4`).

---

## Optimization Slots

Configured in [`deeppeak.toml`](deeppeak.toml) and defined in [`forge/slots.py`](forge/slots.py):

| Priority | Slot ID | Kind | Target |
|---:|---|---|---|
| 1 | `cpu.iq2_xxs.one` | CPU | `IQ2_XXS` one-token kernel for Skylake-SP (57% of `Maya-M` expert bytes; AVX-512BW/VL without VBMI) |
| 2 | `cpu.iq3_xxs.rows` | CPU | `IQ3_XXS` rows & one-token kernel for Skylake-SP (43% of `Maya-M` expert bytes) |
| 3 | `cpu.q8k.quant` | CPU | `Q8_K` activation quantization & small-batch dispatch (`iq_few`) |
| 4 | `cpu.iq2_xxs.multi` | CPU | `IQ2_XXS` multi-token / speculative-window CPU rows (`T = 2..8`) |
| 5 | `gpu.iq.v100` | GPU | Volta `sm_70` `IQ2_XXS` / `IQ3_XXS` dequant + `dp4a` matvec kernels |
| 6 | `gpu.kernels.v100` | GPU | Volta `sm_70` decode fusion, routing, and TP2 all-reduce kernels |

---

## Quick Start

### 1. Clone and configure git

```bash
gh auth login        # choose GitHub.com -> HTTPS -> authenticate git
gh auth setup-git

git clone https://github.com/23wert234-cell/DeepPeak.git ~/deepseek/DeepPeak
cd ~/deepseek/DeepPeak

git config user.name "<your-name>"
git config user.email "<your-email>"
```

### 2. Probe hardware and build `maya-ds4` + unit tests

```bash
./scripts/setup_deeppeak.sh
```

This writes a read-only hardware probe to `data/hw/<date>.json`, checks the `Maya-M` pack path configured in `deeppeak.toml`, verifies remote push access, and compiles `maya-ds4` plus the CPU verification tests for Skylake-SP (`-march=skylake-avx512 -mprefer-vector-width=256`) and Volta (`sm_70`).

### 3. Run Forge

Stop any other service holding the GPUs or port `8080`, then launch inside `tmux`:

```bash
tmux new -s deeppeak
cd ~/deepseek/DeepPeak

# Optional: run a single bounded loop first (add --no-push for a local dry run)
./deeppeak run --slot cpu.iq2_xxs.one --max-loops 1

# Run continuously (starts the live Web Viewer on :8090 automatically; Ctrl+C twice to abort immediately)
./deeppeak run
```

### Live Web Viewer

`./deeppeak run` automatically launches a built-in zero-dependency live dashboard on port **`8090`** (or run it standalone anytime with `./deeppeak ui`):

- **Live status & pipeline stepper:** active loop, slot, attempt, phase, and elapsed timer
- **Live DeepSeek stream:** watch DeepSeek's reasoning and generated kernel code stream in real time, plus tabs for the activity feed, build/unit-test log, and `maya-ds4` engine log
- **Stats & hardware:** baseline vs. current `ms/round` and `tok/s`, SVG speed-history chart, and live V100 VRAM/utilization/temperature + RAM sensors
- **Attempt inspector:** click any attempt to inspect its colorized unified `patch.diff`, hypothesis, raw output, and build logs

Open `http://<server-ip>:8090` directly on your LAN, or forward it over SSH:

```bash
ssh -L 8090:127.0.0.1:8090 <user>@<server>
# then open http://127.0.0.1:8090
```

### CLI Commands

| Command | Description |
|---|---|
| `./deeppeak probe` | Probe CPU flags, memory, and GPUs and save `data/hw/<date>.json` |
| `./deeppeak build [targets...]` | Compile `maya-ds4` and standalone CPU test targets |
| `./deeppeak baseline [--reset]` | Start `maya-ds4` (`--tp 2`) and record golden parity + baseline speed |
| `./deeppeak run [--slot ID] [--max-loops N] [--no-push] [--no-web]` | Run the autonomous write → build → push → restart → verify loop (with live web viewer on `:8090`) |
| `./deeppeak ui [--host 0.0.0.0] [--port 8090]` | Run the standalone live web viewer dashboard |
| `./deeppeak status` | Show current best speed, baseline delta, and recent attempts |
| `./deeppeak rollback` | Restore `.deeppeak/maya-ds4.good` and restart the engine |
| `./deeppeak slots` | List all optimization slots and their allowlisted files |

### Running Forge's test suite

```bash
python3 -m unittest discover -s tests -v
```

---

## Repository Layout

```text
deeppeak                    CLI entrypoint
deeppeak.toml               Server, build, git, author, check, and benchmark config
SPEC.md                     Full architecture, hardware model, and engineering spec
forge/                      Autonomous loop (author, builder, isa_check, git_ops, engine_mgr, verifier, loop, db)
scripts/                    Build (build_deeppeak.sh) and server bootstrap (setup_deeppeak.sh)
engine/                     maya-ds4 C++/CUDA inference engine and OpenAI/Anthropic HTTP server
tests/                      End-to-end Forge loop, rollback, safety, and Skylake ISA unit tests
docs/                       Upstream benchmarks, notes, and promoted results (docs/RESULTS.md)
```

---

## Credits & Licenses

DeepPeak's inference engine is forked from [voltaseek](https://github.com/luis-7654/voltaseek) (itself a fork of [Project Maya](https://github.com/mw00/project-maya)) and builds against [llama.cpp](https://github.com/ggml-org/llama.cpp) (`ggml`).

[MIT License](LICENSE) · [Notices](NOTICE) · [Model License](engine/LICENSE.deepseek-v41) · [Engine Licenses](engine/LICENSES.md) · [Contributing](CONTRIBUTING.md)
