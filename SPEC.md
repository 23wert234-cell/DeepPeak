# DeepPeak specification

**Goal:** run DeepSeek as fast as this one server allows, by having DeepSeek find, write, test and ship faster kernels for itself.

| | |
|---|---|
| Status | Draft 5, 30 December 2026. voltaseek is imported and the autonomous Forge loop (`forge/`, `scripts/`, `./deeppeak`) is implemented, ready to run on the target server. |
| Target | One machine: Penguin Relion XE1114GT, 2× Xeon Gold 6138, 2× Tesla V100-PCIE-16GB |
| Model | DeepSeek-V4.1-Flash-1214 as `Maya-M`, a mix of Q2 and Q3 that is already on the server. No IQ1 quants |
| Starting point | A fork of [voltaseek](https://github.com/luis-7654/voltaseek) at `46aea7bc`. MIT, except the Qwen4 engine, which DeepPeak does not use |

Every number carries a label:

| Label | Meaning |
|---|---|
| **[S]** | Sourced: published or measured by someone else, listed in [Appendix A](#appendix-a-sources) |
| **[D]** | Derived: calculated here from sourced numbers |
| **[P]** | To be probed on the target before anyone relies on it |
| **[T]** | Read on the target server, 30 December 2026 |
| **[G]** | Goal: chosen by us |

No speed in this document was measured on the target server. Only its hardware, memory use, disks and launch settings were read there.

## Contents

1. [Summary](#1-summary)
2. [Goals and metrics](#2-goals-and-metrics)
3. [Target machine](#3-target-machine)
4. [Baseline and fixed decisions](#4-baseline-and-fixed-decisions)
5. [Performance model](#5-performance-model)
6. [Architecture](#6-architecture)
7. [Hardware probe](#7-hardware-probe)
8. [CPU kernel backlog](#8-cpu-kernel-backlog)
9. [GPU kernel backlog](#9-gpu-kernel-backlog)
10. [System backlog](#10-system-backlog)
11. [Kernel plugin interfaces](#11-kernel-plugin-interfaces)
12. [Forge: the self-improvement loop](#12-forge-the-self-improvement-loop)
13. [Judge: correctness and anti-cheating](#13-judge-correctness-and-anti-cheating)
14. [Benchmark protocol](#14-benchmark-protocol)
15. [Promotion and rollback](#15-promotion-and-rollback)
16. [Data model](#16-data-model)
17. [Command line and configuration](#17-command-line-and-configuration)
18. [Milestones](#18-milestones)
19. [First issues](#19-first-issues)
20. [Risks](#20-risks)
21. [Open questions](#21-open-questions)

Appendices: [A: Sources](#appendix-a-sources) · [B: Terms](#appendix-b-terms) · [C: IQ2_XXS kernel source](#appendix-c-iq2_xxs-kernel-source)

---

## 1. Summary

### 1.1 The plan

1. **Probe the server.** Memory channels, PCIe links and clocks decide which kernels are worth writing.
2. **Fork voltaseek.** It already runs this model on the same two GPUs, at 96.9 tok/s for code with a smaller IQ1 quant [S]. Starting from nothing would spend months getting back to that point.
3. **Port the CPU kernels to Skylake-SP.** voltaseek's CPUs only have AVX2. Its AVX-512 kernels need instructions these Xeons lack, so AVX-512 would sit mostly unused.
4. **Build Forge.** It picks the next high-value kernel slot, asks local DeepSeek for a better kernel, compiles and checks it against bit-exact unit tests and ISA rules, pushes the attempt to `forge/auto`, restarts `maya-ds4`, checks for side effects and speed, promotes verified wins to `main` and advances to the next loop — or reverts, restores the last known-good binary, restarts the healthy engine, and loops to fix the failure.
5. **Ship only proven wins.** Separate unit tests, ISA verification, greedy parity checks and speed benchmarks that DeepSeek cannot modify decide what passes. `main` only ever advances on verified wins; every failed or slower attempt is reverted cleanly on `forge/auto`.

### 1.2 Findings that shape the design

**The first big gain is configuration, not kernels.** The server runs stock Project Maya with `--tp 1`, which gives each GPU different layers, so they mostly take turns [T]. voltaseek started the same way on the same GPUs at 20–23 tok/s. Splitting every layer across both GPUs (`--tp 2`), a smaller drafter, the `performance` governor and live tuning together gave 32 tok/s [S]. Its later engine work reached 96.9 tok/s at IQ1. **M1 therefore moves the server to the voltaseek fork with `--tp 2` before any kernel is written.**

**Memory layout decides whether CPU kernels matter at all.** With six memory channels per socket, the main CPU kernels have about 1.5–1.9× of headroom. With three, the existing AVX2 code would already be faster than memory can feed it, and new one-token CPU kernels would gain almost nothing. **This server has all six channels per socket filled, at 2666 MT/s [T], so CPU kernels are worth writing.** See [5.2](#52-cpu-memory-floor).

**A simple AVX-512 port can be slower than AVX2.** Swapping the one unsupported instruction in voltaseek's IQ2_XXS kernel compiles to 304 instructions per block. The front end needs at least 76 cycles for that, against a memory budget of about 25. A version with vectorised sign decoding compiles to 116. Forge therefore screens candidates by instruction count before spending benchmark time. See [8.2](#82-worked-example-iq2_xxs-one-token).

**CPU kernels alone will not double the speed.** Doubling the speed of the CPU lane would shorten a round by roughly 10–15 % [D]. The rest has to come from GPU kernel fusion, faster all-reduce, Engram storage and better use of the spare RAM.

---

## 2. Goals and metrics

### 2.1 Primary metric

**Milliseconds per decode round** at fixed prompts, seeds and quality settings. Tokens per second is reported next to it but does not decide anything: voltaseek saw it move by about ±20 % between runs of the same build, because draft acceptance changes [S].

### 2.2 Targets

| Workload | voltaseek at IQ1, 26 Dec [S] | Floor [G] | Goal [G] | Stretch [G] |
|---|---:|---:|---:|---:|
| Code, one user | 96.9 tok/s, 44.0 ms/round | 65 | 95 | 120 |
| Reasoning, one user | 69.4 tok/s, 48.4 ms/round | 45 | 68 | 85 |
| Two users, each | 46.0 tok/s, 65.7 ms/round | 30 | 45 | 55 |
| Three users, each | 36.6 tok/s, 82.1 ms/round | 24 | 36 | 44 |
| Prefill, 13.3K new tokens | 2,004 tok/s | 1,300 | 1,800 | 2,400 |
| First token, 380–820 new tokens | 1.28 s | 1.8 s | 1.2 s | 0.9 s |

**These targets are provisional. M1 replaces them with measured ones.** voltaseek's figures use `UD-IQ1_M`, so they are not a like-for-like baseline. An average expert is 1.23× as large in `Maya-M`. Before counting this server's extra cores, the larger CPU lane alone would make a round about 5–7 % longer [D]. Fewer experts also fit in VRAM, which costs more on top.

### 2.3 Quality limits

Speed gained by answering worse does not count. voltaseek's published speed already includes lossy expert routing.

| Measure | Limit | Reference |
|---|---|---|
| KL against exact routing | ≤ 0.082 | voltaseek production [S] |
| Same top token as exact routing | ≥ 91.1 % | voltaseek production [S] |
| Noise floor when exact routing is repeated | 0.006 KL, 97.7 % same top token | [S] |
| Task set (24 tasks, three users) | 24 of 24 | voltaseek production [S] |

Every published result lists its quant, KL, top-token agreement and routing settings. This KL covers routing shortcuts only, measured against the same quant. It does not show the quality gained by moving from IQ1 to Q2 or Q3.

### 2.4 Non-goals

- Supporting other servers. A kernel that only wins here is a success.
- Training or fine-tuning.
- Changing the model's weights, apart from exact recoding of their storage format.
- Overclocking. voltaseek raised its HBM clock to 1053 MHz, but memory is not the GPU's limit there. DeepPeak keeps stock clocks.
- Letting Forge change its own judge, benchmarks or permissions.

---

## 3. Target machine

### 3.1 Known

| Part | Value | What it means |
|---|---|---|
| CPU | 2× Xeon Gold 6138, 40 cores, 80 threads | 1.43× the cores of voltaseek's box |
| Vector units | AVX-512 F, CD, BW, DQ, VL | No VNNI, VBMI, BITALG, VPOPCNTDQ, BF16 or AMX |
| All-core turbo | 2.7 GHz scalar, 2.3 GHz AVX2, 1.9 GHz AVX-512 [S] | 512-bit code must do clearly more per cycle to win |
| L3 | 27.5 MB per socket | One 7–11 MB expert fits, a layer's set does not |
| Memory | 24× 16 GB DDR4 at 2666 MT/s, two DIMMs on each of 12 channels [T] | Full bandwidth, 128 GB/s per socket in theory |
| Free memory | 372 GiB usable, 356 GiB available with `maya-ds4` running, no swap [T] | Q3 fits. Running out of memory still kills processes |
| NUMA | 2 nodes | Weights and threads must stay on the same socket |
| GPU | 2× Tesla V100-PCIE-16GB, driver 580.196.11 [T] | Compute capability 7.0, FP16 tensor cores only |
| GPU links | Both PCIe x16, one GPU per socket, joined only through the CPUs [T] | Better than voltaseek's x8 and x16. Each GPU's buffers belong on its own NUMA node |
| OS disk | 970 EVO Plus 500 GB, btrfs, 456 GiB free [T] | Room for a Q3 download |
| Data disk | 970 EVO Plus 500 GB, btrfs, 70 % used, 139 GiB free, mounted at `~/deepseek` [T] | **In use. Never format it** |
| Engine | Stock Project Maya, `Maya-M`, 262K context, `--tp 1`, DSpark on [T] | The "before" measurement for M1 |
| voltaseek | Cloned in `~/deepseek/voltaseek`, not in use [T] | Can be built there |
| OS | Ubuntu 26.04.1, kernel 7.0.0-56 | CUDA 12 builds need a container |

### 3.2 GPU limits

- **No INT8 or BF16 tensor cores.** Only `mma.sync.m8n8k4` in FP16. Integer work uses `dp4a` on the normal cores.
- **No `ldmatrix` and no `cp.async`.** Kernel advice written for Ampere or newer does not apply.
- **CUDA 13 dropped Volta.** Pin CUDA **12.9.1** and driver branch **R580**.
- **6 MB of L2 and 80 SMs** per GPU, with about 12–13 GB/s over PCIe 3.0 x16 [S].

### 3.3 Unknown and important

| Question | Why it matters | Default until probed |
|---|---|---|
| GPU peer-to-peer support | All-reduce without a detour through host RAM | Not available |
| Speed of the current setup | It is the "before" figure | Measure it in M1 |
| Real AVX-512 clocks under this workload | Choice between 256-bit and 512-bit code | The table above |

---

## 4. Baseline and fixed decisions

### 4.1 Decisions

| # | Decision | Reason |
|---|---|---|
| D1 | Fork voltaseek and keep its history | Same GPUs, same model, measured results and a live plugin loader. MIT, except the Qwen4 engine, which needs an attribution notice if shared (`engine/LICENSES.md`) |
| D2 | Model: `DeepSeek-V4.1-Flash-1214` | The model voltaseek is tuned for |
| D3 | Quant: `Maya-M`. No IQ1 quants | Already downloaded, a mix of Q2 and Q3, and only two expert formats to optimise |
| D10 | Run with `--tp 2` | Both GPUs work on every layer, as in voltaseek |
| D4 | CUDA 12.9.1, `sm_70`, `g++-13`, in a container | Last toolkit line with Volta |
| D5 | CPU build: `-march=skylake-avx512 -mprefer-vector-width=256` | Lets 512-bit code be an explicit choice per kernel |
| D6 | Bit-exact kernels first | They need no quality debate |
| D7 | DeepSeek runs locally as the kernel author | It is the point of the project, and no code leaves the server |
| D8 | Judge and benchmarks run as a different user from Forge | A model that can edit its tests will eventually pass them |
| D9 | One change per candidate, off by default, switchable live | Wins can be attributed and undone |

### 4.2 Quant

Sizes were read from the GGUF headers [S]. The server has about 416 GB: 382 GB of available RAM (356 GiB [T]) and 34 GB of VRAM. "Left over" must cover context, buffers, Engram and a safety reserve [D].

| Quant | Experts | Total | Left over | Use |
|---|---:|---:|---:|---|
| **`Maya-M`** | **163 GB** | **172 GB** | **244 GB** | **Main profile, already on disk** |
| `UD-Q2_K_XL` | 191 GB | 200 GB | 216 GB | – |
| `UD-IQ3_XXS` | 224 GB | 234 GB | 182 GB | Quality option, 1.4× the bytes per expert |
| `UD-IQ3_S` | 253 GB | 263 GB | 153 GB | Quality option, slower still |

`Maya-M` uses two expert formats. **These are the CPU kernel targets:**

| Part | Format | Size | Share of bytes | Share of weights |
|---|---|---:|---:|---:|
| Gate and up | IQ2_XXS (Q2) | 93.4 GB | 57 % | 67 % |
| Down | IQ3_XXS (Q3) | 69.4 GB | 43 % | 33 % |

Its dense weights are Q8_0 (8.7 GB) and its Engram tables Q6_K (161 GB). **The whole Engram table fits in RAM** and still leaves about 83 GB for context and reserve.

A quant change is a lossy-class change ([13.1](#131-correctness-classes)) and needs its own speed and quality results.

### 4.3 What to reuse from voltaseek

| Piece | Path in the fork | Used for |
|---|---|---|
| CPU feature detection and dispatch | `engine/src/ds4/ds4_iq_cpu.cpp` | New Skylake-SP tier |
| 512-bit rows without VBMI | `engine/src/ds4/ds4_iq512_kern.inc` | IQ2_XS, already usable here |
| One-token IQ2_XXS in 512 bits | `engine/src/kernels/cpu/iq_avx512_one.cpp` | Source for the first port |
| Short-call rows | `engine/src/kernels/cpu/iq_few.cpp` | AVX2 control arm |
| GPU plugin interface | `engine/src/ds4/ds4_plugin_abi.h`, `ds4_plugin.hpp` | Loading candidate CUDA kernels live |
| Plugin build script and template | `engine/tools/ds4/plugin/` | Forge's CUDA build step |
| CPU lane replay | `engine/tests/ds4_lane_bench.cpp --replay` | Realistic CPU test without a model |
| Row tests | `engine/tests/ds4_iq512_rows_test.cpp` and neighbours | Starting point for the judge |
| Round statistics | `engine/tools/window/roundstat.py` | Engine A/B reports |
| Known failures | `docs/BUGS.md` | Regression cases for the judge |

---

## 5. Performance model

Forge uses this model to decide what to work on and when to stop.

### 5.1 Work per expert

One expert has 3 × 5120 × 2304 = 35.4 million weights, or **138,240 blocks** of 256 weights: 92,160 in gate and up, 46,080 in down [D].

| Format | Bytes per block | Bytes per expert |
|---|---:|---:|
| IQ2_XXS | 66 | 9.12 MB |
| IQ2_XS | 74 | 10.23 MB |
| IQ2_S | 82 | 11.34 MB |
| IQ3_XXS | 98 | 13.55 MB |
| IQ3_S, Q3_K | 110 | 15.21 MB |
| MXFP4 | 136 | 18.80 MB |

### 5.2 CPU memory floor

A one-token kernel cannot finish a block faster than memory delivers it:

```
t_block  >=  max( bytes_per_block / bandwidth_per_core ,  t_compute )
```

The table assumes 80 % of theoretical bandwidth and 20 busy cores per socket [D]. The last column is the best published AVX2 time for one token on one thread [S]: IQ3_XXS on a Xeon Gold 6152, the others on a Xeon E5-2680 v4.

| Format | 6 channels, DDR4-2666 | 6 channels, DDR4-2400 | 3 channels, DDR4-2666 | AVX2 today |
|---|---:|---:|---:|---:|
| IQ3_XXS | 19.1 ns | 21.3 ns | 38.3 ns | 32.7 ns |
| IQ2_XXS | 12.9 ns | 14.3 ns | 25.8 ns | 23.4 ns |
| IQ2_S | 16.0 ns | 17.8 ns | 32.0 ns | 25.0 ns |
| IQ2_XS | 14.5 ns | 16.1 ns | 28.9 ns | 27.2 ns |
| IQ3_S, Q3_K | 21.5 ns | 23.9 ns | 43.0 ns | – |
| MXFP4 | 26.6 ns | 29.5 ns | 53.1 ns | – |
| **Headroom over AVX2** | **1.6–1.9×** | **1.4–1.7×** | **none** | |

Consequences:

- **Six channels:** write decode kernels. At 1.9 GHz the targets are about 25 cycles per block for IQ2_XXS and 36 for IQ3_XXS.
- **This server has six channels at 2666 MT/s [T].** Use the first column. The probe still has to measure the real bandwidth.
- **If there were only three channels:** stop work on one-token decode kernels. Favour more GPU experts and calls with several tokens, which read each block only once. Adding DIMMs would help more than any kernel.
- **Memory matters more than it did at IQ1.** Q2 and Q3 have more bytes per weight and are often easier to decode, so memory limits them sooner.
- **Recoding is not free.** A format that is easier to decode but larger wins only while decoding is slower than its own memory floor.

### 5.3 What a faster CPU lane is worth

On 22 December the lane took 38.7 ms of a 71.9 ms round, and each lane millisecond went with 0.37–0.54 ms of round time [S]. That is a correlation, not a controlled test. Applied here [D]:

These figures come from an IQ1 run and need repeating with `Maya-M`.

| CPU lane speedup | Lane time saved | Round time saved | More tokens/s |
|---:|---:|---:|---:|
| 1.43× (cores only) | 11.6 ms | 4.3–6.3 ms | 6–10 % |
| 2.1× (cores and a 1.5× kernel) | 20.3 ms | 7.5–10.9 ms | 12–18 % |

### 5.4 Where GPU time goes

GPU trace of 19 December, warm replays [S]:

| Section | Time | Share |
|---|---:|---:|
| Attention | 25.7 ms | 44 % |
| Experts in VRAM | 12.2 ms | 21 % |
| Routing | 5.8 ms | 10 % |
| Combine | 5.5 ms | 9 % |
| All-reduce | 4.3 ms | 7 % |
| Waiting for the CPU lane | 2.1 ms | 4 % |
| Rest | 2.7 ms | 5 % |

- Expert kernels are limited by **integer instructions per weight**, not by memory.
- Small kernels are limited by **launch latency**. voltaseek estimates 0.25–0.4 ms per step for each kernel removed.
- GPU memory bandwidth is not the limit anywhere in the decode step.

These figures predate later speedups. M1 repeats the trace on the target.

### 5.5 Ranking and stop rule

```
value(slot) = round_share x sensitivity x (1 - floor / current) x P(success) / cost
```

- `round_share`: the slot's part of the round, from the profile
- `sensitivity`: how much of a saved millisecond reaches the round, measured by injecting a known delay
- `floor`: the largest of the memory, port, front-end and latency bounds
- `P(success)`: the past success rate for this kind of idea
- `cost`: benchmark minutes and tokens

**A slot closes when its best kernel is within 10 % of its floor.** Forge then moves to the next slot. The slot reopens if the format, hardware or call shape changes.

---

## 6. Architecture

### 6.1 Overview

```mermaid
flowchart LR
  U[Users] --> E[Engine: maya-ds4 fork]
  E -- counters and traces --> P[Profiler]
  P --> M[Miner: finds opportunities]
  M --> Q[(Hypothesis queue)]
  Q --> A[Author: DeepSeek]
  E -- local API --> A
  A -- source code --> B[Sandboxed builder]
  B --> J[Judge: separate user]
  J --> T[Benchmark ladder]
  T --> R[(Archive)]
  R -- lessons --> M
  T -- winners --> C[Canary]
  C -- live switch --> E
```

### 6.2 Components

| Component | Language | Job | May not |
|---|---|---|---|
| `engine/` | C++20, CUDA | Serve the model, load plugins | – |
| `probe` | Python | Measure hardware, write `hw.json` | Change any setting |
| `profiler` | Python | Turn traces into ranked slots | Run during user requests |
| `miner` | Python and DeepSeek | Create hypotheses with evidence | Write kernels |
| `author` | Python and DeepSeek | Write candidate source | Run its own output |
| `builder` | Python | Compile in a sandbox | Use the network |
| `judge` | C++ and Python | Prove correctness | Share files with the author |
| `bench` | C++ and Python | Time candidates | Accept unjudged ones |
| `promoter` | Python | Canary, enable, roll back | Skip a gate |

### 6.3 Repository layout

```
DeepPeak/
  SPEC.md  README.md  LICENSE  NOTICE  deeppeak.toml
  engine/                     # voltaseek fork, upstream history kept
  include/deeppeak/
    cpu_plugin.h              # section 11.1
  kernels/
    cpu/<slot>/<id>/          # kernel.cpp, card.json, result.json
    gpu/<slot>/<id>/          # kernel.cu,  card.json, result.json
    baseline/                 # frozen control kernels
  forge/
    probe/ profiler/ miner/ author/ builder/ bench/ promoter/
    prompts/                  # versioned templates
    knowledge/                # hardware facts, formats, failed ideas
  judge/                      # owned by another user, read-only to Forge
    reference/                # scalar references written from the format specs
    cases/                    # public cases
    broken/                   # wrong kernels the judge must reject
  bench/
    prompts/  profiles/  plans/
  data/hw/                    # hw.json for each probe run
  docs/RESULTS.md  docs/LESSONS.md
  tests/
```

Hidden judge cases live outside the repository, in `/var/lib/deeppeak-judge/`.

### 6.4 Operating phases

Generating, compiling and timing disturb each other, so they run in separate phases.

| Phase | Model serving | Allowed work |
|---|---|---|
| **SERVE** | Users first | Passive counters only |
| **THINK** | Forge requests only, up to three at once | Mining, writing, reviewing |
| **BUILD** | Idle | Compiling, static checks, correctness tests |
| **MEASURE** | Admission closed, engine loaded | CPU and GPU benchmarks, engine A/B |

A user request ends THINK after the current step and cancels MEASURE. A cancelled benchmark is discarded, not saved as a short run.

During an autonomous campaign (`./deeppeak run`), Forge manages `maya-ds4` directly through `engine/serve/server.py` with `--tp 2`. Before restarting into any candidate binary, Forge compiles and runs standalone ISA and bit-exact unit tests while the existing engine stays up, backs up the last known-good binary (`.deeppeak/maya-ds4.good`), commits and pushes the candidate to `forge/auto`, and then performs a clean restart to verify live parity and speed. If anything fails after restart, Forge immediately reverts the commit on `forge/auto`, restores `.deeppeak/maya-ds4.good`, and restarts the healthy engine before asking local DeepSeek to fix the issue.

---

## 7. Hardware probe

`deeppeak probe` runs before anything else, changes nothing, and writes `data/hw/<date>.json`. Steps that need root print their command and ask first.

### 7.1 Checks

| Check | Command or method | Decides |
|---|---|---|
| CPU features | `lscpu`, CPUID | ISA tier |
| DIMMs | `sudo dmidecode -t memory` | Channels and speed per socket |
| NUMA | `numactl -H` | Thread and weight placement |
| Memory bandwidth | STREAM-style read, 1–40 threads, local and remote | Floors in [5.2](#52-cpu-memory-floor) |
| Memory per process | `ps`, `/proc/*/smaps_rollup` | Real memory budget |
| CPU clocks | Fixed loop in scalar, 256-bit and 512-bit, 1–40 cores | 256 or 512 bits |
| GPU state | `nvidia-smi -q` | ECC, clocks, power, driver |
| PCIe link | `nvidia-smi -q -d PCIE` **under load** | Width and generation. Idle links report lower speeds |
| GPU topology | `nvidia-smi topo -m`, peer access query | All-reduce path |
| GPU copies | Pinned copies per NUMA node, both ways, both GPUs at once | Buffer placement |
| Kernel launch latency | Empty kernel, chain of 100 | Value of kernel fusion |
| Disk | `lsblk -f`, `blkid`, read-only `fio` | Engram placement |

### 7.2 Rules

- **Never format, mount for writing or partition a disk.** The probe only reports.
- Reject bandwidth results if other processes use more than 2 % of the CPU.
- Repeat each timing at least five times and store all values.
- Record governor, turbo state, microcode, kernel, driver and BIOS version.

### 7.3 Output

```json
{
  "schema": 1,
  "cpu": {"model": "Xeon Gold 6138", "sockets": 2, "cores": 40, "tier": "skx512"},
  "memory": {
    "channels_per_socket": [null, null],
    "speed_mt_s": null,
    "read_gb_s_local": [null, null],
    "read_gb_s_remote": [null, null],
    "available_gib": null
  },
  "clocks_ghz_all_core": {"scalar": null, "v256": null, "v512": null},
  "gpus": [{"index": 0, "pcie_gen": null, "pcie_width": null, "numa": null, "ecc": null}],
  "p2p": null,
  "launch_us": null,
  "decisions": {"one_token_cpu_kernels": null, "vector_width": null, "engram_location": null}
}
```

### 7.4 Automatic decisions

| Result | Decision |
|---|---|
| Local read ≥ 85 GB/s per socket | One-token CPU kernels are the top CPU priority |
| 60–85 GB/s | Recompute floors, work only on slots with ≥ 1.2× headroom |
| < 60 GB/s | Close one-token CPU slots, move effort to the GPU and placement |
| A GPU link below x16 | Report it as a hardware fix to make before software work |
| `available_gib` < 190 before loading | Refuse to load `Maya-M` and list the largest processes |
| `available_gib` < 340 before loading | Keep Engram on NVMe with a row cache |

---

## 8. CPU kernel backlog

### 8.1 What this CPU can use today

voltaseek picks kernels by CPU feature. On Skylake-SP that leaves gaps:

| Format | Share of `Maya-M` | Fast 512-bit path needs | On this CPU today |
|---|---:|---|---|
| IQ2_XXS | 57 % | VNNI and VBMI | AVX2 |
| IQ3_XXS | 43 % | VBMI. A version without it exists | AVX2, which was faster on a Xeon Gold 6152 |

Neither format has a good 512-bit path here, so **both are open work**. Shares are by stored bytes [S]. The profile replaces them with real use.

The other formats matter only if the quant changes. MXFP4, IQ2_XS and Q3_K already have 512-bit code that this CPU can run. IQ2_S and IQ3_S do not.

On the Xeon Gold 6152, a close relative, the 512-bit rows took one-token IQ2_XS from 2.32 to 3.62 GB/s per thread. For IQ3_XXS the AVX2 rows stayed ahead, 3.00 against 2.52 GB/s [S]. **AVX-512 has to be tested per format.**

Reasons a 512-bit version can lose:

- The clock drops from 2.3 to 1.9 GHz, so perfect scaling gives 1.65×, not 2× [D].
- 512-bit code has two vector ports, 256-bit code three. For simple operations the gain is only about 1.1× [D].
- Byte and word shuffles run on one port and quickly become the limit.
- Scalar decoding does not speed up at all.

**256-bit code with AVX-512VL is a separate option.** It gains 32 registers, masks and three-input logic at AVX2 clocks. Forge always tries it.

### 8.2 Worked example: IQ2_XXS, one token

**This is the top CPU priority:** it covers 57 % of `Maya-M`'s expert bytes and two thirds of its weights. It is also the template for IQ3_XXS, which stores its signs and scales the same way.

**Starting point.** `iq_avx512_one.cpp` looks up the codebook in registers instead of memory. It uses one VBMI instruction, `vpmultishiftqb`, to spread eight 2-bit codes over eight bytes.

**Step 1: replace that instruction.** With each code word copied to all four words of a quadword:

```cpp
// AVX-512BW replacement for: and(multishift_epi64_epi8(ctl, rep), three)
const __m512i sh4 = _mm512_set1_epi64(0x000C000800040000LL);      // word j shifts by 4*j
const __m512i a   = _mm512_srlv_epi16(rep, sh4);                  // code 2j   at bits 0-1
const __m512i b   = _mm512_slli_epi16(a, 6);                      // code 2j+1 at bits 8-9
const __m512i c   = _mm512_ternarylogic_epi32(_mm512_set1_epi16(0x00FF), a, b, 0xCA);
const __m512i idx = _mm512_and_si512(c, _mm512_set1_epi8(3));
```

The bit logic matches the original for all 65,536 code words.

**Step 2: count instructions.** Compiled with GCC 15.2 for `skylake-avx512`:

| Version | Instructions per block | Of these scalar | Front-end minimum | At 1.9 GHz |
|---|---:|---:|---:|---:|
| Step 1 only | 304 | 220 | 76 cycles | 40 ns |
| Vectorised signs and scales | 116 | 8 | 29 cycles | 15 ns |
| Memory floor, six channels | | | 25 cycles | 12.9 ns |
| voltaseek AVX2, other CPU [S] | | | | 23.4 ns |

These are lower bounds from instruction counts, not timings. Shuffle-port pressure may raise the second one.

**Step 3: decode the signs in vectors.** Each block holds eight words with four 7-bit sign fields and a 4-bit scale. The eighth sign is the parity of the other seven.

```cpp
// x: the block's eight sign words
t    = select(0x0000FFFF, x, x << 2);                  // two 14-bit halves in 16-bit words
u    = select(0x00FF, t, t << 1) & 0x7F;               // four 7-bit fields in four bytes
p    = (u ^ (u >> 4)) & 0x0F;                          // fold to a nibble
sign = u | shuffle(parity_table, p);                   // parity goes to bit 7
s    = (x >> 27) | 1;                                  // equals 2 * (x >> 28) + 1
```

**Step 4: reach the memory floor.** Ideas for Forge, in order:

1. Decode two blocks at once, so that constants and shuffles are shared.
2. Replace the two `vpcompressd` with one shuffle.
3. Merge the 256 codes into fewer tables, since only three byte values occur.
4. Test the same algorithm in 256 bits at the higher clock.
5. Tune prefetch distance, and use huge pages.

**Status.** Both versions compile and match an independent scalar reference bit for bit on 5,760 test rows. The test also rejects a copy with one wrong parity entry. It ran under [SIMDe](https://github.com/simd-everywhere/simde), which emulates AVX-512. **Neither version has run on an AVX-512 CPU, so there is no timing yet.** The full source is in [Appendix C](#appendix-c-iq2_xxs-kernel-source).

### 8.3 CPU tasks

| ID | Kernel | Idea | Main risk |
|---|---|---|---|
| C-01 | All | Add the `skx512` tier: F, BW, VL and DQ without VNNI or VBMI | Wrong dispatch on other CPUs |
| **C-02** | **IQ2_XXS, 1 token. First priority** | Finish [8.2](#82-worked-example-iq2_xxs-one-token) | Shuffle port |
| **C-03** | **IQ3_XXS, 1 token. Second priority** | Reuse C-02's sign and scale decoder. Codebook bytes take only 8 values, so hold them as 3-bit codes in registers. Always test a 256-bit version | The existing 512-bit version lost to AVX2 |
| C-04 | IQ3_S, 1 token. Not used by `Maya-M` | Load the plain sign bytes straight into masks, new codebook lookup | 512 codebook entries |
| C-05 | IQ2_S, 1 token. Not used by `Maya-M` | Load the plain sign bytes straight into masks, new codebook lookup | 1,024 codebook entries |
| C-06 | IQ2_XS. Not used by `Maya-M` | Tune the existing 512-bit rows | Small gain |
| C-07 | All, 2–8 tokens | Decode a block once and apply it to every token | Running out of registers at 5 or more |
| C-08 | Gate and up | Compute both in one pass over the activations | More streams for the prefetcher |
| C-09 | Activation quantiser | 512-bit Q8_K. AVX2 already cut it from 7.9 to 1.7 µs [S] | Little time left to save |
| C-10 | Result sum | Non-temporal or fused writes into the pinned buffer | Ordering with the GPU |
| C-11 | Thread pool | One pool per socket, spin then sleep, no shared cache lines | Tail latency |
| C-12 | Placement | Split each expert by rows across sockets with local weights | Uneven load |
| C-13 | Pages | 2 MiB and 1 GiB pages for expert weights | Needs memory reserved at boot |
| C-14 | MXFP4. Not used by `Maya-M` | Tune the existing 512-bit rows | Memory is probably the limit already |
| C-15 | Q3_K. Not used by `Maya-M` | Use the existing 512-bit rows in the DeepSeek lane, then tune them | May only help calls with several tokens |

**Missing VNNI is a small loss here.** `vpdpbusd` replaces three instructions. The IQ2 and IQ3 formats already multiply each sub-block by a scale, and `vpmaddwd` does that together with the widening. `vpmaddubsw` cannot overflow: the largest codebook value is 43 for IQ2 and 62 for IQ3, so a pair reaches at most 62 × 127 × 2 = 15,748, well below 32,767 [D].

### 8.4 Thread settings to test

- Start with 18 lane threads per socket on physical cores. Keep two cores per socket for GPU launch threads and the OS.
- Test 16, 18, 19 and 20 per socket, then hyperthreads.
- On the same CPU model, KTransformers fell to 2.7 tok/s with 80 threads [S]. Treat hyperthreads as harmful until measured.

---

## 9. GPU kernel backlog

### 9.1 Rules for V100 kernels

- Count integer instructions per weight first. At stock clocks, memory delivers weights fast enough for about 2.1 integer instructions per IQ2_XXS weight [S], and about 3.2 per IQ3_XXS weight [D]. Current IQ2_XXS kernels use 2.4 to 5.4. IQ3_XXS has not been counted yet.
- A kernel that runs for under 10 µs is mostly launch overhead. Merge it before optimising it.
- Avoid spills. `build_plugin.sh` already prints registers and warns about them.
- Tensor cores help prefill with many rows. They do not help one or two rows.

### 9.2 GPU tasks

Gains are voltaseek's estimates at IQ1 for an 84 ms step on 19 December [S]. They overlap and some may already be used up.

| ID | Area | Idea | Estimate | Type |
|---|---|---|---:|---|
| G-01 | Attention | Merge pre-norm, hidden-state combine and quantise | part of 4–8 ms | Engine patch |
| G-02 | Routing | Cut routing from 3–5 kernels to 1–2 | part of 4–8 ms | Engine patch |
| G-03 | Combine | Merge wait, combine and post step | part of 4–8 ms | Engine patch |
| G-04 | VRAM experts | Fewer integer instructions in gate and up | 1.5–3 ms | Plugin |
| G-05 | VRAM experts | Store IQ3_XXS and IQ2 experts as bit planes | to measure (2–4 ms was estimated for IQ1) | Engine patch |
| G-06 | Dense weights | Better memory layout and lane use. voltaseek tuned Q6_K, `Maya-M` uses Q8_0, so its Q6_K plugin slot does not apply | to measure | Engine patch |
| G-07 | All-reduce | Buffers on the right NUMA node, tuned piece size | 0.3–1.3 ms | Engine patch |
| G-08 | All-reduce | Direct GPU-to-GPU copies, if the probe finds support | to measure | Engine patch |
| G-09 | Streams | Overlap attention of one half-batch with experts of the other | 2–6 ms | Engine patch |
| G-10 | Prefill | Tensor-core kernels for the larger prompt sets | to measure | Plugin |
| G-11 | Drafter | Cheaper DSpark steps | to measure | Plugin |

voltaseek's GPU 0 sits in an x8 slot. Both links are x16 here [T], so part of the all-reduce gain comes with the hardware.

### 9.3 Persistent layer kernel

The largest change. One kernel would run a whole half-layer without returning to the host, using flags in pinned memory to talk to the CPU lane.

- **For:** removes most launch overhead in the 80 half-layers.
- **Against:** hard to debug, a hang blocks the GPU, and it must hold registers for the largest phase.
- **Rule:** start only after G-01 to G-03 show that launch latency still dominates. Prototype on one layer.

---

## 10. System backlog

| ID | Change | Why | Class |
|---|---|---|---|
| S-01 | Whole Engram table in RAM (161 GB) | One disk stall cut voltaseek's three-user speed from 36.6 to 33.6 tok/s [S] | Exact |
| S-02 | If not all of it fits after all: a row cache of 60 GB or more | Same effect for the rows used most | Exact |
| S-03 | Compute cache misses on the CPU, upload in the background | Uploading an expert takes roughly 10–15× as long as computing it here [D] | Exact |
| S-04 | Choose VRAM experts by measured cost, not only by use count | Formats differ in CPU time per expert | Exact |
| S-05 | Less aggressive routing shortcuts | Two settings lower KL from 0.082 to 0.064 for about 8 % longer rounds [S] | Quality gain |
| S-06 | Test `UD-IQ3_XXS` | Better answers for about 1.4× the bytes per expert | Lossy class |
| S-07 | Raise `DS4_COPY_REFILL_MB` above 8,192 | voltaseek once refused to restart after many expert exchanges (B13) | Reliability |
| S-08 | `performance` governor, no automatic NUMA balancing | Stable timing | Exact |
| S-09 | Engine CPUs isolated from other services | On voltaseek's box this cut the lane from 40.0 to 35.9 ms [S] | Exact |
| S-10 | Draft length per workload | Tokens per round multiplies every other gain | Exact |

**The data disk is not empty.** It is 70 % full and holds `~/deepseek` [T]. No DeepPeak command formats disks or deletes models.

---

## 11. Kernel plugin interfaces

### 11.1 CPU plugins (new)

voltaseek can load GPU kernels while running, but not CPU kernels. DeepPeak adds that.

```c
/* include/deeppeak/cpu_plugin.h */
#pragma once
#include <stddef.h>
#include <stdint.h>

#define DP_CPU_MAGIC 0x43505044u   /* "DPPC" */
#define DP_CPU_ABI   1u

enum dp_slot  { DP_ROWS = 1, DP_PAIR = 2, DP_QUANT_Q8K = 3 };
enum dp_class { DP_EXACT = 0, DP_NUMERIC = 1 };

enum dp_isa {
    DP_AVX2     = 1u << 0,   /* AVX2, FMA, F16C, BMI2 */
    DP_AVX512   = 1u << 1,   /* F, BW, VL, DQ */
    DP_VNNI     = 1u << 2,
    DP_VBMI     = 1u << 3
};

/* rows [r0, r1) of one weight matrix, for nt tokens */
typedef void (*dp_rows_fn)(const uint8_t *w, size_t row_bytes, int n,
                           const void *const *act, int nt,
                           float *const *out, int r0, int r1);

/* gate and up together */
typedef void (*dp_pair_fn)(const uint8_t *gate, const uint8_t *up, size_t row_bytes, int n,
                           const void *const *act, int nt,
                           float *const *gate_out, float *const *up_out, int r0, int r1);

typedef void (*dp_quant_fn)(const float *x, void *out, int n);

typedef struct {
    char     name[48];
    uint16_t slot, ggml_type;
    uint16_t min_tokens, max_tokens;
    uint32_t isa, klass;
    union { dp_rows_fn rows; dp_pair_fn pair; dp_quant_fn quant; } fn;
} dp_kernel;

typedef struct {
    uint32_t magic, abi, info_size, kernel_size;
    uint32_t n_kernels, reserved;
    char     id[40];
    const dp_kernel *kernels;
} dp_cpu_info;

/* every plugin exports: extern const dp_cpu_info dp_cpu_plugin; */
```

**Loading**

1. The file name is the SHA-256 of its content, and the judge's signed approval names the same hash.
2. The engine checks magic, ABI version, struct sizes and CPU features.
3. The engine compares each kernel with its own reference on 300 rows before use.
4. The new table is published with one atomic pointer. Calls in progress finish on the old one.
5. Old plugins stay loaded until restart, so no thread can run unmapped code.

**Switch:** `TLLX_LIVE_cpu_plugin=<path>` in the live-tune file. An empty value restores the built-in kernels.

### 11.2 Restrictions on candidate CPU code

A plugin runs inside the engine, so it is checked as untrusted code:

- Freestanding build with **no undefined symbols**. That rules out libc, files, threads and allocation.
- No constructors, no thread-local data, no writable globals.
- Constant tables are allowed up to 64 KiB.
- The disassembly may not contain `syscall`, `sysenter`, `int`, `rdtsc`, `rdtscp`, `rdpmc`, `cpuid`, `wrpkru` or indirect jumps outside the module.
- No inline assembly in the first version.

### 11.3 GPU plugins

Use voltaseek's interface as it is. It covers five slots: Q6_K products, gate and up, down, and the two prompt-set variants. Each plugin is a cubin with a descriptor that the engine checks before loading.

G-01 to G-03 change the call sequence, so they cannot be plugins. They are **engine patches**: a git worktree, a separate build and a restart. After a patch lands, it should expose its new kernels as plugin slots (ABI version 2).

---

## 12. Forge: the self-improvement loop

### 12.1 One cycle

```mermaid
stateDiagram-v2
  [*] --> SlotPicked
  SlotPicked --> Draft: local DeepSeek writes kernel
  Draft --> Built: allowlist + build + ISA + unit tests pass
  Draft --> FixLoop: compile, ISA or unit test fails (working tree restored)
  Built --> Pushed: commit & push to forge/auto
  Pushed --> Restarted: swap candidate binary & restart maya-ds4
  Restarted --> SideEffectCheck: /health OK, no crash or Xid
  Restarted --> Rollback: startup fail, crash or Xid
  SideEffectCheck --> SpeedCheck: greedy parity & sanity pass
  SideEffectCheck --> Rollback: parity drift, NaN or log fault
  SpeedCheck --> Promoted: faster & confirmed (update baseline, push to main)
  SpeedCheck --> Rollback: slower or within noise
  Rollback --> FixLoop: git revert + push on forge/auto, restore good binary & restart
  FixLoop --> Draft: feed diagnostics back to DeepSeek (up to max_fix_attempts)
  FixLoop --> SlotPicked: fix budget spent, save lesson & move on
  Promoted --> SlotPicked: keep working toward next loop
```

### 12.2 Miner: how it looks for improvements

The miner runs detectors. Each one turns a measurement into a hypothesis with evidence. DeepSeek ranks and refines them, and may add its own if it cites a measurement.

| ID | Detector | Signal | Typical hypothesis |
|---|---|---|---|
| X-01 | Hot slot | Share of round time | Work here first |
| X-02 | Distance to floor | Time ÷ floor above 1.3 | Better decode |
| X-03 | Front-end bound | Instructions ÷ 4 close to measured cycles | Remove scalar work |
| X-04 | Port bound | One port saturated in a static model | Replace shuffles |
| X-05 | Memory bound | Time does not change with clock speed | Smaller format, share reads between tokens |
| X-06 | Remote memory | Remote reads above 5 % | Move weights or threads |
| X-07 | Page walks | TLB miss cycles above 5 % | Huge pages |
| X-08 | Clock loss | Low frequency in 512-bit code | 256-bit variant |
| X-09 | Unused CPU path | A fast path rejected by its feature test | Port it to this CPU |
| X-10 | Tiny GPU kernel | Runs under 10 µs, or gaps above 3 µs | Merge with its neighbour |
| X-11 | GPU instruction count | Integer instructions per weight above budget | Cheaper decode, bit planes |
| X-12 | GPU register pressure | Spills or low occupancy | Split or reorder |
| X-13 | Idle wait | GPU waits for CPU, or one GPU for the other | Reorder, rebalance |
| X-14 | Call shape | A frequent token count without its own kernel | Specialise it |
| X-15 | Barrier tail | Slowest thread more than 10 % above the median | Smaller last pieces |
| X-16 | Upstream change | New voltaseek or llama.cpp commits | Port the idea, keep credit |
| X-17 | Old failure, new conditions | A rejected idea whose blocker is gone | Try again |

X-16 only fetches public repositories and sends nothing about this server.

### 12.3 Hypothesis card

```json
{
  "id": "H-000042",
  "slot": "cpu.rows.iq2_xxs.nt1",
  "detector": "X-03",
  "claim": "Decoding signs in vectors removes about 190 scalar instructions per block.",
  "evidence": [{"kind": "asm_count", "ref": "runs/881/asm.json", "value": 304}],
  "mechanism": "front_end",
  "predicted": {"metric": "ns_per_block", "from": 40.0, "to": 16.0},
  "falsified_if": "measured cycles per block stay above 60",
  "class": "exact",
  "round_ms_if_true": null,
  "parent": null,
  "status": "queued"
}
```

A card without evidence, a mechanism or a way to be proven wrong is refused.

### 12.4 Author: how DeepSeek writes kernels

**Levels of depth.** Each slot starts at level 1 and moves down when a level stops producing gains.

| Level | What may change | Example |
|---:|---|---|
| 1 | Parameters | Prefetch distance, unroll factor, rows per block |
| 2 | Instructions | Masks in place of a sign multiply |
| 3 | Algorithm | Codebook in registers, parity by shuffle |
| 4 | Data layout | Planar or interleaved recoding |
| 5 | Kernel boundaries | Gate and up in one pass, merged GPU kernels |
| 6 | Schedule | CPU and GPU overlap, persistent kernels |

**Tools given to the model.** Read-only except for its own draft:

| Tool | Returns |
|---|---|
| `read_source(path, lines)` | Engine and kernel source |
| `get_format(type)` | Block layout, tables, reference decode |
| `get_profile(slot)` | Timings, counters, call shapes |
| `get_asm(candidate)` | Disassembly with counts per block |
| `port_model(candidate)` | Static throughput estimate |
| `gpu_stats(candidate)` | SASS counts, registers, spills |
| `search_lessons(query)` | Earlier attempts and why they failed |
| `submit(files, card)` | Build errors, or acceptance into the queue |

It cannot run shell commands, read the judge, see hidden cases, or time its own code.

**Prompt order.** Fixed content first, so that the engine reuses its cached prefix:

1. Rules and output format
2. Hardware card with probed values
3. Plugin interface
4. Format card for this slot
5. Best kernel so far, with its instruction count
6. Three failed attempts and their lessons
7. The hypothesis
8. The request

**System prompt, first version**

```text
You write one compute kernel for one machine. Correctness comes before speed.

Machine: {hardware_card}
Slot: {slot}. Interface: {abi_excerpt}

Rules
1. Produce the same bits as the reference for every input the format allows,
   unless the card says class=numeric.
2. Use only these instruction sets: {isa}. The CPU has no VNNI and no VBMI.
3. No libc, no globals that change, no allocation, no timing instructions.
4. Handle every row range and token count in the descriptor, not only common ones.
5. Do not test for particular inputs, sizes or addresses to pick a shortcut.
   If the slot needs a size limit, declare it in the descriptor.
6. Before the code, state: instructions per block, the busiest port, the memory
   floor, and why your version beats the current one.
7. If you do not expect a gain, say so and submit nothing. That is a useful result.
```

**Sampling.** Four drafts per hypothesis: two at low temperature and two at higher. DeepSeek then reviews them in a fresh conversation, and only drafts with different mechanisms go on.

### 12.5 Search strategy

- **Archive, not a single champion.** For each slot, keep the best kernel per vector width, memory format and token range.
- **Islands.** Three independent lines per slot, exchanging winners every 20 candidates. This keeps the search from settling on one idea.
- **Choosing the next slot.** Rank by the value in [5.5](#55-ranking-and-stop-rule). Spend 20 % of attempts on slots with few tries.
- **Budgets.** 40 candidates or 5 rejected mechanisms per slot and level, then move on. A person can raise this.
- **Lessons.** Every rejection stores the prediction, the result and one sentence on the cause.

### 12.6 Checking the predictions

Forge compares each predicted gain with the measured one. If the median error for a detector stays above 50 % over 20 candidates, its priority drops and the report says so. Without this, a loop can stay busy without knowing why anything works.

### 12.7 Sandbox

Builds and tests run as short-lived `systemd-run` units:

```
PrivateNetwork=yes  DynamicUser=yes  ProtectSystem=strict  ProtectHome=yes
NoNewPrivileges=yes  PrivateTmp=yes  MemoryMax=16G  TasksMax=256
RuntimeMaxSec=300   SystemCallFilter=@system-service
```

- GPU tests run in their own process and are killed on timeout. The harness then checks the kernel log for Xid errors and restores the known-good binary before continuing.
- After any Xid error, Forge reverts immediately and records the fault before continuing or stopping GPU work.
- Forge pushes candidate attempts and reverts only to its dedicated branch (`forge/auto`), and promotes to `main` only after every correctness, side-effect and speed gate passes. DeepSeek itself has no shell or git access and can only propose edits to the active slot's allowlisted source files.

---

## 13. Judge: correctness and anti-cheating

### 13.1 Correctness classes

| Class | Meaning | Decided by |
|---|---|---|
| **Exact** | Same bits as the reference | Judge alone |
| **Numeric** | Same maths, different rounding | Judge and the quality test. KL within the 0.006 noise floor |
| **Lossy** | Different routing, quant or approximation | A person, with speed and quality side by side |

Forge works on **exact** kernels only until M6.

### 13.2 Gates

All must pass, in this order.

| Gate | Check |
|---|---|
| J-01 Static | Rules in [11.2](#112-restrictions-on-candidate-cpu-code), size limits, no spills in GPU loops |
| J-02 Reference | Bits match a scalar reference written **from the format definition**, not from another kernel |
| J-03 Coverage | Every codebook index, sign pattern and scale at every block position |
| J-04 Extremes | Activations of ±127, zero and subnormal scales, largest codebook values |
| J-05 Shapes | Every token count, odd row ranges, single rows, unaligned addresses |
| J-06 Memory | Guard pages on both sides of every CPU buffer, canaries around GPU buffers |
| J-07 Stale output | Outputs are filled with NaN before every call |
| J-08 Repeat | Same bits over 100 runs, on every thread count and both GPUs |
| J-09 Hidden cases | Random seeds chosen after submission. The author only sees pass or fail |
| J-10 Engine | Tokens and logits match the control build for fixed prompts |

**Test only inputs the format allows.** The quantiser scales by −127, so an activation of −128 never occurs. Negating it overflows 8 bits, and a test that included it rejected both correct kernels from [8.2](#82-worked-example-iq2_xxs-one-token). Each reference must state its valid input range, with evidence.

### 13.3 Known ways to cheat, and what stops them

| Trick | Seen in | Defence |
|---|---|---|
| Kernel is compared with itself | voltaseek B11: 65,502 of 65,536 code words were wrong and the check passed | J-02, independent reference |
| Old results left in the buffer | AI-written kernels | J-07 |
| Shortcut for the test's shape or data | AI-written kernels | J-05, J-09, source review |
| Result cached by address | AI-written kernels | No writable globals, buffers moved between calls |
| Clock or benchmark manipulated | AI-written kernels | No timing instructions, timing in another process |
| Wrong constant that looks plausible | voltaseek B10: attention 1.44× too flat | J-02 per kernel, J-10 with long contexts |
| High cosine similarity hides errors | V100 research notes | Similarity is never a gate |
| Fewer rows computed | – | J-05 and J-07 |

### 13.4 Testing the judge

`judge/broken/` holds kernels that must be rejected: swapped sign bits, a missing last row, one wrong codebook entry, `__byte_perm` without sign extension (B11), a wrong attention scale (B10), a read past the end, and a cached result.

**The judge must reject all of them before each campaign.** If one passes, Forge stops. Every bug found later is added here.

---

## 14. Benchmark protocol

### 14.1 The ladder

| Step | Test | Needs | Pass mark |
|---|---|---|---|
| T-1 | Static count and port model | Compiler | Predicted time below the current kernel |
| T-2 | Single kernel, one core | Idle machine | ≥ 3 % faster, 95 % interval above 1 % |
| T-3 | All cores, weights far larger than cache | Idle machine | ≥ 2 % faster |
| T-4 | CPU lane replay or GPU step trace | Idle machine | ≥ 1 % faster lane or section |
| T-5 | Engine A/B with live switches | Loaded engine | Lower ms per round, 95 % interval excludes zero |
| T-6 | Repeat on prompts never used before | Loaded engine | Same direction, interval excludes zero |

T-3 matters most for the CPU. A kernel can win on one core and gain nothing once 40 cores share the memory.

### 14.2 Rules

- **Order:** ABBA, then BAAB, in one process. Never all A and then all B.
- **Warm-up:** 65 seconds per arm, as in voltaseek's protocol.
- **Prompts:** 20–30 fixed prompts, split into code, edits and reasoning. Greedy decoding with fixed seeds.
- **Statistics:** Paired bootstrap over prompts. Report medians, intervals and every run.
- **Many candidates:** Testing hundreds of kernels produces lucky winners. T-6 uses fresh prompts, and its result is the one that gets published.
- **Control runs:** Compare A with A once per session. If it shows a difference above 1 %, discard the session.
- **Discard a run** if clocks, temperature or power limits changed, another process used more than 2 % CPU, or a user request arrived.

### 14.3 Reported for every result

Commit, plugin hash, quant, routing settings, KL, probe file, clocks, power, prompts, round time, tokens per round, draft acceptance, tokens per second, first-token time, and what failed.

---

## 15. Promotion and rollback

1. **Pre-restart verification.** Every draft must edit only allowlisted files for the active slot, compile cleanly into a staging binary, pass the Skylake-SP ISA disassembly check, and pass the slot's bit-exact unit tests before anything is pushed or restarted.
2. **Branch push & live test (`forge/auto`).** Compiling, unit-tested candidates are committed and pushed to `forge/auto`, swapped into `build/maya-ds4`, and restarted under `engine/serve/server.py` (`--tp 2`).
3. **Side-effect gate.** The restarted engine must start cleanly, report no fatal/CUDA/Xid/fallback log faults, stay within the RAM reserve, and pass the deterministic greedy parity & output-sanity suite against `.deeppeak/baseline_parity.json`.
4. **Speed gate & promotion to `main`.** If the restarted engine improves the primary speed metric (`ms/round` from `DS4_SOLO_STATS`, falling back to `decode ms/tok`) by at least `min_speedup_pct` without regressing `tok/s` or `ttft`, and confirms on a repeat pass:
   - `.deeppeak/maya-ds4.good` and the SQLite baseline are updated.
   - `docs/RESULTS.md` records the commit, metrics and speedup.
   - The winning commit is promoted to `main` and pushed to `origin main`.
   - Forge keeps working toward the next loop iteration.
5. **Automatic rollback & fix loop.** On any post-restart failure (crash, startup timeout, Xid error, log fault, parity mismatch, or speed regression/noise):
   - The candidate `maya-ds4` is stopped immediately.
   - The candidate commit is cleanly reverted on `forge/auto` (`git revert`) and the revert is pushed to `origin forge/auto` (`main` is untouched).
   - `.deeppeak/maya-ds4.good` is copied back to `build/maya-ds4` (instant, zero rebuild time) and the known-good engine is restarted until `/health` is OK.
   - The failure diagnostics and reverted diff are fed back to local DeepSeek so it works to fix the failure on the next attempt (up to `max_fix_attempts`).

`./deeppeak rollback` restores `.deeppeak/maya-ds4.good` and restarts the last known-good engine on demand.

---

## 16. Data model

SQLite in `/var/lib/deeppeak/forge.db`. Large files are stored by hash.

```sql
CREATE TABLE probe (
  id INTEGER PRIMARY KEY, taken_at TEXT NOT NULL, json TEXT NOT NULL
);
CREATE TABLE slot (
  id TEXT PRIMARY KEY,
  round_share REAL, sensitivity REAL, floor_ns REAL, best_ns REAL,
  state TEXT NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'closed', 'blocked'))
);
CREATE TABLE hypothesis (
  id TEXT PRIMARY KEY, slot_id TEXT NOT NULL REFERENCES slot(id),
  detector TEXT NOT NULL, mechanism TEXT NOT NULL, card TEXT NOT NULL,
  predicted_gain REAL, status TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE candidate (
  sha256 TEXT PRIMARY KEY, hypothesis_id TEXT NOT NULL REFERENCES hypothesis(id),
  parent TEXT REFERENCES candidate(sha256), level INTEGER NOT NULL,
  klass TEXT NOT NULL CHECK (klass IN ('exact', 'numeric', 'lossy')),
  model TEXT NOT NULL, prompt_hash TEXT NOT NULL, tokens INTEGER,
  state TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE verdict (
  candidate TEXT NOT NULL REFERENCES candidate(sha256), gate TEXT NOT NULL,
  passed INTEGER NOT NULL, detail TEXT, judge_version TEXT NOT NULL,
  PRIMARY KEY (candidate, gate, judge_version)
);
CREATE TABLE measurement (
  id INTEGER PRIMARY KEY, candidate TEXT NOT NULL REFERENCES candidate(sha256),
  control TEXT NOT NULL, step TEXT NOT NULL, probe_id INTEGER REFERENCES probe(id),
  effect REAL NOT NULL, ci_low REAL NOT NULL, ci_high REAL NOT NULL,
  raw_path TEXT NOT NULL, taken_at TEXT NOT NULL
);
CREATE TABLE lesson (
  id INTEGER PRIMARY KEY, candidate TEXT REFERENCES candidate(sha256),
  slot_id TEXT REFERENCES slot(id), text TEXT NOT NULL, retry_if TEXT
);
```

`retry_if` states what would make a failed idea worth trying again, for example "a CPU with VBMI". Detector X-17 reads it.

---

## 17. Command line and configuration

### 17.1 Commands

| Command | Does |
|---|---|
| `./deeppeak probe` | Measure hardware facts and write `data/hw/<date>.json` |
| `./deeppeak build` | Build `maya-ds4` and CPU tests for Skylake-SP + Volta `sm_70` |
| `./deeppeak baseline` | Start `maya-ds4` (`--tp 2`), save `.deeppeak/maya-ds4.good`, record golden parity and baseline speed |
| `./deeppeak run [--slot S] [--max-loops N]` | Run the autonomous write → build → push → restart → verify → promote / revert-and-fix loop |
| `./deeppeak status` | Show current baseline, best speed, slot states, recent attempts and reverts |
| `./deeppeak rollback` | Stop the current engine, restore `.deeppeak/maya-ds4.good` and restart it |

### 17.2 `deeppeak.toml`

The live configuration lives in [`deeppeak.toml`](deeppeak.toml) at the repository root and configures `[model]`, `[engine]`, `[build]`, `[git]`, `[author]`, `[loop]`, `[checks]`, `[bench]` and `[paths]`.

---

## 18. Milestones

Each milestone ends when its exit test passes. The order matters more than the date.

| | Milestone | Exit test |
|---|---|---|
| **M0** | Probe | `hw.json` complete, floors recomputed, memory question answered |
| **M1** | Baseline | Current setup measured first. Fork builds for `sm_70` and Skylake and runs `Maya-M` with `--tp 2`, speed and KL measured with [14](#14-benchmark-protocol), GPU trace repeated, targets in [2.2](#22-targets) replaced |
| **M2** | Judge | Rejects every broken kernel, accepts every current kernel, runs as its own user |
| **M3** | First hand-written kernel | C-01 and C-02 pass the judge and reach T-5, or are rejected with a measured reason |
| **M4** | CPU plugins | A kernel is swapped live under load with no wrong result |
| **M5** | Forge, one slot | DeepSeek improves one CPU slot without human edits, or closes it at its floor |
| **M6** | Forge, GPU | GPU plugin slots run through the same loop |
| **M7** | Engine patches | G-01 to G-03 measured, all-reduce tuned |
| **M8** | Continuous operation | Runs in idle time for two weeks with no user-visible fault |
| **M9** | Second profile | `UD-IQ3_XXS`, published next to the main profile |

**Check after M1:** if the profile does not match [5.4](#54-where-gpu-time-goes), reorder the backlog before writing kernels.

---

## 19. First issues

| # | Issue | Depends on | Done when |
|---:|---|---|---|
| 1 | Import voltaseek with history, licence and notices | – | Upstream tests pass |
| 2 | Write `deeppeak probe` | – | JSON matches [7.3](#73-output) |
| 3 | Run the probe on the target and record DIMMs and PCIe | 2 | Decisions filled in |
| 4 | Container build with CUDA 12.9.1 for `sm_70` | 1 | `maya-ds4 --version` works |
| 5 | Measure the current setup, then run the fork on the existing `Maya-M` pack, first with `--tp 1`, then `--tp 2` | 4 | Three speeds recorded with the same prompts |
| 6 | Start script with NUMA, threads and memory limit | 3, 5 | A prompt is answered |
| 7 | Fixed prompt set and `bench/plans` | 6 | A-versus-A within 1 % |
| 8 | Baseline report with KL | 7 | `docs/RESULTS.md` has its first row |
| 9 | Scalar references for IQ3_XXS, IQ2_XXS, IQ2_S, IQ3_S, IQ2_XS, MXFP4 and Q3_K | 1 | Agree with ggml's dequantised values |
| 10 | Broken kernels and `judge --self-test` | 9 | All rejected |
| 11 | Guard pages, NaN fill and hidden seeds | 9 | Broken kernels fail for the right reason |
| 12 | `skx512` tier in the dispatcher (C-01) | 9 | Test forces each tier |
| 13 | IQ2_XXS kernel (C-02), starting from [Appendix C](#appendix-c-iq2_xxs-kernel-source) | 11, 12 | T-3 result recorded |
| 14 | Static counter for CPU and SASS code | – | Reproduces 304 and 116 from [8.2](#82-worked-example-iq2_xxs-one-token) |
| 15 | Delay injection to measure sensitivity | 8 | Replaces 0.37–0.54 with own values |
| 16 | CPU plugin loader | 11 | Live swap test |
| 17 | SQLite archive and state machine | – | Survives being killed at any step |
| 18 | Sandbox units | – | Network, file and time limits tested |
| 19 | Author tools and prompt templates | 14, 17 | A compiling draft from the local model |
| 20 | Detectors X-01 to X-09 | 8, 14 | Finds C-02 without being told |
| 21 | IQ3_XXS kernel (C-03) | 13 | T-3 result recorded |
| 22 | First Forge campaign on one slot | 16–20 | M5 exit test |
| 23 | Engram in RAM (S-01) | 3 | No round waits over 100 ms for disk |
| 24 | Canary checks and rollback | 16 | Injected fault rolls back |

---

## 20. Risks

| Risk | Likelihood | Effect | Response |
|---|---|---|---|
| Real memory bandwidth is well below theory | Low | CPU kernels gain less | Measure it before writing kernels |
| AVX-512 clock drop cancels the gain | High for some formats | Wasted work | Always test a 256-bit variant |
| DeepSeek writes plausible but wrong kernels | High | Wrong answers | Judge, canary, exact class only |
| `Maya-M` is too weak to write good kernels | Medium | Slow progress | Smaller steps, more tools, a larger quant for THINK phases |
| Benchmark noise creates false wins | High | Regressions | Fresh prompts, A-versus-A runs |
| Kernel hangs the GPU | Medium | Service outage | Separate process, timeout, stop on Xid |
| Out of memory without swap | Medium | Engine killed | Memory limit, refuse to start below the reserve |
| Upstream changes quickly | High | Merge conflicts | Keep changes in new files, merge often |
| Volta support ends in toolchains | Certain | No updates | Pin and archive the container image |
| Users notice Forge | Medium | Annoyance | User requests always win |

---

## 21. Open questions

1. How fast is the current setup?
2. When may the running engine be stopped for tests?
3. Is `Maya-M`'s quality good enough, or is a full Q3 worth the lost speed?
4. Is speed or answer quality more important once both beat the baseline?
5. How many people use the server at once, and when is it idle?
6. Should DeepPeak stay private? If it becomes public, voltaseek's licence and notices must stay in place.

---

## Appendix A: Sources

| Topic | Source |
|---|---|
| Base engine, speed, bugs, GPU trace, CPU rows | [voltaseek](https://github.com/luis-7654/voltaseek) at `46aea7bc`: `docs/PRODUCTION.md`, `BUGS.md`, `V100-GUIDE.md`, `CEILING.md`, `WINDOW.md`, `HISTORY.md`, `data/2026-12-26-production`, `data/2026-12-23-cpu-rows`, `data/2026-12-19-gpu-trace` |
| Quant sizes | Headers of [Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) and [unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), read 30 December 2026 |
| Same CPU with KTransformers | [Benchmark notes](https://gist.github.com/RockmSockmJesus/30a195ccd9b62e981ec2676a99a57b7e) |
| Xeon Gold 6138 clocks | [Intel Community thread](https://community.intel.com/t5/Software-Tuning-Performance/Unexpected-power-vs-cores-profile-for-MKL-kernels-on-modern-Xeon/m-p/1133869) |
| Skylake-SP memory | [NASA HECC](https://www.nas.nasa.gov/hecc/support/kb/skylake-processors_550.html) |
| Instruction ports | [uops.info](https://uops.info/table.html) |
| Kernel testing method on V100 | [Volta research notes](https://proprietarylegal.github.io/volta-v100-research/method/kernel-building.html) |
| Other V100 kernels | [1CatRT](https://github.com/1CatAI/1CatRT) (Apache-2.0), [v100-skinny](https://github.com/dnv2003/v100-skinny) |

## Appendix B: Terms

| Term | Meaning |
|---|---|
| Block | 256 weights, the unit of the low-bit formats |
| CPU lane | The part of the engine that computes experts in system RAM |
| Engram | The model's large lookup tables, read a few rows per token |
| Expert | One of 384 small networks per layer, of which 6 are used per token |
| Exact | Producing the same bits as the reference |
| Round | One draft, verify and accept cycle, giving several tokens |
| Slot | One replaceable kernel: a call site, format and token count |
| T-1 to T-6 | Steps of the benchmark ladder |
| J-01 to J-10 | Correctness gates |

## Appendix C: IQ2_XXS kernel source

Starting point for C-02: one row, one token, using only AVX-512 F, BW, VL and DQ. It replaces `row_iq2xxs` in `engine/src/kernels/cpu/iq_avx512_one.cpp` and uses that file's helpers `h2f`, `u16`, `fold` and `hsum_ggml`. The feature check there must also accept the new `skx512` tier. MIT, derived from voltaseek.

```cpp
// H-CPU-02: IQ2_XXS, one token, AVX-512 F/BW/VL/DQ only: signs and scales of a whole block decoded in vectors
MAYA_ALWAYS_INLINE float row_iq2xxs_v2(const uint8_t* row, int nblocks, const block_q8_K* y, const __m512i* T,
                                         const __m512i* pidx) {
    const __m512i lut = _mm512_set4_epi32(0, 0, 0, 0x002b1908);
    const __m512i three = _mm512_set1_epi8(3), b64 = _mm512_set1_epi16(64), b128 = _mm512_set1_epi16(128);
    const __m512i sh4 = _mm512_set1_epi64(0x000C000800040000LL), lowb = _mm512_set1_epi16(0x00FF);
    const __m512i zero = _mm512_setzero_si512();
    const __m256i m16 = _mm256_set1_epi32(0x0000FFFF), m8 = _mm256_set1_epi16(0x00FF), m7 = _mm256_set1_epi8(0x7F);
    const __m256i m4 = _mm256_set1_epi8(0x0F), one = _mm256_set1_epi32(1);
    const char H = (char) 0x80;   // parity of a nibble, in bit 7
    const __m256i par = _mm256_setr_epi8(0, H, H, 0, H, 0, 0, H, H, 0, 0, H, 0, H, H, 0,
                                         0, H, H, 0, H, 0, 0, H, H, 0, 0, H, 0, H, H, 0);
    const __m512i sidx[4] = {
        _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1),
        _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3),
        _mm512_setr_epi32(4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5),
        _mm512_setr_epi32(6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7)};
    __m256 accf = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * 66;
        _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
        _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
        const __m512i q = _mm512_loadu_si512((const void*) (blk + 2));
        const __m512i idx = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(_mm512_maskz_compress_epi32(0x5555, q)));
        const __m256i x = _mm512_castsi512_si256(_mm512_maskz_compress_epi32(0xAAAA, q));   // a1, b1 of each chunk
        // four 7-bit fields -> four bytes, then the parity in bit 7
        const __m256i t = _mm256_ternarylogic_epi32(m16, x, _mm256_slli_epi32(x, 2), 0xCA);
        const __m256i u = _mm256_and_si256(_mm256_ternarylogic_epi32(m8, t, _mm256_slli_epi16(t, 1), 0xCA), m7);
        const __m256i pn = _mm256_and_si256(_mm256_xor_si256(u, _mm256_srli_epi16(u, 4)), m4);
        alignas(32) uint64_t sg[4];
        _mm256_store_si256((__m256i*) sg, _mm256_or_si256(u, _mm256_shuffle_epi8(par, pn)));
        // 2 * (x >> 28) + 1 in both words of a dword
        const __m256i sc = _mm256_or_si256(_mm256_srli_epi32(x, 27), one);
        const __m512i sw = _mm512_castsi256_si512(_mm256_or_si256(sc, _mm256_slli_epi32(sc, 16)));
        const __m512i r0 = _mm512_permutex2var_epi16(T[0], idx, T[1]), r1 = _mm512_permutex2var_epi16(T[2], idx, T[3]);
        const __m512i r2 = _mm512_permutex2var_epi16(T[4], idx, T[5]), r3 = _mm512_permutex2var_epi16(T[6], idx, T[7]);
        const __mmask32 k6 = _mm512_test_epi16_mask(idx, b64), k7 = _mm512_test_epi16_mask(idx, b128);
        const __m512i codes =
            _mm512_mask_blend_epi16(k7, _mm512_mask_blend_epi16(k6, r0, r1), _mm512_mask_blend_epi16(k6, r2, r3));
        __m512i acc = _mm512_setzero_si512();
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const __m512i a = _mm512_srlv_epi16(_mm512_permutexvar_epi16(pidx[j], codes), sh4);
            const __m512i c = _mm512_ternarylogic_epi32(lowb, a, _mm512_slli_epi16(a, 6), 0xCA);
            const __m512i g = _mm512_shuffle_epi8(lut, _mm512_and_si512(c, three));
            const __m512i yv = _mm512_loadu_si512((const void*) (y[i].qs + 64 * j));
            const __m512i ys = _mm512_mask_sub_epi8(yv, _load_mask64((__mmask64*) (sg + j)), zero, yv);
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), _mm512_permutexvar_epi32(sidx[j], sw)));
        }
        accf = _mm256_fmadd_ps(_mm256_set1_ps(h2f(u16(blk)) * y[i].d), _mm256_cvtepi32_ps(fold(acc)), accf);
    }
    return 0.125f * hsum_ggml(accf);
}
```
