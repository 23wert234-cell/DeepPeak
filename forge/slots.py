"""Optimization slot catalog for DeepPeak (Maya-M on 2x Xeon Gold 6138 + 2x Tesla V100 sm_70)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class UnitTestSpec:
    name: str
    binary: str
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class FileSlice:
    path: str
    start_line: int = 1
    end_line: int = 0  # 0 = full file


@dataclass(frozen=True)
class SlotSpec:
    id: str
    title: str
    kind: str  # "cpu" or "gpu"
    priority: int
    editable_files: tuple[str, ...]
    context_slices: tuple[FileSlice, ...]
    build_targets: tuple[str, ...]
    unit_tests: tuple[UnitTestSpec, ...]
    isa_check_globs: tuple[str, ...]
    hardware_brief: str
    starter_guidance: str
    parity_mode: str = "exact"


SKYLAKE_BRIEF = (
    "Target CPU: 2x Intel Xeon Gold 6138 (Skylake-SP, 40 physical cores / 80 threads, 12 DDR4-2666 channels). "
    "Supported SIMD: AVX2, FMA, F16C, BMI2, AVX-512 F, CD, BW, DQ, VL. "
    "UNSUPPORTED (will SIGILL — NEVER use): AVX-512 VNNI (vpdpbusd/vpdpwssd), VBMI (vpmultishiftqb/vpermb), "
    "VBMI2, BITALG (vpshufbitqmb), VPOPCNTDQ (vpopcntd/q), BF16, AMX. "
    "Skylake-SP all-core turbo: 2.7 GHz scalar, 2.3 GHz AVX2 / 256-bit AVX-512VL, 1.9 GHz 512-bit ZMM. "
    "A 512-bit kernel must beat AVX2 enough to overcome the 2.3->1.9 GHz clock drop; 256-bit AVX-512VL keeps 2.3 GHz "
    "while gaining 32 registers, opmasks and vpternlogd. Exact bit-for-bit parity with ggml-cpu is required."
)

VOLTA_BRIEF = (
    "Target GPU: 2x NVIDIA Tesla V100-PCIE-16GB (Volta sm_70, CUDA 12.9.1, both PCIe 3.0 x16, one per NUMA socket). "
    "Supported: FP16 MMA (mma.sync.m8n8k4), INT8 dp4a on regular cores, 80 SMs, 6 MB L2, 900 GB/s HBM2. "
    "UNSUPPORTED (do NOT use): INT8/BF16/FP8 tensor cores, ldmatrix, cp.async, async TMA. "
    "Decode expert kernels are INT-instruction-bound (~2.1 INT ops/weight budget for IQ2_XXS, ~3.2 for IQ3_XXS); "
    "small kernels (<10 us) are launch-latency-bound. Avoid register spills (check ptxas). Keep outputs bit-exact or "
    "within strict parity limits."
)


SLOTS: dict[str, SlotSpec] = {
    "cpu.iq2_xxs.one": SlotSpec(
        id="cpu.iq2_xxs.one",
        title="IQ2_XXS one-token CPU kernel for Skylake-SP (no VBMI/VNNI)",
        kind="cpu",
        priority=1,
        editable_files=(
            "engine/src/kernels/cpu/iq_avx512_one.cpp",
            "engine/src/kernels/cpu/iq2v_rows.cpp",
            "engine/src/kernels/cpu/iq2v_avx2.inc",
            "engine/src/ds4/ds4_iq_cpu.cpp",
            "engine/CMakeLists.txt",
        ),
        context_slices=(
            FileSlice("engine/src/kernels/cpu/iq_avx512_one.cpp", 1, 0),
            FileSlice("engine/include/maya/kernels/cpu/iq_avx512_one.hpp", 1, 0),
            FileSlice("engine/src/kernels/cpu/expert_layout.cpp", 25, 110),
            FileSlice("engine/src/kernels/cpu/native_expert.cpp", 155, 200),
            FileSlice("engine/src/ds4/ds4_iq_cpu.cpp", 480, 545),
            FileSlice("engine/src/ds4/ds4_iq_cpu.cpp", 3060, 3145),
            FileSlice("engine/CMakeLists.txt", 2445, 2465),
        ),
        build_targets=(
            "maya-ds4",
            "native_rows_exact_test",
            "ds4_iq2_rows_test",
            "ds4_lane_bench",
        ),
        unit_tests=(
            UnitTestSpec("native_rows_exact_test", "native_rows_exact_test"),
            UnitTestSpec("ds4_iq2_rows_test", "ds4_iq2_rows_test"),
            UnitTestSpec(
                "ds4_lane_bench_check_iq2",
                "ds4_lane_bench",
                ("--check", "--experts", "4", "--formats", "iq2_xxs"),
            ),
        ),
        isa_check_globs=(
            "**/iq_avx512_one.cpp.o",
            "**/iq2v_rows.cpp.o",
        ),
        hardware_brief=SKYLAKE_BRIEF,
        starter_guidance=(
            "IQ2_XXS covers 57% of Maya-M expert bytes (67% of weights: gate & up). "
            "Currently iq_avx512_one.cpp requires VBMI (_mm512_multishift_epi64_epi8) and gates on cpu_avx512_ok() "
            "(which requires VNNI+VBMI), so Xeon Gold 6138 falls back to AVX2. "
            "Key ideas to try and iterate on:\n"
            "1. Remove -mavx512vbmi from iq_avx512_one.cpp in engine/CMakeLists.txt (keep -mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mbmi2;-mf16c;-mfma;-ffp-contract=off) "
            "and gate iq512_one_supported() on cpu_avx512bw_ok() (which checks F/DQ/BW/VL + FMA + F16C).\n"
            "2. Replace _mm512_multishift_epi64_epi8 with AVX-512BW shifts + vpternlogd:\n"
            "   sh4 = _mm512_set1_epi64(0x000C000800040000LL); a = srlv_epi16(rep, sh4); b = slli_epi16(a, 6); "
            "   c = ternarylogic_epi32(lowb, a, b, 0xCA); idx = and(c, three).\n"
            "3. Vectorize sign + parity + scale decoding across all 8 words of a block in a single __m256i (cutting "
            "~304 scalar-heavy instructions down to ~116 instructions per block), using _mm512_mask_sub_epi8(yv, mask, zero, yv).\n"
            "4. Remember ds4_iq_cpu.cpp benchmarks native vs iq2v at startup and picks the faster exact path, so make sure "
            "the improved path is wired into ds4_iq_cpu.cpp's IQ2_XXS dispatch too (or beats iq2v in time_variant).\n"
            "5. Further iterations: unroll 2 blocks at once, test 256-bit AVX-512VL at 2.3 GHz, tune prefetch distance, "
            "or reduce shuffle-port pressure."
        ),
    ),
    "cpu.iq3_xxs.rows": SlotSpec(
        id="cpu.iq3_xxs.rows",
        title="IQ3_XXS CPU kernel for Skylake-SP (down projection, 43% of Maya-M bytes)",
        kind="cpu",
        priority=2,
        editable_files=(
            "engine/src/ds4/ds4_iq512_kern.inc",
            "engine/src/ds4/ds4_iq_cpu.cpp",
            "engine/src/kernels/cpu/iq3v_rows.cpp",
            "engine/src/kernels/cpu/iq3v_avx2.inc",
        ),
        context_slices=(
            FileSlice("engine/src/ds4/ds4_iq512_kern.inc", 1, 0),
            FileSlice("engine/src/kernels/cpu/iq3v_avx2.inc", 1, 0),
            FileSlice("engine/src/ds4/ds4_iq_cpu.cpp", 2145, 2200),
            FileSlice("engine/src/ds4/ds4_iq_cpu.cpp", 3125, 3215),
        ),
        build_targets=(
            "maya-ds4",
            "ds4_iq512_rows_test",
            "ds4_lane_bench",
        ),
        unit_tests=(
            UnitTestSpec("ds4_iq512_rows_test", "ds4_iq512_rows_test", (), (("DS4_IQ512", "1"),)),
            UnitTestSpec("ds4_iq512_rows_default", "ds4_iq512_rows_test"),
            UnitTestSpec(
                "ds4_lane_bench_check_iq3",
                "ds4_lane_bench",
                ("--check", "--experts", "4", "--formats", "iq3_xxs"),
            ),
        ),
        isa_check_globs=(
            "**/ds4_iq_cpu.cpp.o",
            "**/iq3v_rows.cpp.o",
        ),
        hardware_brief=SKYLAKE_BRIEF,
        starter_guidance=(
            "IQ3_XXS covers 43% of Maya-M expert bytes (down projection). "
            "On Xeon Gold 6152 (Skylake-SP), the existing 512-bit ds4_iq512_kern.inc lost to AVX2 (2.52 vs 3.00 GB/s) "
            "due to shuffle-port pressure and 1.9 GHz turbo drop. "
            "Ideas: reuse vectorized sign+parity+scale decode (same 7-bit+parity layout as IQ2_XXS), pack the 8 unique "
            "IQ3_XXS codebook byte values into 3-bit register tables, test a 256-bit AVX-512VL variant running at 2.3 GHz "
            "with 32 YMM registers + opmask sign negation, and tune prefetching."
        ),
    ),
    "cpu.q8k.quant": SlotSpec(
        id="cpu.q8k.quant",
        title="Q8_K activation quantizer for Skylake-SP",
        kind="cpu",
        priority=3,
        editable_files=(
            "engine/src/ds4/ds4_q8k_avx2.hpp",
            "engine/src/ds4/ds4_iq_cpu.cpp",
        ),
        context_slices=(
            FileSlice("engine/src/ds4/ds4_q8k_avx2.hpp", 1, 0),
            FileSlice("engine/src/ds4/ds4_iq_cpu.cpp", 480, 545),
        ),
        build_targets=(
            "maya-ds4",
            "ds4_q8k_test",
        ),
        unit_tests=(
            UnitTestSpec("ds4_q8k_test", "ds4_q8k_test"),
        ),
        isa_check_globs=("**/ds4_iq_cpu.cpp.o",),
        hardware_brief=SKYLAKE_BRIEF,
        starter_guidance=(
            "Optimize Q8_K activation quantization in engine/src/ds4/ds4_q8k_avx2.hpp using AVX-512 F/BW/VL/DQ "
            "(256-bit AVX-512VL or 512-bit ZMM), preserving exact byte-for-byte parity with ggml-cpu (checked by ds4_q8k_test)."
        ),
    ),
    "cpu.iq2_xxs.multi": SlotSpec(
        id="cpu.iq2_xxs.multi",
        title="Multi-token (2-8 tokens) IQ2_XXS / IQ3_XXS CPU rows for DSpark verification",
        kind="cpu",
        priority=4,
        editable_files=(
            "engine/src/kernels/cpu/iq_few.cpp",
            "engine/src/kernels/cpu/iq_avx512.cpp",
            "engine/src/ds4/ds4_iq_cpu.cpp",
        ),
        context_slices=(
            FileSlice("engine/src/kernels/cpu/iq_few.cpp", 1, 0),
            FileSlice("engine/src/kernels/cpu/iq_avx512.cpp", 1, 220),
            FileSlice("engine/src/ds4/ds4_iq_cpu.cpp", 3580, 3660),
        ),
        build_targets=(
            "maya-ds4",
            "ds4_rows_few_test",
            "native_rows_exact_test",
            "ds4_lane_bench",
        ),
        unit_tests=(
            UnitTestSpec("ds4_rows_few_test", "ds4_rows_few_test"),
            UnitTestSpec("native_rows_exact_test", "native_rows_exact_test"),
            UnitTestSpec(
                "ds4_lane_bench_check",
                "ds4_lane_bench",
                ("--check", "--experts", "4", "--formats", "iq2_xxs,iq3_xxs"),
            ),
        ),
        isa_check_globs=(
            "**/iq_few.cpp.o",
            "**/iq_avx512.cpp.o",
        ),
        hardware_brief=SKYLAKE_BRIEF,
        starter_guidance=(
            "DSpark speculative decoding verifies 2-8 tokens at once. Reading each expert block once and applying it "
            "to all nt tokens cuts memory traffic by nt x. Optimize iq_few.cpp or iq_avx512.cpp for Skylake-SP "
            "(AVX-512 F/BW/VL/DQ or 256-bit AVX-512VL with 32 YMM registers to avoid register spills at nt=4..8), "
            "maintaining bit-exact parity with ggml-cpu."
        ),
    ),
    "gpu.iq.v100": SlotSpec(
        id="gpu.iq.v100",
        title="Volta sm_70 VRAM expert kernels (IQ2_XXS / IQ3_XXS)",
        kind="gpu",
        priority=5,
        editable_files=(
            "engine/src/ds4/ds4_iq.cu",
            "engine/src/ds4/ds4_iq_planes.cuh",
        ),
        context_slices=(
            FileSlice("engine/src/ds4/ds4_iq_planes.cuh", 1, 220),
            FileSlice("engine/src/ds4/ds4_iq.cu", 1, 220),
        ),
        build_targets=("maya-ds4",),
        unit_tests=(),
        isa_check_globs=(),
        hardware_brief=VOLTA_BRIEF,
        starter_guidance=(
            "Reduce integer instructions per weight and avoid register spills in sm_70 IQ2_XXS and IQ3_XXS "
            "VRAM expert kernels in ds4_iq.cu / ds4_iq_planes.cuh. Keep exact arithmetic and watch for __byte_perm "
            "sign-extension pitfalls (voltaseek B11)."
        ),
    ),
    "gpu.kernels.v100": SlotSpec(
        id="gpu.kernels.v100",
        title="Volta sm_70 decode kernel fusion and Q8_0 dense weights",
        kind="gpu",
        priority=6,
        editable_files=(
            "engine/src/ds4/ds4_kernels.cu",
            "engine/src/ds4/ds4_gguf.cu",
        ),
        context_slices=(
            FileSlice("engine/src/ds4/ds4_kernels.cuh", 1, 200),
            FileSlice("engine/src/ds4/ds4_gguf.cu", 1, 200),
        ),
        build_targets=("maya-ds4",),
        unit_tests=(),
        isa_check_globs=(),
        hardware_brief=VOLTA_BRIEF,
        starter_guidance=(
            "Target V100 launch overhead (G-01..G-03: pre-norm/combine/quantize, routing, wait+combine) or Maya-M's "
            "Q8_0 dense matrix-vector products in ds4_gguf.cu / ds4_kernels.cu. Keep outputs strictly matching the baseline."
        ),
    ),
}


def get_slot(slot_id: str) -> SlotSpec:
    if slot_id not in SLOTS:
        raise KeyError(f"Unknown slot '{slot_id}'. Available: {', '.join(sorted(SLOTS))}")
    return SLOTS[slot_id]
