#!/usr/bin/env bash
# Build maya-ds4 (and optional CPU test targets) for DeepPeak:
#   Target: 2x Xeon Gold 6138 (Skylake-SP, AVX-512 F/CD/BW/DQ/VL) + 2x Tesla V100 (sm_70, CUDA 12.x)
#
# Usage:
#   scripts/build_deeppeak.sh [--mode auto|native|docker] [--build-dir build] [--jobs N] [--reconfigure] [-- TARGETS...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="auto"
BUILD_DIR="$ROOT/build"
JOBS="${DEEPPEAK_JOBS:-0}"
RECONFIGURE=0
TARGETS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --jobs|-j) JOBS="$2"; shift 2 ;;
    --reconfigure) RECONFIGURE=1; shift ;;
    --) shift; TARGETS=("$@"); break ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *) TARGETS+=("$1"); shift ;;
  esac
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=(maya-ds4 native_rows_exact_test ds4_iq512_rows_test ds4_iq2_rows_test ds4_q8k_test ds4_rows_few_test ds4_lane_bench)
fi

if [[ "$JOBS" -le 0 ]]; then
  NCPU="$(nproc 2>/dev/null || echo 8)"
  # Keep builds fast without starving RAM during heavy nvcc template instantiations
  if [[ "$NCPU" -gt 16 ]]; then
    JOBS=16
  else
    JOBS="$NCPU"
  fi
fi

TOOLCHAIN_BIN="${DEEPPEAK_TOOLCHAIN_BIN:-$HOME/deepseek/toolchain/env/bin}"
if [[ -d "$TOOLCHAIN_BIN" ]]; then
  export PATH="$TOOLCHAIN_BIN:$PATH"
fi

CUDA_ARCH="${DEEPPEAK_CUDA_ARCH:-70}"
CXX_PREF="${DEEPPEAK_CXX:-g++-13}"
CPU_FLAGS="${DEEPPEAK_CPU_FLAGS:--march=skylake-avx512 -mprefer-vector-width=256}"
DOCKER_IMAGE="${DEEPPEAK_DOCKER_IMAGE:-nvidia/cuda:12.9.1-devel-ubuntu24.04}"

# Resolve exact pinned llama.cpp commit from engine/setup.py
LLAMA_COMMIT="$(python3 -c 'import re, sys; m = re.search(r"LLAMA_CPP_COMMIT\s*=\s*\"([0-9a-f]+)\"", open(sys.argv[1]).read()); print(m.group(1) if m else "")' "$ROOT/engine/setup.py")"
if [[ -z "$LLAMA_COMMIT" ]]; then
  echo "ERROR: could not read LLAMA_CPP_COMMIT from engine/setup.py" >&2
  exit 1
fi

ensure_llama_cpp() {
  local preferred="${DEEPPEAK_LLAMA_CPP_DIR:-$HOME/deepseek/maya/third_party/llama.cpp}"
  local local_dir="$ROOT/third_party/llama.cpp"

  # Reuse existing checkout only if its commit matches LLAMA_COMMIT (or stamp file matches)
  if [[ -d "$preferred/ggml" ]]; then
    local got=""
    if [[ -d "$preferred/.git" ]]; then
      got="$(git -C "$preferred" rev-parse HEAD 2>/dev/null || true)"
    elif [[ -f "$preferred/.deeppeak-commit" ]]; then
      got="$(cat "$preferred/.deeppeak-commit" 2>/dev/null || true)"
    fi
    if [[ "$got" == "$LLAMA_COMMIT" ]]; then
      echo "$preferred"
      return 0
    fi
  fi

  if [[ -d "$local_dir/ggml" && -f "$local_dir/.deeppeak-commit" && "$(cat "$local_dir/.deeppeak-commit")" == "$LLAMA_COMMIT" ]]; then
    echo "$local_dir"
    return 0
  fi

  echo "[build_deeppeak] Fetching pinned llama.cpp ${LLAMA_COMMIT:0:12} into $local_dir..." >&2
  mkdir -p "$ROOT/third_party"
  rm -rf "$local_dir" "$ROOT/third_party/llama.zip" "$ROOT/third_party/llama.cpp-$LLAMA_COMMIT"
  curl -fsSL -o "$ROOT/third_party/llama.zip" "https://github.com/ggml-org/llama.cpp/archive/${LLAMA_COMMIT}.zip"
  python3 -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \
    "$ROOT/third_party/llama.zip" "$ROOT/third_party"
  mv "$ROOT/third_party/llama.cpp-$LLAMA_COMMIT" "$local_dir"
  printf '%s\n' "$LLAMA_COMMIT" > "$local_dir/.deeppeak-commit"
  rm -f "$ROOT/third_party/llama.zip"
  echo "$local_dir"
}

has_native_cuda12() {
  command -v nvcc >/dev/null 2>&1 || return 1
  command -v cmake >/dev/null 2>&1 || return 1
  command -v ninja >/dev/null 2>&1 || return 1
  local ver
  ver="$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | head -n1 || true)"
  [[ "$ver" == release\ 12.* ]] || return 1
  return 0
}

pick_cxx() {
  for cand in "$CXX_PREF" "$(command -v "$CXX_PREF" 2>/dev/null || true)" /usr/bin/g++-13 "$TOOLCHAIN_BIN/x86_64-conda-linux-gnu-g++" "$TOOLCHAIN_BIN/g++" "$(command -v g++ 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

LLAMA_DIR="$(ensure_llama_cpp)"

if [[ "$MODE" == "auto" ]]; then
  if has_native_cuda12 && pick_cxx >/dev/null 2>&1; then
    MODE="native"
  elif command -v docker >/dev/null 2>&1; then
    MODE="docker"
  else
    echo "ERROR: Neither CUDA 12 native toolchain (checked $TOOLCHAIN_BIN and PATH) nor Docker is available." >&2
    exit 1
  fi
fi

echo "[build_deeppeak] mode=$MODE build_dir=$BUILD_DIR jobs=$JOBS targets=${TARGETS[*]}"

if [[ "$MODE" == "native" ]]; then
  CXX_BIN="$(pick_cxx)"
  CC_BIN="${CXX_BIN/g++/gcc}"
  [[ -x "$CC_BIN" ]] || CC_BIN="$(command -v gcc || echo cc)"

  CCACHE_ARGS=()
  if command -v ccache >/dev/null 2>&1; then
    CCACHE_ARGS=(
      -DCMAKE_C_COMPILER_LAUNCHER=ccache
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
      -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
    )
  fi

  NEED_CFG=0
  if [[ "$RECONFIGURE" -eq 1 || ! -f "$BUILD_DIR/CMakeCache.txt" || "$ROOT/engine/CMakeLists.txt" -nt "$BUILD_DIR/CMakeCache.txt" ]]; then
    NEED_CFG=1
  fi

  if [[ "$NEED_CFG" -eq 1 ]]; then
    cmake -S "$ROOT/engine" -B "$BUILD_DIR" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DMAYA_ENABLE_CUDA=ON \
      -DMAYA_CUDA_ARCHITECTURES="$CUDA_ARCH" \
      -DCMAKE_CUDA_HOST_COMPILER="$CXX_BIN" \
      -DCMAKE_C_COMPILER="$CC_BIN" \
      -DCMAKE_CXX_COMPILER="$CXX_BIN" \
      -DCMAKE_C_FLAGS="$CPU_FLAGS" \
      -DCMAKE_CXX_FLAGS="$CPU_FLAGS" \
      -DMAYA_NATIVE_EXPERTS=ON \
      -DMAYA_BUILD_TESTS=ON \
      -DMAYA_PORTABLE=OFF \
      -DMAYA_GGML_DIR="$LLAMA_DIR" \
      "${CCACHE_ARGS[@]}"
  fi

  cmake --build "$BUILD_DIR" --target "${TARGETS[@]}" -j "$JOBS"
  exit 0
fi

if [[ "$MODE" == "docker" ]]; then
  mkdir -p "$BUILD_DIR" "$HOME/.cache/ccache"
  REL_BUILD="${BUILD_DIR#$ROOT/}"
  if [[ "$REL_BUILD" == "$BUILD_DIR" ]]; then
    echo "ERROR: In docker mode, --build-dir must be inside repo root ($ROOT)" >&2
    exit 1
  fi
  DOCKER_CMD=(
    docker run --rm
    -v "$ROOT:/work"
    -v "$LLAMA_DIR:/llama.cpp:ro"
    -v "$HOME/.cache/ccache:/ccache"
    -w /work
    -e CCACHE_DIR=/ccache
    "$DOCKER_IMAGE"
    bash -euo pipefail -c
    "if ! command -v ninja >/dev/null 2>&1 || ! command -v g++-13 >/dev/null 2>&1; then
       apt-get update -qq && apt-get install -y -qq --no-install-recommends cmake ninja-build g++-13 ccache >/dev/null
     fi
     if [[ $RECONFIGURE -eq 1 || ! -f '/work/$REL_BUILD/CMakeCache.txt' || /work/engine/CMakeLists.txt -nt '/work/$REL_BUILD/CMakeCache.txt' ]]; then
       cmake -S /work/engine -B '/work/$REL_BUILD' -G Ninja \
         -DCMAKE_BUILD_TYPE=Release \
         -DMAYA_ENABLE_CUDA=ON \
         -DMAYA_CUDA_ARCHITECTURES='$CUDA_ARCH' \
         -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
         -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
         -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
         -DCMAKE_C_FLAGS='$CPU_FLAGS' \
         -DCMAKE_CXX_FLAGS='$CPU_FLAGS' \
         -DMAYA_NATIVE_EXPERTS=ON \
         -DMAYA_BUILD_TESTS=ON \
         -DMAYA_PORTABLE=OFF \
         -DMAYA_GGML_DIR=/llama.cpp \
         -DCMAKE_C_COMPILER_LAUNCHER=ccache \
         -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
         -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
     fi
     cmake --build '/work/$REL_BUILD' --target ${TARGETS[*]} -j $JOBS
     chown -R $(id -u):$(id -g) '/work/$REL_BUILD'"
  )
  "${DOCKER_CMD[@]}"
  exit 0
fi

echo "ERROR: Unknown --mode '$MODE' (expected auto, native, or docker)" >&2
exit 1
