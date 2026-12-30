#!/usr/bin/env bash
# One-shot check & bootstrap for running DeepPeak Forge on lolpro11@deeppeak.
# Safe: never formats disks, never deletes models, never stops running services automatically.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== 1. Hardware probe ==="
./deeppeak probe

echo ""
echo "=== 2. Check Maya-M model pack ==="
PACK_DIR="${HOME}/deepseek/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-M/maya-ds4"
if [[ -d "$PACK_DIR" ]]; then
  echo "  [ok] Found pack: $PACK_DIR"
else
  echo "  [!]  Pack not found at $PACK_DIR — update [model].pack_dir in deeppeak.toml"
fi

echo ""
echo "=== 3. Check git push permissions ==="
if git remote get-url origin >/dev/null 2>&1; then
  echo "  origin = $(git remote get-url origin)"
  if git ls-remote --heads origin >/dev/null 2>&1; then
    echo "  [ok] Remote origin reachable"
  else
    echo "  [!]  Cannot reach origin (configure gh auth login or SSH key before running with push enabled)"
  fi
fi

echo ""
echo "=== 4. Check existing maya-ds4 process ==="
if pgrep -xo maya-ds4 >/dev/null 2>&1; then
  echo "  [!]  Stock maya-ds4 is currently running (PID $(pgrep -xo maya-ds4))."
  echo "       Stop stock Maya before running './deeppeak baseline' or './deeppeak run' so GPUs and port 8080 are free."
else
  echo "  [ok] No running maya-ds4 process blocking GPUs"
fi

echo ""
echo "=== 5. Build DeepPeak maya-ds4 + CPU unit tests ==="
./deeppeak build

echo ""
echo "=== Setup complete ==="
echo "Next steps:"
echo "  1. Stop the old stock Project Maya server (if running) so GPUs & port 8080 are free."
echo "  2. Record baseline parity & speed with --tp 2:"
echo "       ./deeppeak baseline"
echo "  3. Start the autonomous write -> build -> push -> restart -> verify -> promote/revert-and-fix loop:"
echo "       ./deeppeak run"
