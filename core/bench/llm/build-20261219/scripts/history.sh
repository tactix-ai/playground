#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
mkdir -p raw/history
for key in nov dec; do
  base="$HOME"
  if [ "$key" = dec ]; then base="$HOME/tagtest-b12233"; fi
  src="$base/llama.cpp"
  archive="$base/llama.cpp.tar.gz"
  cp "$base/build.log" "raw/history/$key-build.log"
  {
    date -Is
    stat -c '%s %y %n' "$archive"
    sha256sum "$archive"
    gzip -dc "$archive" | { git get-tar-commit-id && cat >/dev/null; }
    stat -c '%y %n' "$src"/build/bin/llama-{cli,bench} "$base/build.log"
    sha256sum "$src"/build/bin/llama-{cli,bench}
    grep -E '^(CMAKE_GENERATOR|CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|GGML_CUDA|GGML_CCACHE_FOUND):' "$src/build/CMakeCache.txt"
    grep -E '(^===|Built target llama-(bench|cli)$|^EXIT=|^2026)' "$base/build.log"
    echo "Targets after llama-cli:"
    awk '/Built target llama-cli$/{p=1;next}p && /Built target /{print}' "$base/build.log"
  } >"raw/history/$key.log"
done
{
  journalctl --list-boots --no-pager | awk '{print $1,substr($0,index($0,$3))}' | head -6
  journalctl --no-pager -k --since '2026-11-25' --until '2026-12-10' --grep 'Out of memory|Killed process|oom-kill' |cut -c1-175
} >raw/history/kills.log 2>&1 || true
