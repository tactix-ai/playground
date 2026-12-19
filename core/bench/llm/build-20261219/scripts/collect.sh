#!/bin/bash
# Copy the cache & archive metadata, without copying any binaries or model weights.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
test ! -d raw/config
mkdir raw/config
{
 date -Is
 grep -E '^(NAME|VERSION)=' /etc/os-release
 uname -r
 /usr/bin/cmake --version
 if test -x "$HOME/.local/bin/cmake"; then "$HOME/.local/bin/cmake" --version; fi
 grep -E '^(MemTotal|SwapTotal):' /proc/meminfo
 cat /sys/class/thermal/thermal_zone8/type
 nvpmodel -q
 for f in main/build six/build full/build pinned/build default native debug no-ui cpu; do
   if [ -f "$f/CMakeCache.txt" ]; then
     key=${f%/build}
     cp "$f/CMakeCache.txt" "raw/config/$key.txt"
     sha256sum "$f/CMakeCache.txt"
   fi
 done
 if [ -e article.tar.gz ]; then
   for f in resume-official.tar.gz resume-proxy.tar.gz; do
     if [ "$(stat -c %s "$f")" = 1048576 ]; then
       cmp -n 1048576 article.tar.gz "$f" && echo "prefix_match $f"
     fi
   done
 fi
 if [ -e main/build/bin/llama-bench ] && [ -e six/build/bin/llama-bench ]; then
   sha256sum {main,six,full,pinned}/build/bin/{llama-bench,llama-cli,libggml-cuda.so}
 fi
 date -Is
} >raw/config/record.log 2>&1
