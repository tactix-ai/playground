#!/bin/bash
# A separate clean, full build of the verified commit archive, after the other tests.
set -euo pipefail
export LC_ALL=C
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
archive=$(realpath "${1:?specify commit archive}")
sha=2465457fd509247f0a6de4345172063aeed9594d2e214937d6bad997bafce6a6
mkdir -p raw
mkdir full
{
  date -Is
  echo "$sha  $archive" | sha256sum -c -
  gzip -t "$archive"
  commit=$(gzip -dc "$archive" | { git get-tar-commit-id && cat >/dev/null; })
  echo "$commit"
  test "$commit" = 5f490d7bfe78844e6390c869454c149fd7e003a8
  sha256sum "$archive"
  nvpmodel -q
  free -m
  for i in /sys/class/devfreq/17000000.gpu/{min_freq,max_freq} /sys/devices/system/cpu/cpu0/cpufreq/scaling_{min,max}_freq /sys/class/thermal/thermal_zone8/type; do echo "$i $(cat "$i")"; done
} >raw/full-env.log 2>&1
cd full
measure=(python3 -B ../scripts/measure.py)
"${measure[@]}" full-unpack tar -xzf "$archive" --strip-components=1 -C .
"${measure[@]}" full-config cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
"${measure[@]}" full-build cmake --build build -j4
{
  date -Is
  grep -E '^(CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|CMAKE_CUDA_COMPILER|CMAKE_GENERATOR|GGML_CUDA|GGML_CCACHE_FOUND):' build/CMakeCache.txt
  stat -c '%y %n' build/bin/llama-{cli,bench}
  sha256sum build/bin/llama-{cli,bench} build/bin/libggml-cuda.so
  ./build/bin/llama-cli --list-devices
  ./build/bin/llama-cli -m "$HOME/models/qwen2.5-3b-instruct-q4_k_m.gguf" \
    -ngl 99 -c 2048 -n 64 --single-turn -p "请用一句话介绍 Jetson。" \
    --log-verbosity 4 >answer.txt 2>load.log
  grep 'offloaded .* layers to GPU' load.log
  cat answer.txt
  date -Is
  nvpmodel -q
  free -m
} >../raw/full-check.log 2>&1
cp load.log ../raw/full-load.log
cp answer.txt ../raw/full-answer.txt
