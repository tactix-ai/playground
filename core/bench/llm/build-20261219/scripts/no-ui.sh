#!/bin/bash
# Confirm the explicit opt-out on a separate build tree (asset target only).
set -eu
export LC_ALL=C
src=$(realpath "$1")
cd "$(dirname "$0")/.."
test ! -e no-ui
date -Is
cmake -S "$src" -B no-ui -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
      -DLLAMA_USE_PREBUILT_UI=OFF
grep -E '^(LLAMA_BUILD_UI|LLAMA_USE_PREBUILT_UI):' no-ui/CMakeCache.txt
cmake --build no-ui -j4 --target llama-ui-assets
date -Is
