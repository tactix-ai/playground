#!/bin/bash
# Companion diagnostics after the main build, without changing its cache.
set -euo pipefail
export LC_ALL=C
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
d=$root/raw/matrix
mkdir "$d"
nv=/usr/local/cuda/bin
function record(){
  local key=$1 rc=0
  shift
  {
    date -Is
    printf '%q ' "$@"; echo
    "$@" || rc=$?
    echo "exit=$rc"
  } >"$d/$key.log" 2>&1
  echo "$key=$rc"
}
function inventory(){
  local key=$1 obj=$2
  record "$key-elf" "$nv/cuobjdump" --list-elf "$obj"
  record "$key-ptx" "$nv/cuobjdump" --list-ptx "$obj"
}
common=(-S main -DGGML_CUDA=ON "-DCMAKE_CUDA_COMPILER=$nv/nvcc")
record default cmake "${common[@]}" -B default
record native cmake "${common[@]}" -B native -DCMAKE_CUDA_ARCHITECTURES=native
record debug cmake -S main -B debug -DCMAKE_BUILD_TYPE=Debug -DGGML_CUDA=OFF
record configrelease cmake --build debug --config Release -j2 --target ggml-base --verbose
for t in main/build default native debug; do
  { grep -E '^(CMAKE_BUILD_TYPE|CMAKE_GENERATOR|CMAKE_CUDA_ARCHITECTURES|GGML_CUDA|CMAKE_CUDA_COMPILER):' "$t/CMakeCache.txt"
    for f in "$t"/ggml/src/{ggml-cuda/CMakeFiles/ggml-cuda.dir,CMakeFiles/ggml-base.dir}/flags.make; do
      if [ -f "$f" ]; then grep -E '^(CUDA|CXX)_FLAGS' "$f"; fi
    done
  } >"$d/$(basename "$t")-flags.log" 2>&1 || true
done
record defaults-one make -C default/ggml/src/ggml-cuda VERBOSE=1 acc.cu.o
for i in main/build default; do
  inventory "$(basename "$i")-acc" "$i/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/acc.cu.o"
done
mkdir probes
for kind in both86 real86 virtual86 real87 real89; do
  case "$kind" in
   both86) flags=(-arch=sm_86);;
   real86) flags=(-gencode arch=compute_86,code=sm_86);;
   virtual86) flags=(-gencode arch=compute_86,code=compute_86);;
   real87) flags=(-gencode arch=compute_87,code=sm_87);;
   real89) flags=(-gencode arch=compute_89,code=sm_89);;
  esac
  record "$kind-compile" "$nv/nvcc" "${flags[@]}" scripts/probe.cu -o "probes/$kind"
  inventory "$kind" "probes/$kind"
  record "$kind-run" "probes/$kind"
  record "$kind-nojit" env CUDA_DISABLE_PTX_JIT=1 "probes/$kind"
  record "$kind-forcejit" env CUDA_FORCE_PTX_JIT=1 "probes/$kind"
done
