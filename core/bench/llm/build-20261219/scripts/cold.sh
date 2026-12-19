#!/bin/bash
# Keep GPU work independent of the timed builds. Check with a cold JIT each run.
set -eu
export LC_ALL=C
cd "$(dirname "$0")/.."
d=raw/cold
mkdir "$d"
nv=/usr/local/cuda/bin
record(){
  local key=$1 rc=0
  shift
  {
    date -Is
    printf '%q ' "$@"; echo
    timeout 120 "$@" || rc=$?
    echo "exit=$rc"
  } >"$d/$key.log" 2>&1
  echo "$key=$rc"
}
flags=()
for a in 50 61 70 75 80 86 89 90; do
  case "$a" in
    86|89) code=sm_$a;;
    *) code=compute_$a;;
  esac
  flags+=(-gencode "arch=compute_$a,code=$code")
done
record fallback-compile "$nv/nvcc" "${flags[@]}" scripts/probe.cu -o probes/fallback
record virtual80-compile "$nv/nvcc" -gencode arch=compute_80,code=compute_80 scripts/probe.cu -o probes/virtual80
for name in real87 real86 virtual86 both86 virtual80 real89 fallback; do
  p=probes/$name
  record "$name-elf" "$nv/cuobjdump" --list-elf "$p"
  record "$name-ptx" "$nv/cuobjdump" --list-ptx "$p"
  record "$name-run" env CUDA_CACHE_DISABLE=1 "$p"
  record "$name-nojit" env CUDA_CACHE_DISABLE=1 CUDA_DISABLE_PTX_JIT=1 CUDA_DISABLE_JIT=1 "$p"
  record "$name-forcejit" env CUDA_CACHE_DISABLE=1 CUDA_FORCE_PTX_JIT=1 CUDA_FORCE_JIT=1 "$p"
done
record native-cli env CUDA_CACHE_DISABLE=1 CUDA_DISABLE_PTX_JIT=1 CUDA_DISABLE_JIT=1 ./main/build/bin/llama-cli \
 -m "$HOME/models/qwen2.5-3b-instruct-q4_k_m.gguf" -ngl 99 -c 2048 -n 64 --single-turn \
 -p "请用一句话介绍 Jetson。" --log-verbosity 4
date -Is
nvpmodel -q
free -m
for i in /sys/class/devfreq/17000000.gpu/{min_freq,max_freq} /sys/devices/system/cpu/cpu0/cpufreq/scaling_{min,max}_freq; do echo "$i $(cat "$i")"; done
df -h .
