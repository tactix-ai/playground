#!/bin/bash
# CUDA disabled at runtime and build time. Run after other work on this board.
set -eu
export LC_ALL=C
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
d=$root/raw/controls
mkdir "$d"
function capture(){
  local key=$1 rc=0
  shift
  {
    echo "$(date -Is)"
    printf '%q ' "$@"; echo
    timeout 180 "$@" || rc=$?
    echo "exit=$rc"
  } >"$d/$key.log" 2>&1
  echo "$key=$rc"
}
m="$HOME/models/qwen2.5-3b-instruct-q4_k_m.gguf"
args=(-m "$m" -ngl 99 -c 2048 -n 16 --single-turn -p "请用一句话介绍 Jetson。" --log-verbosity 3)
capture hide-devices env CUDA_VISIBLE_DEVICES=-1 ./main/build/bin/llama-cli --list-devices
capture hide-model env CUDA_VISIBLE_DEVICES=-1 ./main/build/bin/llama-cli "${args[@]}"
capture tool-help ./main/build/bin/llama-bench --help
capture deps apt-get -s --no-download install build-essential cmake curl libssl-dev git
capture cpu-config cmake -S main -B cpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
# A deliberate short timeout tests continuation without memory pressure.
capture stop timeout --kill-after=8 15 cmake --build cpu -j4 --target llama-bench
python3 -B scripts/measure.py cpu-continue cmake --build cpu -j2 --target llama-bench
capture cpu-ldd ldd cpu/bin/llama-bench
capture cpu-bench cpu/bin/llama-bench -m "$m" -ngl 99 -p 0 -n 32 -r 3
