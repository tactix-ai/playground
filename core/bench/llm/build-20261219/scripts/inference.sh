#!/bin/bash
# Run in its own slot after compilation. Use the same account and stock environment.
set -euo pipefail
export LC_ALL=C
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root/main"
dest=$root/raw/inference
mkdir "$dest"
cli=./build/bin/llama-cli
bench=./build/bin/llama-bench
m3="$HOME/models/qwen2.5-3b-instruct-q4_k_m.gguf"
m7="$HOME/models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
m15="$HOME/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
function state(){
  date -Is
  nvpmodel -q
  free -m
  for i in /sys/class/devfreq/17000000.gpu/{min_freq,max_freq,cur_freq} /sys/devices/system/cpu/cpu0/cpufreq/scaling_{min,max}_freq /sys/class/thermal/thermal_zone8/temp /sys/class/hwmon/hwmon*/oc3_event_cnt; do echo "$i $(cat "$i")"; done
}
function trial(){
  local key=$1 rc=0
  shift
  {
    printf '%q ' "$@"; echo; state
    timeout 180 "$@" >"$dest/$key.out" 2>"$dest/$key.err" || rc=$?
    echo "exit=$rc"; state
  } >"$dest/$key.meta" 2>&1
  echo "$key=$rc"
}
{
 state
 grep -E '^(CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|CMAKE_CUDA_COMPILER|CMAKE_GENERATOR|GGML_CUDA|GGML_CCACHE_FOUND):' build/CMakeCache.txt
 ls -l build/bin
 sha256sum "$cli" "$bench" build/bin/libggml-cuda.so "$m15" "$m3" "$HOME"/models/qwen2.5-7b-instruct-q4_k_m-*-of-00002.gguf
 ldd "$cli"
 ldd "$bench"
 grep '^CUDA_FLAGS' build/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/flags.make
 /usr/local/cuda/bin/cuobjdump -lelf build/bin/libggml-cuda.so | awk 'NR<=2{print}END{print "ELF lines",NR}'
 /usr/local/cuda/bin/cuobjdump -lptx build/bin/libggml-cuda.so | awk 'NR<=2{print}END{print "PTX lines",NR}'
} >"$dest/evidence.log" 2>&1
trial devices "$cli" --list-devices
trial clihelp "$cli" --help
args=(-c 2048 -n 16 --single-turn -p "请用一句话介绍 Jetson。")
trial published "$cli" -m "$m3" -ngl 99 "${args[@]}"
trial verbose "$cli" -m "$m3" -ngl 99 "${args[@]}" --log-verbosity 3
trial no-layers "$cli" -m "$m3" -ngl 0 "${args[@]}" --log-verbosity 3
trial original-bench "$bench" -m "$m7" -p 512 -n 128 -r 3 -ngl 99
mkdir "$root/one-part"
ln -s "$m7" "$root/one-part/"
trial missing-part "$bench" -m "$root/one-part/$(basename "$m7")" -p 512 -n 128 -r 3 -ngl 99
for tag in 3b 7b 1.5b; do
  case "$tag" in 1.5b) m="$m15";; 3b) m="$m3";; 7b) m="$m7";; esac
  trial "main-$tag" "$bench" -m "$m" -p 512 -n 128 -r 3 -ngl 99 -o json
  if [ -x "$HOME/llama.cpp/build/bin/llama-bench" ]; then
    trial "nov-$tag" "$HOME/llama.cpp/build/bin/llama-bench" -m "$m" -p 512 -n 128 -r 3 -ngl 99 -o json
  fi
done
