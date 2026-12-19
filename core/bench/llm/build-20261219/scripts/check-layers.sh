#!/bin/bash
set -eu
export LC_ALL=C
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root/main"
d=$root/raw/layers
mkdir "$d"
function check(){
  local key=$1 rc=0
  shift
  {
    date -Is
    printf '%q ' "$@"; echo
    timeout 90 ./build/bin/llama-cli -m "$HOME/models/qwen2.5-3b-instruct-q4_k_m.gguf" \
       -c 2048 --single-turn -p "请用一句话介绍 Jetson。" "$@" >"$d/$key.out" 2>"$d/$key.err" || rc=$?
    echo "exit=$rc"
    date -Is
  } >"$d/$key.meta"
  echo "$key exit=$rc"
  grep -ai 'offloaded .* layers to GPU' "$d/$key.err" || true
}
check level4 -ngl 99 -n 16 --log-verbosity 4
check level5 -ngl 99 -n 16 --log-verbosity 5
check zero -ngl 0 -n 16 --log-verbosity 4
check none --device none -ngl 0 -n 16 --log-verbosity 4
check complete -ngl 99 -n 64 --log-verbosity 4
CUDA_VISIBLE_DEVICES=-1 check hidden -ngl 99 -n 16 --log-verbosity 4
