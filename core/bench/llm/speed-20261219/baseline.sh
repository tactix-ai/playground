#!/bin/bash
set -eu
export LC_ALL=C
mkdir original
exec >original/session.log 2>&1
trap 'echo exit=$?' EXIT
date -Is; nvpmodel -q; free -m
cat /sys/class/devfreq/17000000.gpu/{min,max}_freq
bench=$HOME/llama.cpp/build/bin/llama-bench
"$bench" --version
for t in 1.5b 3b 7b; do
  suffix=
  if [[ $t == 7b ]]; then suffix=-00001-of-00002; fi
  m="$HOME/models/qwen2.5-$t-instruct-q4_k_m$suffix.gguf"
  "$bench" -m "$m" -p 512 -n 128 -r 3 -ngl 99 -o json >"original/$t.json"
  if [[ $t == 7b ]]; then
    for key in default cpu; do
      args=()
      if [[ $key == cpu ]]; then args=(-ngl 0); fi
      "$bench" -m "$m" -p 0 -n 32 -r 3 "${args[@]}" -o json >"original/$key.json"
    done
  fi
done
