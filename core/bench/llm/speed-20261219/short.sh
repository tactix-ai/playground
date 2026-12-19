#!/bin/bash
set -eu
export LC_ALL=C
mkdir short
exec >short/session.log 2>&1
trap 'echo exit=$?' EXIT
date -Is; nvpmodel -q; free -m
for tag in 1.5b 3b 7b; do
    SHORT_MODEL=$tag python3 short.py >"short/$tag.jsonl" 2>"short/$tag.log"
done
"$HOME/llama.cpp/build/bin/llama-bench" -m "$HOME/models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf" \
  -ngl 99 -p 0 -n 32 -r 3 -o json >short/gpu.json
