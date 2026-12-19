#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
bench=${LLAMA_DIR:?Set LLAMA_DIR}/build/bin/llama-bench
models=${MODELS:-$HOME/models}
m="$models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
out=$(mktemp -d budget-XXXXXXXX)
echo "$out"
for pair in 4096-f16 7680-q8_0 7936-q8_0; do
  n=${pair%-*}; type=${pair#*-}
  date -Is
  "$bench" -m "$m" -ngl 99 -fa on -ctk "$type" -ctv "$type" \
    -p 0 -n 1 -d "$((n-1))" -r 1 -v -o md >"$out/$pair.md" 2>"$out/$pair.log"
  grep -E "n_ctx + =|KV buffer size|CUDA0 compute buffer size =|CUDA_Host compute buffer size =" "$out/$pair.log"
done
