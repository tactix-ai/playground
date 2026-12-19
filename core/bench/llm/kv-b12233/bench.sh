#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
bin=${LLAMA_DIR:?Point LLAMA_DIR at the b12233 source tree}/build/bin
models=${MODELS:-$HOME/models}
out=$(mktemp -d bench-XXXXXXXX)
echo "$out"
exec > >(tee "$out/session.log") 2>&1
trap 'echo exit=$?' EXIT
date -Is
nvpmodel -q
head -1 /etc/nv_tegra_release
head -4 /usr/local/cuda/version.json
cat /sys/devices/system/cpu/cpu0/cpufreq/{scaling_min_freq,scaling_max_freq}
cat /sys/class/devfreq/17000000.gpu/{min_freq,max_freq}
"$bin/llama-bench" --version
grep '^GGML_CUDA_FA' "$LLAMA_DIR/build/CMakeCache.txt"
sha256sum "$bin"/{llama-bench,llama-server,libggml-cuda.so,libllama.so}
m3="$models/qwen2.5-3b-instruct-q4_k_m.gguf"
m7="$models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
snapshot() {
  date -Is
  free -m
  cat /sys/class/thermal/thermal_zone8/temp
  for f in /sys/class/hwmon/hwmon*/oc*_event_cnt; do
    if [[ -f $f ]]; then echo "$f $(cat "$f")"; fi
  done
}
for tag in 3b 7b; do
  model=$m3
  if [[ $tag == 7b ]]; then model=$m7; fi
  for type in f16 q8_0; do
    echo "$tag $type capacity"; snapshot
    base=$out/$tag-$type
    "$bin/llama-bench" -m "$model" -ngl 99 -fa on -ctk "$type" -ctv "$type" \
      -p 0 -n 1 -r 1 -d 8191 -v -o md >"$base.md" 2>"$base.log"
    grep -m1 '8192 cells' "$base.log"
  done
done
for case in 3b-f16 3b-q8_0 7b-q8_0 7b-f16; do
  model=$m3
  if [[ $case == 7b-* ]]; then model=$m7; fi
  type=${case#*-}
  echo "$case speed"; snapshot
  "$bin/llama-bench" -m "$model" -ngl 99 -fa on -ctk "$type" -ctv "$type" \
    -p 0 -n 128 -r 3 -d 0 -d 4096 -d 8192 -o json >"$out/$case.json" 2>"$out/$case.stderr"
done
snapshot
sha256sum "$m3" "$m7" "${m7/00001/00002}"
