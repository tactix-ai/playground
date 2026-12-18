#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
bench="${LLAMA_DIR:?Set LLAMA_DIR to your llama.cpp source directory}/build/bin/llama-bench"
models=${MODELS:-$HOME/models}
out=$(mktemp -d ctx-XXXXXXXX)
echo "$out"
exec > >(tee "$out/session.log") 2>&1
trap 'echo "exit=$?"' EXIT
date -Is
head -1 /etc/nv_tegra_release
nvpmodel -q
head -4 /usr/local/cuda/version.json
cat /sys/devices/system/cpu/cpu0/cpufreq/{scaling_min_freq,scaling_max_freq}
cat /sys/class/devfreq/17000000.gpu/{min_freq,max_freq}
"$bench" --version
m3="$models/qwen2.5-3b-instruct-q4_k_m.gguf"
m7="$models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
sha256sum "$bench" "$m3" "$m7" "${m7/00001/00002}"
snapshot() {
  date -Is
  free -m
  cat /sys/class/thermal/thermal_zone8/temp
  for f in /sys/class/hwmon/hwmon*/oc*_event_cnt; do
    if [[ -f $f ]]; then echo "$f $(cat "$f")"; fi
  done
}
for tag in 3b 7b; do
  model=$m3; reps=5
  if [[ $tag == 7b ]]; then model=$m7; reps=3; fi
  flags=(-m "$model" -ngl 99 -fa on -ctk f16 -ctv f16)
  for ctx in 2048 4096 8192; do
    echo "$tag capacity $ctx"; snapshot
    file="$out/$tag-$ctx"
    "$bench" "${flags[@]}" -p 8 -n 1 -d "$((ctx-9))" -r 1 -v -o md >"$file.md" 2>"$file.log"
    grep -m1 'KV buffer size' "$file.log"
  done
  echo "$tag speed"; snapshot
  "$bench" "${flags[@]}" -p 512 -n 128 -d 0 -d 8192 -r "$reps" -o json >"$out/$tag.json" 2>"$out/$tag.stderr"
done
snapshot
