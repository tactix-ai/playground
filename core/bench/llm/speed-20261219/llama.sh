#!/bin/bash
set -eu
export LC_ALL=C
bin=${LLAMA_DIR:-$HOME/tagtest-b12233/llama.cpp}/build/bin
export LLAMA_DIR=${bin%/build/bin}
out=$1
mkdir "$out"
exec >"$out/session.log" 2>&1
trap 'echo exit=$?' EXIT
snapshot(){
  date -Is; nvpmodel -q; free -m
  head -1 /etc/nv_tegra_release
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_{min,max}_freq
  cat /sys/class/devfreq/17000000.gpu/{min,max,cur}_freq
  grep . /sys/class/hwmon/hwmon*/oc*_event_cnt
}
snapshot
"$bin/llama-bench" --version
for tag in ${TAGS:-1.5b 3b 7b}; do
  echo "$tag"; snapshot
  suffix=
  if [[ $tag = 7b ]]; then suffix=-00001-of-00002; fi
  model="$HOME/models/qwen2.5-$tag-instruct-q4_k_m$suffix.gguf"
  if [[ ${ONLY_ENERGY:-no} = no ]]; then
    "$bin/llama-bench" -m "$model" -p 512 -n 128 -r 3 -ngl 99 -o json >"$out/$tag.json"
  fi
  python3 energy.py "$out/$tag" "$tag"
  snapshot
done
