#!/bin/bash
set -euo pipefail
export LC_ALL=C
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p raw
archive=$(realpath "${1:?supply b12233 archive}")
expected=${2:?supply independently checked SHA-256}
run=${3:-j4}
jobs=${4:-4}
measure=(python3 -B "$root/scripts/measure.py")
mkdir "$run"
{
 date -Is
 sha256sum "$archive"
 echo "$expected  $archive" | sha256sum -c -
 gzip -t "$archive"
 commit=$(gzip -dc "$archive" | { git get-tar-commit-id && cat >/dev/null; })
 echo "$commit"
 test "$commit" = 5f490d7bfe78844e6390c869454c149fd7e003a8
 stat -c %s "$archive"
 uname -m; cat /etc/nv_tegra_release | head -1 | cut -d, -f1,2
 dpkg-query -W nvidia-jetpack nvidia-l4t-core build-essential cmake curl libssl-dev git
 cmake --version; /usr/local/cuda/bin/nvcc --version; g++ --version; curl --version
 command -v nvcc || echo nvcc_not_on_PATH
 nvpmodel -q; free -m; df -m .; cat /proc/swaps
 cat /sys/devices/system/cpu/online
 for i in /sys/class/devfreq/17000000.gpu/{min_freq,max_freq} /sys/devices/system/cpu/cpu0/cpufreq/scaling_{min,max}_freq; do echo "$i $(cat "$i")"; done
} >"raw/$run-env.log" 2>&1
cd "$run"
"${measure[@]}" "$run-unpack" tar -xzf "$archive" --strip-components=1 -C .
"${measure[@]}" "$run-config" cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
"${measure[@]}" "$run-tools" cmake --build build "-j$jobs" --target llama-cli llama-bench
