#!/bin/bash
# Repeat the -j6 test in the same cgroup settings with the system CMake.
set -euo pipefail
export LC_ALL=C
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
if [ "${1:-}" = inner ]; then
  export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin
  test "$(command -v cmake)" = /usr/bin/cmake
  cmake --version | grep -F 'cmake version 3.22.1'
  p=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
  for f in memory.max memory.swap.max memory.events; do echo "$f"; cat "$p/$f"; done
  test "$(cat "$p/memory.max")" = 5368709120
  test "$(cat "$p/memory.swap.max")" = 1572864000
  sample(){
    echo 'unix_s,current_B,swap_B,anon_B,file_B'
    while :; do
      kinds=$(awk '$1=="anon" {a=$2} $1=="file" {f=$2} END{print a "," f}' "$p/memory.stat")
      printf '%s,%s,%s,%s\n' "$(date +%s.%N)" "$(cat "$p/memory.current")" "$(cat "$p/memory.swap.current")" "$kinds"
      sleep .5
    done
  }
  sample > raw/pinned-memory.csv &
  pid=$!
  trap 'kill "$pid" 2>/dev/null || true' EXIT
  rc=0
  bash scripts/build.sh "$2" "$3" pinned 6 || rc=$?
  cat "$p/memory.events" >raw/pinned-cgroup.log
  echo "pinned_exit=$rc"
  exit "$rc"
fi
archive=$(realpath "${1:?provide verified archive}")
digest=${2:?provide checked SHA-256}
free -m
systemd-run --user --wait --pipe --working-directory="$root" -p MemoryMax=5120M -p MemorySwapMax=1500M /bin/bash "$root/scripts/pinned.sh" inner "$archive" "$digest"
./pinned/build/bin/llama-cli --list-devices >raw/pinned-devices.log 2>&1
date -Is
