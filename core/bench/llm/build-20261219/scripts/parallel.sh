#!/bin/bash
# Optional comparison on a Jetson with systemd user services and cgroup v2.
set -eu
export LC_ALL=C
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
if [ "${1:-}" = inner ]; then
    p=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
    for f in memory.max memory.swap.max memory.events; do echo "$f"; cat "$p/$f"; done
    test "$(cat "$p/memory.max")" = 5368709120
    test "$(cat "$p/memory.swap.max")" = 1572864000
    rc=0
    bash scripts/build.sh "$2" "$3" six 6 || rc=$?
    cat "$p/memory.events" >raw/six-cgroup.log
    echo "six_exit=$rc"
    exit "$rc"
fi
archive=${1:?provide b12233 path}
digest=${2:?provide sha256}
free -m
systemd-run --user --wait --pipe --working-directory="$root" -p MemoryMax=5120M -p MemorySwapMax=1500M /bin/bash "$root/scripts/parallel.sh" inner "$archive" "$digest"
