#!/bin/bash
set -eu
export LC_ALL=C
image=docker.m.daocloud.io/dustynv/mlc@sha256:f75d1f6189607a378fdff74509bdb21d3f4b6cc70302b06469b9bb9c778f07a4
run=(docker run --rm --runtime=nvidia --network=none -v "$HOME/models:/models:ro" -v "$PWD/mlc.py:/test.py:ro" "$image")
mkdir "$1"
exec >"$1/session.log" 2>&1
trap 'echo exit=$?' EXIT
for case in ${CASES:-repro default o3 chat}; do
  task=stream; size=512; lib=q4f16_1-cuda
  case $case in
    repro) size=256; lib=repro;;
    o3) lib=o3;;
    chat) task=chat;;
    default) ;;
    *) exit 2;;
  esac
  echo "$case"; date -Is; nvpmodel -q; free -m
  cat /sys/class/devfreq/17000000.gpu/{min,max}_freq
  python3 -u - >"$1/$case.freq" <<'PY' &
import time,glob
while True:
    print(time.monotonic_ns(),open('/sys/class/devfreq/17000000.gpu/cur_freq').read().strip(),
          *[open(p).read().strip() for p in glob.glob('/sys/class/hwmon/*/oc3_event_cnt')])
    time.sleep(.2)
PY
  sampler=$!
  rc=0
  timeout -k 15 200 "${run[@]}" python3 -u /test.py "$size" "/models/mlc-7b-$lib.so" "$task" >"$1/$case.log" 2>&1 || rc=$?
  kill "$sampler" || true
  wait "$sampler" || true
  echo "$case rc=$rc"; free -m
  if [[ $rc != 0 ]]; then tail -10 "$1/$case.log"; exit "$rc"; fi
done
