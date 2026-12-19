#!/bin/bash
# Serialise hardware work on this Jetson. Start after build.sh has started 'main'.
set -eu
export LC_ALL=C
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
function stage(){
  local key=$1 rc=0
  shift
  echo "$(date -Is) start $key"
  "$@" >"raw/$key-driver.log" 2>&1 || rc=$?
  echo "$(date -Is) end $key rc=$rc"
  return "$rc"
}
while [ ! -e raw/main-tools.json ]; do
  if [ -e raw/main-config.json ] && ! grep -q '"exit": 0' raw/main-config.json; then exit 2; fi
  sleep 5
done
grep -q '"exit": 0' raw/main-tools.json || exit 3
stage inference bash scripts/inference.sh || true
stage matrix bash scripts/matrix.sh || true
(
 cd main
 stage_full=0
 echo "$(date -Is) start all"
 python3 -B ../scripts/measure.py main-all cmake --build build -j4 || stage_full=$?
 echo "$(date -Is) end all rc=$stage_full"
 ctest --test-dir build -N >../raw/test-list.log 2>&1 || true
 ctest --test-dir build -R '^test-quantize-fns$' --output-on-failure >../raw/ctest.log 2>&1 || true
)
archive="${1:?provide archive}"
digest="${2:?provide digest}"
if ! stage parallel bash scripts/parallel.sh "$archive" "$digest"; then
 if [ -f six/build/Makefile ] && [ -f raw/six-tools.json ] && grep -q '"stop_reason": ""' raw/six-tools.json; then
  echo "$(date -Is) resuming serialised -j2 build on six"
  (cd six && python3 -B ../scripts/measure.py recovery cmake --build build -j2 --target llama-cli llama-bench) || true
 fi
fi
if [ -x six/build/bin/llama-cli ]; then
  six/build/bin/llama-cli --list-devices >raw/six-devices.log 2>&1 || true
fi
echo "$(date -Is) done"
