#!/bin/bash
# Read-only confirmation. Do not refresh package indices or install packages.
set -eu
export LC_ALL=C
cd "$(dirname "$0")/.."
mkdir -p raw/controls
for words in 'apt-get -s' 'apt-get -s --no-upgrade'; do
  file=raw/controls/apt-plan.log
  if [[ "$words" == *no-upgrade* ]]; then file=raw/controls/apt-kept.log; fi
  read -ra cmd <<< "$words install build-essential cmake curl libssl-dev git"
  {
    date -Is
    echo "${cmd[*]}"
    rc=0
    "${cmd[@]}" || rc=$?
    echo "exit=$rc"
  } >"$file" 2>&1
done
{
  date -Is
  dpkg-query -W -f='${binary:Package} ${Status} ${Version}\n' build-essential cmake curl libssl-dev git
  echo "exit=$?"
  command -v cmake
  cmake --version
  grep -E '^(CMAKE_BUILD_TYPE|GGML_CUDA|CMAKE_CUDA_ARCHITECTURES):' main/build/CMakeCache.txt
} >raw/controls/dpkg.log
