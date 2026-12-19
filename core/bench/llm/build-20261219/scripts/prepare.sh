#!/bin/bash
set -eu
export LC_ALL=C
file=$(realpath "$1")
echo "archive $file"
sha=2465457fd509247f0a6de4345172063aeed9594d2e214937d6bad997bafce6a6
work=$(mktemp -d "$PWD/checked.XXXXXXXX") &&
  cd "$work" &&
  cp "$file" source.tar.gz &&
  echo "$sha  source.tar.gz" | sha256sum -c - &&
  gzip -t source.tar.gz &&
  mkdir src &&
  tar -xzf source.tar.gz --strip-components=1 -C src &&
  cd src && pwd || exit 1
test -f CMakeLists.txt
uname -m
dpkg-query -W nvidia-jetpack nvidia-l4t-core
cmake --version
g++ --version
/usr/local/cuda/bin/nvcc --version
nvpmodel -q
free -m
git get-tar-commit-id < <(gzip -dc ../source.tar.gz)
