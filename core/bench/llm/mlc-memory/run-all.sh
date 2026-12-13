#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export MODEL_DIR="${MODEL_DIR:-$HOME/models/mlc-7b}"
manifest="$PWD/model.sha256"
(cd "$MODEL_DIR" && sha256sum -c "$manifest" --quiet)
out=$(mktemp -d "$HOME/mlc-memory.XXXXXXXX")
echo "Logs: $out"
cp summarize.py "$out/"
for pair in 80-512 1-2048 1-512 80-2048; do
  log="$out/$pair.log"
  if bash case.sh "${pair%-*}" "${pair#*-}" >"$log" 2>&1; then
    tail -2 "$log"
  elif grep -Fq 'Insufficient GPU memory error' "$log"; then
    grep -F 'Insufficient GPU memory error' "$log"
  else
    tail -20 "$log" >&2
    exit 1
  fi
done
python3 "$out/summarize.py"
