#!/bin/bash
set -eu
for target in 5200 4900; do
   python3 memory.py "$target" >"mem-$target.log" 2>&1 || tail -3 "mem-$target.log"
done
