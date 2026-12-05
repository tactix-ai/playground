#!/bin/bash
docker run --rm --runtime=nvidia --network=host --ipc=host \
  -v "$HOME/models:/models" \
  docker.m.daocloud.io/dustynv/mlc:0.20.0-r36.4.0 \
  bash -lc 'set -x; mlc_llm compile /models/mlc-7b --device cuda -o /models/mlc-7b-q4f16_1-cuda.so'
echo "COMPILE_EXIT=$?"
