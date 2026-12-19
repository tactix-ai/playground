#!/bin/bash
set -eu
image=docker.m.daocloud.io/dustynv/mlc@sha256:f75d1f6189607a378fdff74509bdb21d3f4b6cc70302b06469b9bb9c778f07a4
mkdir chunk
exec >chunk/session.log 2>&1
trap 'echo exit=$?' EXIT
date -Is; nvpmodel -q; free -m
timeout -k 20 900 docker run --rm -i --network=none --runtime=nvidia -v "$HOME/models:/models:ro" -v "$PWD/mlc.py:/test.py:ro" "$image" bash -se <<'INNER'
python3 - <<'PY'
import json
from pathlib import Path
d=Path('/tmp/compile')
d.mkdir()
for f in Path('/models/mlc-7b').iterdir():
    if f.name=='mlc-chat-config.json':
        c=json.loads(f.read_text())
        c['model_config']['prefill_chunk_size']=c['prefill_chunk_size']=1024
        c['model_config']['max_batch_size']=1
        (d/f.name).write_text(json.dumps(c))
    else: (d/f.name).symlink_to(f)
PY
mlc_llm compile /tmp/compile --device cuda --opt O2 -o /tmp/chunk.so
sha256sum /tmp/chunk.so
date -Is
timeout -k 10 160 python3 -u /test.py 1024 /tmp/chunk.so stream
INNER
