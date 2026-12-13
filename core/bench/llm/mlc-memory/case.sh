#!/bin/bash
set -eu
batch=${1:?batch}
chunk=${2:?chunk}
echo "batch=$batch chunk=$chunk"
cd "$(dirname "$0")"
image="docker.m.daocloud.io/dustynv/mlc@sha256:f75d1f6189607a378fdff74509bdb21d3f4b6cc70302b06469b9bb9c778f07a4"
date -Is
dpkg-query -W nvidia-jetpack
head -1 /etc/nv_tegra_release
free -m
docker run --rm -i -e BATCH="$batch" -e CHUNK="$chunk" --runtime=nvidia --network=host --ipc=host \
  -v "${MODEL_DIR:-$HOME/models/mlc-7b}:/source/mlc-7b:ro" \
  -v "$PWD/base-config.json:/base-config.json:ro" "$image" bash -se <<'CONTAINER'
python3 - <<'SETUP'
from pathlib import Path
import shutil
src=Path('/source/mlc-7b')
dst=Path('/models/mlc-7b')
dst.mkdir(parents=True)
for f in src.iterdir():
    if f.name == 'mlc-chat-config.json':
        shutil.copyfile('/base-config.json',dst/f.name)
    elif f.name != 'mlc-chat-config.json.bak':
        (dst/f.name).symlink_to(f)

SETUP
python3 - <<'CONFIG'
import os, json
from pathlib import Path

path = Path("/models/mlc-7b/mlc-chat-config.json")
original = path.read_text(encoding="utf-8")
config = json.loads(original)
model = config["model_config"]
model["max_batch_size"] = int(os.environ["BATCH"])
model["prefill_chunk_size"] = int(os.environ["CHUNK"])
config["prefill_chunk_size"] = int(os.environ["CHUNK"])

backup = path.with_suffix(".json.bak")
if not backup.exists():
    backup.write_text(original, encoding="utf-8")
path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
CONFIG
grep -E 'max_batch_size|prefill_chunk_size|context_window_size' /models/mlc-7b/mlc-chat-config.json
timeout 900 mlc_llm compile /models/mlc-7b --device cuda -o /models/mlc-7b-q4f16_1-cuda.so
date -Is
timeout -k 10 150 python3 -u - <<'VERIFY'
from mlc_llm import MLCEngine

model = "/models/mlc-7b"
engine = MLCEngine(model=model, device="cuda", mode="local",
                   model_lib="/models/mlc-7b-q4f16_1-cuda.so")
try:
    for chunk in engine.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "在 Transformer 自回归推理中，KV 缓存保存了什么？用一句中文回答。"}],
        max_tokens=128,
        stream=True,
    ):
        for choice in chunk.choices:
            print(choice.delta.content or "", end="", flush=True)
    print()
finally:
    engine.terminate()
VERIFY
CONTAINER
