#!/bin/bash
set -eu
date -Is
dpkg-query -W nvidia-jetpack
head -1 /etc/nv_tegra_release
free -m
docker run --rm -i --runtime=nvidia --network=host --ipc=host \
  -v "$HOME/models:/source:ro" docker.m.daocloud.io/dustynv/mlc:0.20.0-r36.4.0 bash -se <<'CONTAINER'
python3 - <<'SETUP'
from pathlib import Path
import shutil
src=Path('/source/mlc-7b')
dst=Path('/models/mlc-7b')
dst.mkdir(parents=True)
for f in src.iterdir():
    if f.name == 'mlc-chat-config.json':
        shutil.copyfile(f,dst/f.name)
    elif f.name != 'mlc-chat-config.json.bak':
        (dst/f.name).symlink_to(f)
lib='mlc-7b-q4f16_1-cuda.so'
Path('/models',lib).symlink_to(Path('/source',lib))
SETUP
python3 - <<'CONFIG'
import json
from pathlib import Path

path = Path("/models/mlc-7b/mlc-chat-config.json")
original = path.read_text(encoding="utf-8")
config = json.loads(original)
model = config["model_config"]
model["max_batch_size"] = 1
model["prefill_chunk_size"] = 512
config["prefill_chunk_size"] = 512

backup = path.with_suffix(".json.bak")
if not backup.exists():
    backup.write_text(original, encoding="utf-8")
path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
CONFIG
grep -E 'max_batch_size|prefill_chunk_size|context_window_size' /models/mlc-7b/mlc-chat-config.json
timeout 150 python3 -u - <<'VERIFY'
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
