#!/bin/bash
exec > ~/mlc_repro2.log 2>&1
cd "$HOME/models"

python3 - <<'EOF'
import json, os
p = os.path.expanduser("~/models/mlc-7b/mlc-chat-config.json")
d = json.load(open(p))
d["model_config"]["max_batch_size"] = 1
d["model_config"]["prefill_chunk_size"] = 256
d["prefill_chunk_size"] = 256
json.dump(d, open(p, "w"), indent=2)
print("配置: max_batch_size=1, prefill_chunk_size=256")
EOF

echo "=== 重编译 $(date +%H:%M:%S) ==="
docker run --rm --runtime=nvidia --network=host --ipc=host \
  -v "$HOME/models:/models" \
  docker.m.daocloud.io/dustynv/mlc:0.20.0-r36.4.0 \
  bash -lc 'mlc_llm compile /models/mlc-7b --device cuda -o /models/mlc-7b-repro.so' 2>&1 | grep -E "Generated|Total memory|Error" 
echo "=== 编译结束 $(date +%H:%M:%S) ==="

echo "=== 复现官方测试 $(date +%H:%M:%S) ==="
docker run --rm --runtime=nvidia --network=host --ipc=host \
  -v "$HOME/models:/models" -v "$HOME:/host" \
  docker.m.daocloud.io/dustynv/mlc:0.20.0-r36.4.0 \
  bash -lc 'python3 -u /host/mlc_repro.py /models/mlc-7b-repro.so' 2>&1 | grep -vE "INFO|WARNING|config.cc"
echo "REPRO_DONE $(date +%H:%M:%S)"
