#!/usr/bin/env bash
# Download only the ONNX weights and JSON configuration from a pinned revision.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../deps/voice
cd ../deps/voice
revision=c6f97394e50f7b497d4c739188a49a0f1b532767
source="${HF_ENDPOINT:-https://huggingface.co}/rhasspy/piper-voices/resolve/$revision/zh/zh_CN/huayan/medium"
fetch() {
    local file="$1" digest="$2"
    if [[ -e "$file" ]]; then
        printf '%s  %s\n' "$digest" "$file" | sha256sum -c -
        return
    fi
    curl -fsSL --proto '=https' --proto-redir '=https' --max-time 180 --connect-timeout 12 --retry 2 "$source/$file" -o "$file.part"
    printf '%s  %s\n' "$digest" "$file.part" | sha256sum -c -
    mv -n "$file.part" "$file"
}
fetch zh_CN-huayan-medium.onnx 9929917bf8cabb26fd528ea44d3a6699c11e87317a14765312420be230be0f3d
fetch zh_CN-huayan-medium.onnx.json d521dc45504a8ccc99e325822b35946dd701840bfb07e3dbb31a40929ed6a82b
