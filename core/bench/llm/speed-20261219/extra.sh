#!/bin/bash
set -eu
export LC_ALL=C
[[ ! -e extra.log ]] || exit 1
exec >extra.log 2>&1
trap 'echo exit=$?' EXIT
date -Is; nvpmodel -q
[[ $(nvpmodel -q |tail -1) == 2 ]]
bash mlc.sh mlc || tail -15 mlc/session.log
date -Is
sha256sum ~/yolo/yolo11n.onnx > yolo.sha256
timeout 300 /usr/src/tensorrt/bin/trtexec --onnx="$HOME/yolo/yolo11n.onnx" --fp16 --duration=10 --warmUp=1000 >yolo.log 2>&1 || tail -8 yolo.log
date -Is
