#!/bin/bash
set -eu
export LC_ALL=C
exec >yolo-fast.log 2>&1
trap 'echo exit=$?' EXIT
date -Is; nvpmodel -q
/usr/src/tensorrt/bin/trtexec --onnx="$HOME/yolo/yolo11n.onnx" --fp16 --duration=10 --warmUp=1000 --builderOptimizationLevel=0
