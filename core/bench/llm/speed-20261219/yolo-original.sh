#!/bin/bash
set -eu
export LC_ALL=C
exec >yolo-original.log 2>&1
trap 'echo exit=$?' EXIT
date -Is; nvpmodel -q; free -m
cat /sys/class/devfreq/17000000.gpu/{min,max}_freq
cd "$HOME/yolo"
/usr/src/tensorrt/bin/trtexec --onnx=yolo11n.onnx --fp16
