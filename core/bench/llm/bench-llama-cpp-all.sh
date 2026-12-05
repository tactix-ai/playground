#!/bin/bash
# 三模型统一测速（一条命令出完整表格）
# 前置：./env-check.sh 全绿；llama.cpp 已编译；三个 GGUF 已下载
# 模型来源：ModelScope（HuggingFace 在国内不可用，hf-mirror 只有 ~100 KB/s）
#   注意 7B 的 Q4_K_M 在 ModelScope 上是切片的（-00001-of-00002），只传第一个分片即可

set -e
LLAMA_DIR=${LLAMA_DIR:-$HOME/llama.cpp}
MODELS=${MODELS:-$HOME/models}

# -p 512   预填充 512 token（测 pp）
# -n 128   生成 128 token（测 tg）
# -r 3     重复 3 次取平均
# -ngl 99  全部层卸载到 GPU —— 不写这个会退化成纯 CPU 推理，慢一个数量级
# -o md    输出 markdown 表格
"$LLAMA_DIR/build/bin/llama-bench" \
  -m "$MODELS/qwen2.5-1.5b-instruct-q4_k_m.gguf" \
  -m "$MODELS/qwen2.5-3b-instruct-q4_k_m.gguf" \
  -m "$MODELS/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf" \
  -p 512 -n 128 -r 3 -ngl 99 -o md \
  | tee "$HOME/bench_all.log"

# 参考结果（2026-11，室温 16°C，MAXN_SUPER + jetson_clocks）：
#   1.5B  pp512 1899.4  tg128 44.39
#   3B    pp512  945.4  tg128 26.87
#   7B    pp512  438.1  tg128 13.67
