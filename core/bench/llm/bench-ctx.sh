#!/bin/bash
# 上下文长度（2K / 4K / 8K）对生成速度与内存的影响
#
# 回答两个问题：
#   1. 历史变长之后，生成速度掉多少？（P1 语音助手窗口设多大）
#   2. 8GB 上 8K 到底装不装得下？（KV cache + compute buffer 实测）
#
# 前置：./env-check.sh 全绿；GGUF 已下载；llama.cpp 已编译
# 用法：./bench-ctx.sh [all|3b|7b]
#
# 读数说明：
#   -d N   把 KV cache 先填到 N token 深度再测，模拟「有 N token 历史」时的解码
#   深度 0 那一行应与基线一致（3B 26.9 / 7B 13.6），这是自检

set -u
LLAMA_DIR=${LLAMA_DIR:-$HOME/llama.cpp}
MODELS=${MODELS:-$HOME/models}
OUT=${OUT:-$HOME/bench_ctx}
WHICH=${1:-all}

mkdir -p "$OUT"
BENCH="$LLAMA_DIR/build/bin/llama-bench"
CLI="$LLAMA_DIR/build/bin/llama-cli"
ts() { date '+%Y-%m-%d %H:%M:%S'; }

M_3B="$MODELS/qwen2.5-3b-instruct-q4_k_m.gguf"
M_7B="$MODELS/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"

echo "=== ctx bench start $(ts) ==="
echo "cpu_min=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) cpu_max=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq)"
echo "mem_avail=$(free -m | awk 'NR==2{print $7}') MB"
echo "tj=$(awk '{printf "%d", $1/1000}' /sys/class/thermal/thermal_zone8/temp)°C"
echo "容器: $(docker ps --format '{{.Names}}' 2>/dev/null | tr '\n' ' ')"
echo

speed() {  # $1=tag $2=model
  echo "--- [$1] 深度扫描 0/2K/4K/8K  $(ts) ---"
  # -p 512 -n 128 与基线一致；-r 2 是为了控总时长（8192 深度单轮要 30-60s）
  "$BENCH" -m "$2" -ngl 99 -p 512 -n 128 -r 2 \
      -d 0 -d 2048 -d 4096 -d 8192 -o md 2>&1 | tee "$OUT/speed-$1.md"
  echo "[$1] 深度扫描 rc=${PIPESTATUS[0]}"
  echo

  echo "--- [$1] 长 prompt 预填充 2K/4K  $(ts) ---"
  # 首 token 延迟由 pp 决定：历史 4K 时预填充一次要多久
  "$BENCH" -m "$2" -ngl 99 -p 2048 -n 32 -r 2 -d 0 -o md 2>&1 | tee "$OUT/prefill-$1-2k.md"
  "$BENCH" -m "$2" -ngl 99 -p 4096 -n 32 -r 2 -d 0 -o md 2>&1 | tee "$OUT/prefill-$1-4k.md"
  echo "[$1] 预填充 rc=${PIPESTATUS[0]}"
  echo
}

mem() {  # $1=tag $2=model
  # llama-bench -v 的 stderr 里有 KV buffer / compute buffer / model buffer 的真实分配值
  # 用 p=8 n=1，取 d=ctx-9，让 llama_context 的 n_ctx 正好落在 2048/4096/8192
  for ctx in 2048 4096 8192; do
    local d=$((ctx - 9))
    local log="$OUT/mem-$1-ctx$ctx.log"
    echo "--- [$1] ctx=$ctx 装载 $(ts) ---"
    "$BENCH" -m "$2" -ngl 99 -p 8 -n 1 -r 1 -d "$d" -v -o md \
        >"$OUT/mem-$1-ctx$ctx.md" 2>"$log"
    local rc=$?
    echo "[$1 ctx=$ctx] rc=$rc"
    grep -aE "n_ctx + =|KV buffer size|model buffer size|compute buffer size" "$log" | head -4
    echo
  done
}

case "$WHICH" in
  3b)  speed 3b "$M_3B"; mem 3b "$M_3B" ;;
  7b)  speed 7b "$M_7B"; mem 7b "$M_7B" ;;
  all) speed 3b "$M_3B"; mem 3b "$M_3B"; speed 7b "$M_7B"; mem 7b "$M_7B" ;;
  *) echo "用法: $0 [all|3b|7b]"; exit 2 ;;
esac

echo "=== 内存摘要 ==="
for f in "$OUT"/mem-*.log; do
  [ -f "$f" ] || continue
  echo "## $(basename "$f")"
  grep -aE "n_ctx |kv_cache|kv_size|KV self|compute buffer|CUDA0 model buffer|graph splits" "$f" | head -8
  echo
done

echo "=== ctx bench done $(ts) ==="
echo "tj=$(awk '{printf "%d", $1/1000}' /sys/class/thermal/thermal_zone8/temp)°C  mem_avail=$(free -m | awk 'NR==2{print $7}') MB"
echo "⚠️ 静置 60 秒后再采 idle 温度，风扇有热惯性"
