# Jetson · Qwen2.5-3B-Instruct 的五种 GGUF 权重量化

## 5 分钟跑起来

在仓库根目录执行下面的命令。复算 50 个计时和 240 条指令结果只需 Python 3.9 或更新版本的标准库，无需 Jetson 或模型权重。

```bash
cd core/bench/llm/gguf-3b-20261219
python3 -I -B replay.py
python3 -I -B replay.py --pair
```

以下命令均在本目录执行。Linux 可用 `sha256sum -c SHA256SUMS` 检查内容。runs 下每个目录有两份裁过字段的实测记录。

- bench.json 保留参数及 5 次 pp512 和 5 次 tg128 的 samples_ns。每次用 token 数乘 10⁹ 除以纳秒，再算 5 次的均值。模型文件大小取 models.json 的字节数，来自下载清单，和 bench.json 的 model_size 分开记录。
- requests.jsonl 排除一条预热。case 是 llm/intents.py 中从 0 开始的题号。answer 去掉两端空白后和 target 完全相同才得分。完整延迟从发送本机 HTTP 请求前到流结束，首段延迟到首个非空内容，均不含模型启动。每题仅一次，不能推断一般能力。

只看标题的两份权重，可用 `python3 -I -B replay.py --pair`。原始记录的关键输出为 Q4_K_M 的 24.14 tok/s、Q3_K_M 的 18.44 tok/s 和降幅 23.6%。按两组中未舍入的平均速率计算。生成 128 个 token 的平均耗时差为 +1.64 秒。两款 Q4 在 48 题中各命中 27 题，共同命中 24 题。timings 中保留 cache_n 和 predicted_n，用来检查前缀复用与输出长度。

## 准备板端程序

以下在已装 JetPack 和 CUDA 工具链的 Jetson 上执行。实测 Orin Nano Super 8GB，JetPack 6.2.1，L4T R36.4.3，MAXN_SUPER。开始前用 Bash 检查编译依赖和功耗模式，缺包按[编译教程](https://juejin.cn/post/7716844684623282186)补齐。实验采样的 GPU 为 1,020 MHz、CPU 为 1,728 MHz。室温未记录。请在板上无其他实验负载时测量。下面的检查只读取功耗模式和频率。

```bash
dpkg-query -W -f='${binary:Package} ${Status} ${Version}\n' build-essential cmake curl libssl-dev git
/usr/local/cuda/bin/nvcc --version
sudo nvpmodel -q
sudo jetson_clocks --show
```

已按[编译记录](https://juejin.cn/post/7716844684623282186)装好 CUDA b12233 的读者，可将 LLAMA_DIR 设为包含 build/bin 的源码目录，并确认已有 llama-bench 和 llama-server。原教程的两个默认目标没有包含 llama-server。若缺少它，可在同一构建目录补编 `cmake --build "$LLAMA_DIR/build" -j4 --target llama-server`。首次构建可在本目录执行下列 Bash 命令。保持这个 shell 打开。

```bash
set -eu
commit=5f490d7bfe78844e6390c869454c149fd7e003a8
build_root=$(mktemp -d "$HOME/llama-b12233.XXXXXXXX")
export LLAMA_DIR="$build_root/src"
mkdir "$LLAMA_DIR"
curl -fLSs --retry 2 "https://github.com/ggml-org/llama.cpp/archive/$commit.tar.gz" -o "$build_root/src.tgz"
echo "2465457fd509247f0a6de4345172063aeed9594d2e214937d6bad997bafce6a6  $build_root/src.tgz" | sha256sum -c -
tar -xzf "$build_root/src.tgz" --strip-components=1 -C "$LLAMA_DIR"
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build "$LLAMA_DIR/build" -j4 --target llama-bench llama-server
test -x "$LLAMA_DIR/build/bin/llama-bench"
test -x "$LLAMA_DIR/build/bin/llama-server"
echo "$LLAMA_DIR"
```

新构建和已有构建都要做这一步。若另开终端，先用 `export LLAMA_DIR="/实际源码目录"` 恢复上面打印的路径。在本目录运行，缓存中应为 Release、CUDA 开启、架构 87。

```bash
set -eu
export LLAMA_DIR="${LLAMA_DIR:?先设置源码目录}"
grep -E '^(CMAKE_BUILD_TYPE|GGML_CUDA|CMAKE_CUDA_ARCHITECTURES):' "$LLAMA_DIR/build/CMakeCache.txt"
sha256sum "$LLAMA_DIR"/build/bin/llama-{bench,server}
```

从 tar 包构建的程序可能显示 `build_commit: unknown`。请保留源码压缩包 SHA-256、编译选项、路径和程序散列。不同工具链下程序散列可能不同。程序启动后还要在输出目录的 server.log 里检查 `n_threads = 6` 和 `n_slots = 1, n_ctx_slot = 2048`。这个包按原实验脚本整理，尚未在全新 Jetson 系统从头执行整套安装流程。

## 从权重重跑

在本目录继续使用同一个 Bash 会话。下载五份 GGUF 共约 11 GiB，另留输入、源码及构建空间。weights.py 调用 curl，优先取 ModelScope 文件版本，失败则尝试 master，两种路径都核对锁定的长度和 SHA-256。可预先把已有同名文件放进 models 目录，用 `python3 weights.py --check-only` 检查。此目录不包含模型权重。

```bash
set -eu
test -x "${LLAMA_DIR:?先导出 LLAMA_DIR}/build/bin/llama-bench"
test -x "$LLAMA_DIR/build/bin/llama-server"
export TACTIX_MODELS="$PWD/models"
python3 weights.py
out=$(mktemp -d)
echo "$out"
for q in q4_k_m q5_k_m q4_0 q8_0 q3_k_m; do
  mkdir "$out/$q"
  LAB_OUT="$out/$q" python3 llm/trial.py "$q" bench
done
for q in q4_k_m q5_k_m q4_0 q8_0 q3_k_m; do
  LAB_OUT="$out/$q" python3 llm/trial.py "$q" intent
done
python3 -I -B replay.py "$out"
```

如果只做文章中的两份权重短测，执行文章的循环和 `python3 -I -B replay.py --pair "$out"`，直接读取该目录下的 q4_k_m.json 和 q3_k_m.json。上面的五组完整跑法每组有独立子目录，直接传目录，不加 `--pair`。两种跑法分别使用新的输出目录。

llm/trial.py 只调整了模型与程序的目录和参数别名。Q4_K_M 在原实验的别名为 base。五个模型分别运行，不同时驻留。bench 的命令为 `llama-bench -m FILE -ngl 99 -p 512 -n 128 -r 5 -fa 1 -o json`。脚本核对 CUDA、线程 6、批大小 2048、微批大小 512、n_depth=0、type_k=type_v=f16、KV 卸载、Flash Attention、GPU 层数参数和每项五次计时。若报错，先核对对应 JSON 的字段和构建选项。计时可能有波动，脚本不要求跑出相同的速度。

intent 是单槽 llama-server，CUDA，GPU 卸载上限 99，Flash Attention 开，窗口 2,048 token，FP16 KV。ChatML，temperature 0，seed 42，最多 32 token，关闭请求级前缀复用。六类手写指令各 8 条，预热后按种子 20261219 打乱。答案直接作为文本核对，不会执行设备操作。对比新旧结果时按题号配对。若缺失模型、目录被复用或服务器启动失败，检查权重散列和输出目录下的 server.log，换新目录重跑。
