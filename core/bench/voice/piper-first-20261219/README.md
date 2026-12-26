# Jetson · Paraformer + Qwen + Piper 的两种合成时机

## 5 分钟跑起来

在仓库根目录运行以下命令。只需 Python 3.9 或更新版本的标准库，复算无需 Jetson。后续命令都从本目录执行。

```bash
cd core/bench/voice/piper-first-20261219
python3 -I -B replay.py
```

Linux 可用 `sha256sum -c SHA256SUMS` 核验文件。config.json 记录模型、版本、提示词和线程，cases.jsonl 保留合成输入文本、转写、回复、WAV 摘要和事件计时。无权重、音频或私人录音。

单调时钟从读 WAV 前开始，events 和 pieces 的 start_s 相对此起点。pieces 中的 chunk_ready_s 相对该段合成开始。首段 PCM 就绪时间等于第一段 start_s 加上它的 chunk_ready_s[0]。complete_s 取收到模型结束事件、所有段落合成完并拼接 PCM 后的时间。两个时间均不含录音、判停、模型启动、写盘及播放。首段是合成器产出第一个字节块的时刻，演示程序最后才写 WAV。

原始记录的前两行统计如下，单位 ms。各列依次为整段中位数、分句中位数、配对差中位数、配对差最小值、最大值和提前对数。每对先用整段减分句，再汇总 12 个差值。

```text
first_pcm_s 1039.886 826.146 209.178 201.343 214.003 12/12
complete_s 1195.540 983.303 207.469 198.100 212.603 12/12
```

## 准备板端程序

以下在已装 JetPack 和 CUDA 工具链的 Jetson 上执行。实测 Orin Nano Super 8GB，JetPack 6.2.1，L4T R36.4.3，MAXN_SUPER。开始前用 Bash 检查编译依赖和功耗模式，缺包按[编译教程](https://juejin.cn/post/7716844684623282186)补齐。实验采样的 GPU 为 1,020 MHz、CPU 为 1,728 MHz。室温未记录。请在板上无其他实验负载时测量。下面的检查只读取功耗模式和频率。

```bash
dpkg-query -W -f='${binary:Package} ${Status} ${Version}\n' build-essential cmake curl libssl-dev git
/usr/local/cuda/bin/nvcc --version
sudo nvpmodel -q
sudo jetson_clocks --show
```

已按[编译记录](https://juejin.cn/post/7716844684623282186)装好 CUDA b12233 的读者，可将 LLAMA_DIR 设为包含 build/bin 的源码目录，并确认已有 llama-bench 和 llama-server。原教程的两个默认目标没有包含 llama-server。若缺少它，可在同一构建目录补编 `cmake --build "$LLAMA_DIR/build" -j4 --target llama-server`。首次构建可在本文目录执行下列 Bash 命令。保持这个 shell 打开。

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

新构建和已有构建都要做这一步。若另开终端，先用 `export LLAMA_DIR="/实际源码目录"` 恢复上面打印的路径。在本文目录运行，缓存中应为 Release、CUDA 开启、架构 87。

```bash
set -eu
export LLAMA_DIR="${LLAMA_DIR:?先设置源码目录}"
grep -E '^(CMAKE_BUILD_TYPE|GGML_CUDA|CMAKE_CUDA_ARCHITECTURES):' "$LLAMA_DIR/build/CMakeCache.txt"
sha256sum "$LLAMA_DIR"/build/bin/llama-{bench,server}
```

从 tar 包构建的程序可能显示 `build_commit: unknown`。请保留源码压缩包 SHA-256、编译选项、路径和程序散列。不同工具链下程序散列可能不同。程序启动后还要在输出目录的 server.log 里检查 `n_threads = 6` 和 `n_slots = 1, n_ctx_slot = 2048`。本目录按原实验脚本整理，尚未在全新 Jetson 系统从头执行整套安装流程。

## 准备三款模型

在 Linux aarch64、CPython 3.10、Bash 下从本文目录执行。需要 venv 和 pip。先按下面命令核对平台，使用全新的虚拟环境和空的 deps/asr/python 目录。Qwen 权重清单在 models.json。Paraformer 和 Piper 分别按 asr/fetch.py 和 voice/fetch.sh 内的固定版本和摘要获取，推理时不联网。模型使用范围请查阅各自模型卡。

```bash
set -eu
python3 -c 'import platform,sys; print(platform.machine(),sys.version); sys.exit(0 if (platform.machine(),sys.version_info[:2]) == ("aarch64",(3,10)) else "需要 Jetson aarch64 和 Python 3.10")'
export TACTIX_MODELS="$PWD/models"
export TACTIX_ASR_DEPS="$PWD/deps/asr"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==1.26.4 scipy==1.15.3 piper-tts==1.3.0 \
  onnxruntime==1.23.2 opencc-python-reimplemented==0.1.7
python3 -m pip install --only-binary=:all: --require-hashes \
  --target "$TACTIX_ASR_DEPS/python" -r asr/sherpa-aarch64.txt
PYTHONPATH="$TACTIX_ASR_DEPS/python" python3 -m pip check
PYTHONPATH="$TACTIX_ASR_DEPS/python" python3 -c 'import numpy, scipy, opencc, sherpa_onnx, onnxruntime, piper.voice'
python3 weights.py q4_k_m
python3 asr/fetch.py paraformer
bash voice/fetch.sh
(cd voice && python3 -B -m unittest -v test_demo)
```

原实验访问上游时遇到 `curl: (28) Failed to connect to huggingface.co port 443 after 6212 ms: 连接超时`。相同网络问题可改用 `python3 asr/fetch.py --host hf-mirror.com paraformer` 和 `HF_ENDPOINT=https://hf-mirror.com bash voice/fetch.sh`，两者仍校验散列。若已有同名文件且校验失败，先将旧文件另存，再获取并检查。不要跳过校验。

## 重新合成输入和测量

继续在同一个虚拟环境、同一目录运行。Piper Huayan medium 固定两项噪声参数为 0，合成 22,050 Hz PCM16 单声道输入，按 320/441 重采样到 16 kHz。执行时会启动一个只监听本机的 llama-server，结束时回收。原实验在全部计时结束后另做了中断试验，下面省略该项。

```bash
set -eu
test -x "${LLAMA_DIR:?先按 README 导出 LLAMA_DIR}/build/bin/llama-server"
: "${TACTIX_MODELS:?先按 README 设置模型目录并激活虚拟环境}"
python3 weights.py --check-only q4_k_m
out=$(mktemp -d)
echo "$out"
python3 voice/tts.py fixture --threads 2 --out "$out/inputs"
python3 voice/demo.py --asr paraformer --llm 3b --mode both \
  --asr-threads 4 --tts-threads 2 --inputs "$out/inputs" --out "$out/run"
python3 voice/audit.py --inputs "$out/inputs" "$out/run"
python3 -I -B replay.py "$out/run/cases.jsonl"
```

12 条指令每条跑两次，交替切换哪种策略先跑，每种策略只有一次。voice/audit.py 检查新生成的 12 份输入和 24 份输出 WAV。replay.py 从同目录的 info.json 读取模型、提示词和线程配置。它核对配对输入、文本、结束信号、分句数和时间戳。若同一条指令的两份转写或回复不同，汇总会停止。可按 key 对比 transcript 和 reply。

脚本分别报告本轮输入 WAV 与归档相同的条数、本轮两种策略输出 WAV 相同的对数。比较的是 WAV 文件摘要。stimuli.jsonl 还含有每次变化的耗时，整份清单的摘要只用于本轮自检。另换录音或改变回复句数需单独设计测试，不能套用这 12 条的专用校验。
