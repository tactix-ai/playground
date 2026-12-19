# Jetson Orin Nano Super 8GB 上的 Qwen2.5 速度和能耗复测

2026 年 12 月 19 日，JetPack 6.2.1+b38、L4T R36.4.3、CUDA 12.6。除切档对照外均在 MAXN_SUPER 下运行，已执行 jetson_clocks。室温未记录。使用单路 Qwen2.5-Instruct。见[系统读数](raw/versions.txt)和[程序、GGUF、模型库及提示词摘要](raw/hashes.txt)。

| 问题 | 本机结果 | 从哪里核对 |
| --- | --- | --- |
| 7B 用参考脚本的 1,024 token 分块能跑多快？ | MLC 0.20.0，q4f16_1，2,048 上下文。四条短续写的解码均值 **16.12 tok/s** | [编译和逐次日志](raw/chunk/session.log) · [分块对照图](mlc.png) |
| 512 分块下 O2 和 O3 差多少？ | 16.19 和 16.21 tok/s。均值之差在取整前约 0.014 tok/s | [MLC 逐次结果](mlc.csv) · [llama.cpp 同题对照](compare.csv) |
| 3B、7B 输出 40 个 token 需要多久？ | b12233 的中文流式请求分别为 1.69 和 3.16 秒，各 5 次平均 | [短请求](short.csv) · [独立跑分](bench.csv) |
| 7B 输出 128 个 token 要多少电？ | 15W、25W、MAXN_SUPER 依次为 212.28、197.17、197.53 J，每档 5 次平均 | [逐请求记录](requests.csv) · [功耗模式图](modes.png) · [三模型图](energy.png) |
| 系统可用内存低于 5.3 GB 是否一定无法启动？ | 两次均完成预热和四次问答。允许使用 Swap，不能据此保证长期稳定 | [4,897 MiB](raw/mlc-memory-4900/session.log) · [5,200 MiB](raw/mlc-memory-5200/session.log) |

## 普通电脑离线复算

进入本目录。Python 3.10 或更新版本，无需第三方包或 GPU。第一条命令重建五张 CSV，第二条检查本轮样本数、事件计数、引擎读数和请求积分。不要使用 Python 的 -O 选项，以免跳过断言。

```bash
python3 -B analyze.py raw
python3 -B verify.py
```

- [mlc.csv](mlc.csv) 中，`chunk/session` 是 1,024 分块，`mlc/repro` 是 256，`mlc/default` 和 `mlc/o3` 是 512。每组 i=0 是预热，后四条才计入续写结果。chat 用另一条中文提示词和非流式接口，单列计算。
- [compare.csv](compare.csv) 来自 llama.cpp 的回环 HTTP 接口。两边都取同四条英文输入，每条输出 128 个 token。外部解码速度为 127 除以首末内容事件间隔，首事件等待时间从发起请求算起。`tok_s` 计整个调用，`engine_decode_tps` 是 MLC 自报值。英文请求均核对了事件数。中文短请求记录到 39 个结束前事件和 40 个输出 token，长度按服务端计数。
- [bench.csv](bench.csv) 取各次 samples_ns 计算均值与样本标准差。original 为保留的 11 月构建，maxn 为 b12233。7B tg32 的 ngl 为 -1、0、99，分别对应[省略参数](raw/original/default.json)、[显式 0](raw/original/cpu.json)、[显式 99](raw/short/gpu.json)。第三组稍后单独补跑。
- [requests.csv](requests.csv) 的 maxn 是第一次三模型实验，mode-0、mode-1、mode-2 是随后独立启动的三档实验。每组先生成 32 个 token 预热，再发 5 次非流式 HTTP 请求，每次强制生成 128 个 token。温度参数为 0，种子 42，关闭提示词复用。测量包含预填充和本机传输，排除加载、预热与空闲间隔。
- 从 VDD_IN 读 mV 和 mA，相乘除以一百万得到 W。采样线程每次读取后等待 50 ms，以读数前后的单调时钟中点记时。按请求起止插值，用梯形积分算 J，不扣空闲功率。缺端点或跨越 250 ms 以上采样间隙时检查失败。组平均功率为总焦耳数除以总秒数，能效为 640 除以总焦耳数。OC3 取每个请求内首末采样的差值。采样不能排除瞬间的频率或电流变化。

## 在 Jetson 上重测标题数字

只测 1,024 分块时，**无需预编译的模型库，也无需 llama.cpp**。需要 Docker、NVIDIA 容器运行时、可用的 GPU 以及模型下载工具。先确认设备空闲。下列脚本均在本目录的独立副本执行，保留原始归档。本机 mode 2 为 MAXN_SUPER，其他板子先检查模式名称。切换模式后要重新锁频。

```bash
run=$(mktemp -d "$HOME/speed.XXXXXXXX")
cp ./*.py ./*.sh model.sha256 "$run/"
cd "$run"
nvpmodel -q
sudo jetson_clocks --show
free -m
docker ps
```

若需要对齐本轮条件，在对应模式下执行 `sudo jetson_clocks`，再看频率上下限。准备[MLC 格式权重和镜像](https://juejin.cn/post/7719030909081518106)。脚本使用固定镜像摘要，容器内禁网，模型目录只读。已有权重可跳过下载。清单沿用 12 月 13 日实验，涵盖 93 个权重、索引和分词器文件。起始配置由下载的模型提供，脚本在容器临时目录单独调整分块和批上限。

```bash
# 可在已激活的 Python 虚拟环境里安装 modelscope
python3 -m pip install modelscope
modelscope download --model mlc-ai/Qwen2.5-7B-Instruct-q4f16_1-MLC --local_dir "$HOME/models/mlc-7b"
manifest="$PWD/model.sha256"
(cd "$HOME/models/mlc-7b" && sha256sum -c "$manifest")
```

提示词取自 [jetson-containers 固定版本](https://github.com/dusty-nv/jetson-containers/blob/271f90d3cc8635283ced920dd34d98f739262190/data/prompts/completion_16.json)。以下命令不会覆盖已有文件。校验失败时先核对来源。

```bash
mkdir -p "$HOME/models/prompts"
prompt="$HOME/models/prompts/completion_16.json"
if [ ! -e "$prompt" ]; then
  curl -fL 'https://raw.githubusercontent.com/dusty-nv/jetson-containers/271f90d3cc8635283ced920dd34d98f739262190/data/prompts/completion_16.json' -o "$prompt"
fi
echo "574147b6f1d319c6b9c151e33d01045d030bf868e0727d225bc0d07182af911f  $prompt" | sha256sum -c -
```

两次文件校验通过后执行下面的命令。编译和推理输出都写入日志，编译需要几分钟。另开终端可以跟踪 `tail -f chunk/session.log`。最后的 Python 命令只汇总四条正式续写。

```bash
bash chunk.sh
grep 'The actual engine mode' chunk/session.log
python3 - <<'PY'
import json, statistics
with open('chunk/session.log') as f:
    rows = [json.loads(line[4:]) for line in f if line.startswith('ROW ')]
assert [r['i'] for r in rows] == list(range(5))
rates = []
for r in rows[1:]:
    events = r['events']
    n = r['usage']['completion_tokens']
    assert len(events) == n == 128 and all(size for _, size in events)
    rates.append((n-1)*1e9/(events[-1][0]-events[0][0]))
print(f'{statistics.mean(rates):.2f} ± {statistics.stdev(rates):.2f} tok/s')
PY
```

[参考脚本](https://github.com/dusty-nv/jetson-containers/blob/271f90d3cc8635283ced920dd34d98f739262190/packages/llm/mlc/benchmark.sh)的默认 MLC 版本和量化与这轮不同。本轮设置 local、单序列、禁前缀缓存，另用一句话预热，不能单凭这组差值定位历史性能差距。

### 可选的 MLC 对照

下面三份 .so 是本机早期生成的文件，不随仓库分发。需要复跑这些组时，可按[模型库编译步骤](https://juejin.cn/post/7719030909081518106)在同一个镜像内分组构建，顶层和 model_config 的 prefill_chunk_size 都要改，max_batch_size 设 1。每次用对应配置执行 `mlc_llm compile /models/mlc-7b --device cuda -o /models/文件名`，O3 组加 `--opt O3`。默认等级见 [flags.txt](raw/flags.txt)。

| 文件名（相对 ~/models） | 分块（token） | 编译选项 |
| --- | ---: | --- |
| mlc-7b-repro.so | 256 | 默认 |
| mlc-7b-q4f16_1-cuda.so | 512 | 默认 |
| mlc-7b-o3.so | 512 | --opt O3 |

在副本中运行 `bash mlc.sh mlc`。中文聊天使用默认 512 库，容量 8,192，上限 128 三次、256 一次。可选的 `bash memory.sh` 会在宿主机临时申请可换出的匿名内存，尝试让可用内存接近 5,200 和 4,900 MiB。仅在空闲设备运行。申请量超过 1,300 MiB 或 Swap 剩余不超过 2,200 MiB 会跳过。分别检查 mem-*.log 和 mlc-memory-*/session.log，容器启动前的 available 取自 free -m，跳过或失败均不能计作成功。

## 在 Jetson 上测 llama.cpp 与功耗

按[编译教程](https://juejin.cn/post/7716844684623282186)配置 [b12233](https://github.com/ggml-org/llama.cpp/tree/5f490d7bfe78844e6390c869454c149fd7e003a8)，将 LLAMA_DIR 指向实际源码目录。程序自报 commit unknown，核对[源码记录](https://github.com/tactix-ai/playground/blob/420a85f11ea2a33921d0c903fdc5ce83c23a5097/core/bench/llm/context-b12233/source.txt)。三款 Qwen2.5-Instruct GGUF Q4_K_M 放在 ~/models，文件名和摘要见 [hashes.txt](raw/hashes.txt)。[7B 的两个分片](https://modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct-GGUF/files)必须同目录。英文对照也需要上面的提示词文件。

```bash
export LLAMA_DIR="$HOME/tagtest-b12233/llama.cpp"  # 按实际位置修改
cmake --build "$LLAMA_DIR/build" -j4 --target llama-bench llama-server
python3 compare.py >compare.jsonl 2>compare.log
bash fan.sh >fan.csv
bash llama.sh maxn
```

仅有 7B 可用 `TAGS=7b bash llama.sh maxn` 替换最后一条。测中文短请求可用 `for m in 1.5b 3b 7b; do SHORT_MODEL=$m python3 short.py >"$m.jsonl" 2>"$m.log"; done`。short.py 也会读取提示词文件。预热 16 个 token，正式每次固定 40 个。

**切档会改变板子运行状态。** 仅适用于已核实 [0、1、2 号模式](raw/modes.txt) 分别为 15W、25W、MAXN_SUPER，初始为已锁频 MAXN_SUPER 的本机配置。单独执行 `bash run-modes.sh`，需要交互式 sudo。脚本按上述顺序执行，每档独立起服务，退出时尝试恢复 MAXN_SUPER 和锁频。结束或中断后均应检查 nvpmodel 和频率。风扇与采样脚本的 sysfs 路径按本机布局，其他版本先核实传感器编号。

11 月快照没有固定下载地址。只有保留了同一构建且位于 ~/llama.cpp 时才执行 baseline.sh 和 short.sh 的旧版 tg32 对照。raw/bench_pw_* 是历史补档，未参与新一轮的能耗计算。

## 其他资料

- YOLO11n 用 trtexec 的随机输入，batch 1、640×640、FP16 开关。extra.sh 包含一次 MLC 测试和 300 秒超时的构建，未得到吞吐率，不能只看包装脚本的退出码。[低优化等级重试](raw/yolo-fast.log)得到 105.154 qps。[按最初命令重跑](raw/yolo-original.log)构建用了 386.331 秒，吞吐率为 208.674 qps。三次使用[同一份 ONNX](raw/yolo.sha256)。引擎速度不等于应用帧率。
- `python3 plot.py` 使用 macOS 的 Hiragino Sans GB 和 Matplotlib。能耗图取 5 次请求的算术平均，MLC 图以每条正式续写为一个点。
- 公开副本将绝对家目录替换为 /home/USER/，去掉终端颜色和行尾空白，统一为 LF，略去未用于采样的旧版切档入口。模型、编译产物和提示词文件不随仓库分发。可用 `sha256sum -c MANIFEST.sha256` 核对副本。工作区保留原始日志。
