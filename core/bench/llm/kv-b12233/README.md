# 在 Jetson 上复测 llama.cpp 的 KV 缓存量化

2026-12-18 在 Jetson Orin Nano Super 8GB 上运行。[板端版本](versions.txt)为 L4T R36.4.3、nvidia-jetpack 6.2.1+b38、CUDA 12.6.11，MAXN_SUPER，CPU 与 GPU 的频率上下限分别固定为 1.728 GHz 和 1.02 GHz。室温未记录。启动时版本显示 `commit unknown`，用[源码包提交号和程序散列](source.txt)核对 b12233，另见[环境与模型校验值](kvbench-xVI15Z0G/bench-AWm0A9fl/session.log)。速度只比较同一构建中同一模型、同一历史深度的两组数据。

## 从干净的 Jetson 开始

1. 按[编译教程](https://juejin.cn/post/7716844684623282186)构建 [llama.cpp b12233](https://github.com/ggml-org/llama.cpp/tree/5f490d7bfe78844e6390c869454c149fd7e003a8) 的 CUDA 版，Orin 使用 sm_87。需要 `llama-bench` 和 `llama-server`，可在配置过 CMake 的源码目录执行 `cmake --build build --target llama-bench llama-server -j 2`。本次构建中 `GGML_CUDA_FA=ON`，`GGML_CUDA_FA_ALL_QUANTS=OFF`，只比较已列入构建配置的 f16/f16、q8_0/q8_0。
2. 获取 Qwen2.5-Instruct 的 [3B](https://modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct-GGUF) 和 [7B](https://modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct-GGUF) 的 Q4_K_M 权重。按 [bench.sh](bench.sh) 核对文件名，7B 的两个分片放在一起。核对散列，记录功耗模式、频率、环境温度和后台负载。
3. 将顶层的两个 Shell 脚本、lookup.py 和 analyze.py 复制到新的空目录。设好源码与模型路径，逐项运行，避免同时启动多个推理进程。脚本依赖 Bash、Python 3.9+ 标准库和 Jetson 系统工具。每轮生成独立日志目录，分析脚本会改写当前目录下的三份 CSV。

```bash
set -eo pipefail
export LLAMA_DIR="$HOME/llama.cpp"
export MODELS="$HOME/models"
bash bench.sh
python3 lookup.py 2>&1 | tee lookup-session.log
bash budget.sh 2>&1 | tee budget-session.log
# 三个目录参数依次替换为本轮脚本打印的实际路径
python3 analyze.py bench-XXXXXXXX budget-XXXXXXXX lookup-xxxxxxxx
```

- [容量表](memory.csv)中的 `kv_MiB` 读取 `llama_kv_cache: size`，按模型维度和元素存储大小复算。`cuda_kv_MiB` 读取 `CUDA0 KV buffer size`。3B 在 8K、Q8_0 下分别为 153.00 和 153.03 MiB。各档只取一次初始化，不累加相同日志。单序列，`-p 0 -n 1`，历史深度用目标容量减一，验收实际的 n_ctx、cells、K/V 类型和 Flash Attention 状态。
- [速度表](speed.csv)按 128 × 10⁹ ÷ 每次耗时（ns）复算 tok/s，报告 3 次的均值和样本标准差。变化率为同模型同历史下（当前均值 ÷ FP16 均值 − 1）× 100%，最后舍入。`-d` 表示已填入的随机历史，其后还要生成 128 个 token。只计生成，不含历史准备、模型加载和客户端开销。
- [查表结果](retrieval.csv)按请求顺序逐题配对。两个固定随机种子各生成一张 540 行的中文表，每张表从前、中、后各抽 8 个不同编号，打乱顺序。用 [lookup.py](lookup.py) 在本机回环地址逐次启动单槽 llama-server。ChatML 模板、temperature=0、seed=42、最多生成 16 个 token，允许复用共同前缀。仅去除首尾空白，完全等于六位标准答案才算命中。`same` 为两次文本是否相同，可能同时答错。样本共用表格，不能视为 48 份独立文档。

## 核对本次结果

- [8K 缓存和测速](kvbench-xVI15Z0G/bench-AWm0A9fl/)共 4 份容量日志、12 组测速，每组 3 次。3B 先测 FP16，7B 先测 Q8_0。7B 测速前后 OC3 计数从 94 增至 318，Swap 用量从 886 增至 1,056 MiB。只记录各组边界，未逐次跟踪实际频率与换页。
- [预算边界](kvbench-xVI15Z0G/budget-ks3YJs4Z/)另测 7B 的 4,096、7,680 和 7,936 三档。按 [Q8_0 的存储格式](https://github.com/ggml-org/llama.cpp/blob/5f490d7bfe78844e6390c869454c149fd7e003a8/ggml/src/ggml-common.h#L251-L256)，7,680 × 29.75 KiB = 223.125 MiB，日志显示 223.12 MiB，图表以日志为准。
- [查表原始请求和返回](kvbench-xVI15Z0G/lookup-7_6tlbkg/)共 48 个问题、192 份回答。每题 7,595 个 token，均未截断。按 FP16、Q8_0 顺序，3B 命中 25、26 题，7B 命中 37、34 题。第一张表的编号 312、293 和第二张表的编号 477 在 7B 上由对变错，错答分别对应本表的编号 282、269 和 473。查 [cases.jsonl](kvbench-xVI15Z0G/lookup-7_6tlbkg/cases.jsonl) 可核对。提示词中的数字全部为程序生成的模拟数据。
- [进程采样](kvbench-xVI15Z0G/process-session.log)记录这次运行的四种服务启动参数。汇总时用监听端口匹配命令和服务日志。新实验未单独采样时，分析脚本仍会校验模型、单槽、窗口、逐题输入、采样参数和返回数量。

仅复算归档结果时，在解压后的脚本目录运行以下命令。解压版保留原目录名，已把日志中的用户主目录前缀替换为字面量 `$HOME/`，其余字段不变。重绘用 Matplotlib 和中文字体，默认使用 macOS 的 Hiragino Sans GB，其他系统可以将 `CJK_FONT` 指向本机字体文件。

```bash
python3 analyze.py kvbench-xVI15Z0G/bench-AWm0A9fl kvbench-xVI15Z0G/budget-ks3YJs4Z kvbench-xVI15Z0G/lookup-7_6tlbkg
# 可选
python3 plot.py
```
