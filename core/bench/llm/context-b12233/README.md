# llama.cpp b12233 上下文复测

2026-12-18，Jetson Orin Nano Super 8GB，JetPack 6.2（L4T R36.4.3），CUDA 12.6，MAXN_SUPER。CPU 的频率上下限均为 1.728 GHz，GPU 的频率上下限均为 1.02 GHz。室温未记录。启动时 llama-bench 显示 commit unknown，保留的 b12233 源码归档中可提取完整提交号，见 [source.txt](source.txt)。不同构建不要合并比较。

## 先看结果

两款 Qwen2.5-Instruct 均使用 Q4_K_M 权重、FP16 的 K 和 V、单序列和 Flash Attention。下表各列是初始化时分配的 KV 缓冲区，不含权重和计算缓冲区。

| 模型 | 2,048 个 token | 4,096 个 token | 8,192 个 token | 4K 到 8K 增量 |
|---|---:|---:|---:|---:|
| 3B | 72 MiB | 144 MiB | 288 MiB | 144 MiB |
| 7B | 112 MiB | 224 MiB | 448 MiB | 224 MiB |

对比 [7B 的 4K 日志](ctx-4W8hUfpK/7b-4096.log)和 [8K 日志](ctx-4W8hUfpK/7b-8192.log)中的 `CUDA0 KV buffer size`。两档的 `CUDA0 compute buffer` 和 `CUDA_Host compute buffer` 也分别增加 4 MiB。表里的增量不能当作整机内存需求。

[3B 逐次测速](ctx-4W8hUfpK/3b.json)和 [7B 逐次测速](ctx-4W8hUfpK/7b.json)比较空历史与已有 8,192 个 token 的历史。llama-bench 用随机 token 模拟历史，[填入或恢复历史后才开始计时](https://github.com/ggml-org/llama.cpp/blob/5f490d7bfe78844e6390c869454c149fd7e003a8/tools/llama-bench/llama-bench.cpp#L2448-L2491)。只调大窗口、保持相同输入的情况没有单独测。

## 从干净的板子开始

1. 按[编译记录](https://juejin.cn/post/7716844684623282186)构建 [b12233](https://github.com/ggml-org/llama.cpp/tree/5f490d7bfe78844e6390c869454c149fd7e003a8) 的 CUDA sm_87 版 llama-bench。记下实际源码目录。设置相同功耗模式与频率，记录室温与其他负载。
2. 准备 Qwen2.5-Instruct 的 Q4_K_M GGUF 文件，可从 ModelScope 的 [3B](https://modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct-GGUF) 和 [7B](https://modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct-GGUF) 仓库获取。文件名见 [run.sh](run.sh)，7B 的两个分片放在同一目录。核对 [session.log](ctx-4W8hUfpK/session.log) 中的 SHA-256。
3. 进入脚本目录，用 Bash 执行以下命令。把 LLAMA_DIR 改成实际源码目录。测试只调用本机程序。离线汇总用 Python 3 标准库。

```bash
export LLAMA_DIR="$HOME/llama.cpp"
export MODELS="$HOME/models"
bash run.sh
# 用上一条命令第一行输出的新目录替换下面的名称
python3 summarize.py ctx-XXXXXXXX > my-results.csv
```

每次测试都会创建新目录。检查 session.log 最后一行是否为 exit=0。每个模型的三个容量各测一次，分别查 n_ctx 和 CUDA0 KV buffer size，重复初始化不累加。脚本设置 `-d` 为容量减 9。预填充和生成分开执行，分别使用 8 个输入 token 和 1 个生成 token。以对齐后的实际 `n_ctx` 验收。测速另外运行，pp512（预填充 512 个 token）和 tg128（生成 128 个 token）各测两种历史深度，3B 重复 5 次、7B 重复 3 次。历史深度为 8,192 时，实际分配空间还要容纳后续输入或生成。

## 复核留档结果

```bash
python3 summarize.py ctx-4W8hUfpK > verified.csv
cmp results.csv verified.csv
```

[结果表](results.csv)的 `tokens` 列在 `KV_MiB` 行表示窗口容量，在速度行表示历史深度。`mean` 和 `sd` 在速度行分别取自 JSON 的 `avg_ts` 和 `stddev_ts`，单位为 tok/s。`change_pct` 按同一模型同一任务的未舍入均值计算，负值代表下降。

系统内存、交换空间及 OC 事件计数见 session.log，温度读数单位为毫摄氏度。7B 测速前后 OC3 计数从 1 升至 93，交换空间用量从 593 升至 735 MiB。没有逐次频率和换页轨迹，不能归因到某个测点。这里只比较本机这次运行，没有测首 token 延迟和整机内存峰值。

本地原始记录保持不变。公开日志和 JSON 仅将用户主目录前缀替换为 `$HOME`，其他数据不变。运行 `python3 plot.py` 可根据本目录的 results.csv 生成封面和两张图，需要 Matplotlib 与 macOS 的冬青黑体简体中文字体。板上复测无需绘图库。
