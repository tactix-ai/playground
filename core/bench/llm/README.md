# core/bench/llm · LLM 测速与上下文

本机实测，不是引用。配套文章：[《Jetson Orin Nano 跑 Qwen2.5-7B：官方 21.8 tok/s，我只测出 16.2》](https://juejin.cn/post/7715772843460362278) ｜ 编译指南：[《Jetson Orin Nano 8GB 编译 llama.cpp CUDA 版》](https://juejin.cn/post/7716844684623282186)。

## 2026-12-19 至 20 日编译教程补测

[复现步骤](build-20261219/) · [构建计时与内存](build-20261219/build.csv) · [3B 卸载记录](build-20261219/raw/layers/complete.err) · [架构对照](build-20261219/cold.csv) · [同机三模型测速](build-20261219/bench.csv)

Jetson Orin Nano Super 8GB 上用系统 CMake 3.22.1 和 CUDA 12.6 编译 b12233，Release、架构 87、`-j4`。只编 `llama-cli` 和 `llama-bench` 用时 28 分 13 秒，另一空目录下的全量构建用时 36 分 21 秒。每种各一次，仅计构建。两轮有限额的 `-j6` 均成功。默认 CLI 日志没有显示卸载行，`--log-verbosity 4` 下 Qwen2.5-3B Q4_K_M 显示 37/37。

在本目录运行 `python3 -B build-20261219/verify.py` 可用已有日志复算 6 张表，无需 GPU。需要 Python 3.10 或更高版本和 Bash。

## 2026-12-19 速度篇补测

[从已有日志复算或在 Jetson 重测](speed-20261219/) · [MLC 逐次结果](speed-20261219/mlc.csv) · [同题 llama.cpp](speed-20261219/compare.csv) · [逐请求能耗](speed-20261219/requests.csv) · [短回复耗时](speed-20261219/short.csv)

Qwen2.5-7B、MLC 0.20.0、q4f16_1、单路、2,048 上下文。四条短续写各输出 128 个 token，预填充分块从 256 调至 1,024 时，解码均值由 16.13 变为 16.12 tok/s。切换功耗模式的实验单列，按请求起止时间对 VDD_IN 积分。

## 上下文与 KV 缓存

[上下文复测、脚本与日志](context-b12233/)使用 b12233（2026-12-18）。此前的 [12 月 4 日报告](results-ctx.md)保留供追溯。两次实验的速度数据请分别查看。

[KV 缓存量化复测](kv-b12233/)使用同一版 llama.cpp，分别对照 Qwen2.5-3B 和 7B 的 FP16 与 Q8_0。查看[容量](kv-b12233/memory.csv)、[生成速度](kv-b12233/speed.csv)和[逐题查表结果](kv-b12233/retrieval.csv)。速度降幅以本轮同一模型、同一历史长度的 FP16 均值为基准。

早期基线的编译源码：2026-11-26 的 `master` 快照（39,798,018 字节，sha256 `c9871003a5ac18ffe08b57b53566c642527f8564d1227c342f905ec933248caa`）。
已从原归档确认[11 月提交 0e4e925](https://github.com/ggml-org/llama.cpp/tree/0e4e925e8fa3d784b39f450050511576a0c8869b)，与新下载的提交包[逐项核对过 4,748 个文件和链接](build-20261219/raw/net/trees.log)。压缩文件的 SHA-256 随归档方式变化，请用对应包的校验值。

## MLC-LLM 启动内存实验

[《Jetson 8GB 跑 Qwen2.5-7B：权重才 4 GB，为什么还会 OOM？》](https://juejin.cn/post/7719030909081518106)

[四组配置、原始日志与复现步骤](mlc-memory/) · Jetson Orin Nano Super 8GB，Qwen2.5-7B，比较批大小上限与预填充分块对启动内存的影响。

## 版本差异（2026-12-08 复跑）

用 tag `b12233`（0.9.0-dev，比 11-26 快照的 1.1.0-dev 旧）在独立目录重编，同场对照：

| 模型 | 11-26 快照 | b12233 | 差异 |
|---|---|---|---|
| 1.5B | 44.55 | 43.12 | −3.2% |
| 3B | 27.00 | 24.22 | −10.3% |
| 7B | 13.68 | 13.07 | −4.5% |

**换版本必须整表重测，不能混用。** 原始日志：`results/llama-bench-b12233.log`、`results/llama-bench-control.log`、`results/build-b12233-summary.log`。

## 结果一览

### 生成速度（Q4_K_M，llama.cpp CUDA，`-p 512 -n 128 -r 3 -ngl 99`）

| 模型 | 体积 | pp512 | **tg128** | 带宽效率 |
|---|---|---|---|---|
| Qwen2.5-1.5B | 1.04 GiB | 1899.4 | **44.39** | 49% |
| Qwen2.5-3B | 1.95 GiB | 945.4 | **26.87** | 55% |
| Qwen2.5-7B | 4.36 GiB | 438.1 | **13.67** | 63% |

带宽效率是用模型字节数和标称带宽估算的比值。未直接测 DRAM 流量，不能从这三行推断其他模型的速度。

### 上下文 2K/4K/8K（3B / 7B）

| 历史深度 | 3B tg | 相对 0 深度 | 7B tg | 相对 0 深度 |
|---|---|---|---|---|
| 0 | 26.92 | — | 13.67 | — |
| 8K | 24.80 | **−7.9%** | 12.85 | **−6.0%** |

生成几乎不掉，**掉的是预填充**（8K 深度 pp 掉 17–23%）。KV 单价：36 KiB/token（3B）、56 KiB/token（7B）。

### 早期 7B 测量的计时区别

- [MLC 聊天请求](results/mlc/mlc_bench3.log)生成 256 个 token 用时 16.08 秒，15.92 tok/s 包含输入处理。
- [12 月 4 日流式测试](results/mlc-official-repro.log)分块为 256，四条续写解码均值 16.19 tok/s。参考脚本使用 1,024。
- [Jetson AI Lab](https://www.jetson-ai-lab.com/archive/benchmarks.html)列 21.75 tok/s。12 月 19 日[按 1,024 分块重新编译](speed-20261219/raw/chunk/session.log)后均值仍低约 25.9%。版本、量化和计时方法未完全对齐，差距原因未定。

## 文件

| 文件 | 作用 |
|---|---|
| `build-llama-cpp.sh` | 早期构建记录，默认分支会变化。复现编译教程请用 [b12233 脚本与校验值](build-20261219/) |
| `env-check.sh` | 测速前自检：频率锁定、显存、可用内存、温度 |
| `bench-llama-cpp-all.sh` | 三模型统一测速 |
| `bench-ctx.sh` | 上下文 2K/4K/8K 的速度与内存 |
| `bench-mlc-official.py` | 12 月 4 日旧测试，分块 256，按流事件计时 |
| `power-sampler.sh` | 旧版 INA3221 功耗采样（sysfs） |
| `results/` | 原始输出：`ctx/` 上下文、`mlc/` 复现日志、功耗 CSV |

## 怎么跑

```bash
./env-check.sh
./bench-llama-cpp-all.sh    # 约 3 分钟
./bench-ctx.sh all          # 约 6 分钟
```

7B 的 Q4_K_M 在 ModelScope 上是**切片**的（`-00001-of-00002` / `-00002-of-00002`），
两个都要下，但 llama.cpp 只传第一个分片。

## 已知缺口

- 室温未记录（2026-11 基线时约 16°C）
- 只测了 Q4_K_M；Q4_0 / Q5_K_M / Q8_0 的量化矩阵未做
- `-ctk q8_0` 压缩 KV cache 的对照未做
