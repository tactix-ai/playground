# core/bench/llm · LLM 测速与上下文

本机实测，不是引用。配套文章：[《Jetson Orin Nano 跑 Qwen2.5-7B：官方 21.8 tok/s，我只测出 16.2》](https://juejin.cn/post/7715772843460362278) ｜ 编译指南：[《Jetson Orin Nano 8GB 编译 llama.cpp CUDA 版》](https://juejin.cn/post/7716844684623282186)。
最新的[上下文复测、脚本与日志](context-b12233/)使用 b12233（2026-12-18）。此前的 [12 月 4 日报告](results-ctx.md)保留供追溯。两次实验的速度数据请分别查看。

[KV 缓存量化复测](kv-b12233/)使用同一版 llama.cpp，分别对照 Qwen2.5-3B 和 7B 的 FP16 与 Q8_0。查看[容量](kv-b12233/memory.csv)、[生成速度](kv-b12233/speed.csv)和[逐题查表结果](kv-b12233/retrieval.csv)。速度降幅以本轮同一模型、同一历史长度的 FP16 均值为基准。

早期基线的编译源码：2026-11-26 的 `master` 快照（39,798,018 字节，sha256 `c9871003a5ac18ffe08b57b53566c642527f8564d1227c342f905ec933248caa`）。
`master` 会漂移，严格复现以 sha256 为准——**tag 号大不代表代码新**，见下。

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

效率随体积单调上升（49% → 55% → 63%），固定开销被摊薄——**可以当估算工具用**。

### 上下文 2K/4K/8K（3B / 7B）

| 历史深度 | 3B tg | 相对 0 深度 | 7B tg | 相对 0 深度 |
|---|---|---|---|---|
| 0 | 26.92 | — | 13.67 | — |
| 8K | 24.80 | **−7.9%** | 12.85 | **−6.0%** |

生成几乎不掉，**掉的是预填充**（8K 深度 pp 掉 17–23%）。KV 单价：36 KiB/token（3B）、56 KiB/token（7B）。

### 后端对比（同 7B）

| 后端 | 量化 | 生成速度 |
|---|---|---|
| llama.cpp CUDA | Q4_K_M | 13.63 |
| MLC-LLM 0.20.0 | q4f16_1 | **15.92** |
| NVIDIA 官方公布 | INT4 + MLC 0.1.4 | 21.80 |

官方数字复现不出来，剩余 37% 归因于 MLC 0.1.4 旧内核 + q4f16_ft 量化，二者均不可得。
证据在 [results/mlc/](results/mlc/)。

## 文件

| 文件 | 作用 |
|---|---|
| `build-llama-cpp.sh` | 编译 CUDA 版，注释就是踩坑骨架（6 个坑） |
| `env-check.sh` | 测速前自检：频率锁定、显存、可用内存、温度 |
| `bench-llama-cpp-all.sh` | 三模型统一测速 |
| `bench-ctx.sh` | 上下文 2K/4K/8K 的速度与内存 |
| `bench-mlc-official.py` | 按 NVIDIA 官方脚本参数复现 MLC 测试 |
| `power-sampler.sh` | INA3221 功耗采样（tegrastats） |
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
