# 拓知 Tactix · Playground

> 边缘 AI 实验场。Jetson Orin Nano Super 8GB 上的模型部署全过程，实验记录来自本机，外部基准另注来源。

## 配套文章

- [《Jetson 8GB 跑 Qwen2.5-7B：权重才 4 GB，为什么还会 OOM？》](https://juejin.cn/post/7719030909081518106) · [四组实验与复现脚本](core/bench/llm/mlc-memory/)
- [《Jetson Orin Nano 跑 Qwen2.5-7B：官方 21.8 tok/s，我只测出 16.2》](https://juejin.cn/post/7715772843460362278) · [12 月 19 日补测、代码与日志](core/bench/llm/speed-20261219/)
- [《Jetson Orin Nano 8GB 编译 llama.cpp CUDA 版｜避开 OOM，验证 GPU 推理》](https://juejin.cn/post/7716844684623282186) · [b12233 编译补测与复现脚本](core/bench/llm/build-20261219/)
- [《跑本地 7B 大模型，瓶颈不是 TOPS 而是内存带宽》](https://juejin.cn/post/7714341700122017811) —— 为什么是这台机器

## 当前进度

- [x] Jetson 初始化：NVMe / WiFi / 摄像头 / 麦克风 / SSH
- [x] [Jetson 编译 llama.cpp b12233](core/bench/llm/build-20261219/build.csv) · CUDA 12.6、架构 87、Release、`-j4`，从空构建目录编译两个工具用时 28 分 13 秒，全量构建 36 分 21 秒，不含下载、解压和配置
- [x] 11 月快照的 llama.cpp CUDA 三模型测速（1.5B 44.39 / 3B 26.87 / 7B 13.67 tok/s，Q4_K_M）
- [x] [Qwen2.5-7B 解码复测](core/bench/llm/speed-20261219/mlc.csv) · MLC 0.20.0，q4f16_1，2,048 上下文，1,024 分块，四条英文续写平均 **16.12 tok/s**
- [x] [llama.cpp b12233 上下文复测](core/bench/llm/context-b12233/) · 4K 扩到 8K 时，Qwen2.5-3B 和 7B 的 FP16 KV 缓存分别多占 144 MiB 和 224 MiB
- [x] [llama.cpp b12233 KV 缓存量化](core/bench/llm/kv-b12233/) · Qwen2.5-7B 在 8K 窗口下把 K 和 V 从 FP16 换成 Q8_0，KV 缓冲区从 448 MiB 降至 238 MiB。
- [x] faster-whisper small 中文 CER **10.04%**（AISHELL-1 test，1,000 条），单句延迟 3.6 s
- [x] [YOLO11n 引擎复测](core/bench/llm/speed-20261219/raw/yolo-original.log) · trtexec，640×640 随机输入，batch 1，开启 FP16，208.67 qps，平均延迟 5.30 ms
- [x] [7B 每请求电能](core/bench/llm/speed-20261219/requests.csv) · llama.cpp b12233 Q4_K_M，每次 128 个输出 token，15W、25W、MAXN_SUPER 各五次平均 212.28、197.17、197.53 J
- [ ] P1 离线语音助手（W15 起）
- [ ] P2 本地事件检测
- [ ] P3 智能家居中控（可选）

## 目录

```
core/
└── bench/                基准台：所有「别人能复现」的数字都从这里出
    ├── llm/              llama.cpp / MLC 测速、上下文扫描、功耗采样
    └── asr/              faster-whisper 中文 CER、延迟曲线、自录测试集
apps/                     voice / baby / home（P1 起陆续开）
docs/                     架构图、踩坑记录
```

## 先在普通电脑上复算速度篇

Python 3.10 或以上，无需 GPU。先从仓库中的日志重建结果表，再核对采样和输出长度。

```bash
git clone https://github.com/tactix-ai/playground.git
cd playground/core/bench/llm/speed-20261219
python3 -B analyze.py raw
python3 -B verify.py
```

[在 Jetson 上重测](core/bench/llm/speed-20261219/) · [早期基准入口](core/bench/llm/)

## 硬件

| 设备 | 型号 |
|---|---|
| 开发板 | Jetson Orin Nano Super 8GB |
| 系统 | JetPack 6.2（L4T R36.4.3，NVMe 256GB） |
| 麦克风 | reSpeaker XVF3800 4 麦阵列 |
| 摄像头 | IMX219 CSI |
| 功耗模式 | `MAXN_SUPER` + `jetson_clocks` 锁定 |

## 复现性的四条规矩

缺一条，数字就不可比：

1. 记录功耗模式。常规基准用 `MAXN_SUPER`（本机 2 号），切档实验按各组记录
2. `cpu_min == cpu_max`（`jetson_clocks` 生效）
3. 无残留容器占用显存
4. 记录室温；采 idle 数据前静置 ≥ 60 秒（风扇有热惯性）

## 数据与许可

- 语音识别用 **AISHELL-1**（Apache-2.0），仓库**不包含音频**，只含实验输出与脚本。
- 引用的数字请保留测试条件（模式 / 量化 / 上下文 / 线程数）。

## 相关

- 基准报告：[core/bench/llm/results-ctx.md](core/bench/llm/results-ctx.md) ｜ [core/bench/asr/results-asr.md](core/bench/asr/results-asr.md)
