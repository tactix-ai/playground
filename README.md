# 拓知 Tactix · Playground

> 边缘 AI 实验场。Jetson Orin Nano Super 8GB 上的模型部署全过程，**所有数字都是本机实测**。

## 配套文章

- [《Jetson 8GB 跑 Qwen2.5-7B：权重才 4 GB，为什么还会 OOM？》](https://juejin.cn/post/7719030909081518106) · [四组实验与复现脚本](core/bench/llm/mlc-memory/)
- [《Jetson Orin Nano 跑 Qwen2.5-7B：官方 21.8 tok/s，我只测出 16.2》](https://juejin.cn/post/7715772843460362278) —— 首轮后端与测速口径对照
- [《Jetson Orin Nano 8GB 编译 llama.cpp CUDA 版｜避开 OOM，验证 GPU 推理》](https://juejin.cn/post/7716844684623282186) —— 可复现的编译步骤与 b12233 的固定 commit
- [《跑本地 7B 大模型，瓶颈不是 TOPS 而是内存带宽》](https://juejin.cn/post/7714341700122017811) —— 为什么是这台机器

## 当前进度

- [x] Jetson 初始化：NVMe / WiFi / 摄像头 / 麦克风 / SSH
- [x] llama.cpp CUDA 编译，三模型测速（1.5B 44.39 / 3B 26.87 / 7B 13.67 tok/s，Q4_K_M）
- [x] MLC-LLM 0.20 跑通：同 7B **15.92 tok/s**，官方 21.8 复现不出来（差 37%）
- [x] [llama.cpp b12233 上下文复测](core/bench/llm/context-b12233/) · 4K 扩到 8K 时，Qwen2.5-3B 和 7B 的 FP16 KV 缓存分别多占 144 MiB 和 224 MiB
- [x] [llama.cpp b12233 KV 缓存量化](core/bench/llm/kv-b12233/) · Qwen2.5-7B 在 8K 窗口下把 K 和 V 从 FP16 换成 Q8_0，KV 缓冲区从 448 MiB 降至 238 MiB。
- [x] faster-whisper small 中文 CER **10.04%**（AISHELL-1 test，1,000 条），单句延迟 3.6 s
- [x] TensorRT 转 YOLOv11n：**210.6 FPS** @ 640×640 fp16，latency 5.25 ms
- [x] 功耗与温度：7B 推理平均 15.17 W / 峰值 19.81 W，非功率墙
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

## 5 分钟跑起来

```bash
git clone https://github.com/tactix-ai/playground.git
cd playground/core/bench/llm

./env-check.sh            # 四条全绿再开始，否则数字不可比
./bench-llama-cpp-all.sh  # 三模型 tok/s，约 3 分钟
```

模型下载走 ModelScope（国内 HuggingFace 不可用）：

```bash
pip install modelscope
modelscope download --model Qwen/Qwen2.5-3B-Instruct-GGUF --local_dir ~/models
```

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

1. 功耗模式 = `MAXN_SUPER`（`2`）
2. `cpu_min == cpu_max`（`jetson_clocks` 生效）
3. 无残留容器占用显存
4. 记录室温；采 idle 数据前静置 ≥ 60 秒（风扇有热惯性）

## 数据与许可

- 语音识别用 **AISHELL-1**（Apache-2.0），仓库**不包含音频**，只含实验输出与脚本。
- 引用的数字请保留测试条件（模式 / 量化 / 上下文 / 线程数）。

## 相关

- 基准报告：[core/bench/llm/results-ctx.md](core/bench/llm/results-ctx.md) ｜ [core/bench/asr/results-asr.md](core/bench/asr/results-asr.md)
