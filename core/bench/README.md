# core/bench · 基准台

一张别人抄不走、也绕不开的实测表。全年所有数字都从这里出。

## 测什么

| 维度 | 内容 | 状态 |
|---|---|---|
| LLM 速度 | Qwen2.5 1.5B / 3B / 7B，Q4_K_M，llama.cpp CUDA | ✅ 完成 |
| 后端对比 | 同 7B，MLC-LLM 0.20（q4f16_1）vs llama.cpp | ✅ 完成 |
| 上下文 | 2K / 4K / 8K 对 tg、pp、内存的影响 | ✅ 完成 |
| ASR | faster-whisper tiny / base / small 的中文 CER 与延迟 | ✅ 完成 |
| 视觉 | YOLOv11n TensorRT（640×640 fp16） | ✅ 210.6 FPS |
| 系统 | 功耗、温度、稳态 tok/s | ✅ 完成 |
| 量化矩阵 | Q4_0 / Q5_K_M / Q8_0 | ⬜ 待测 |
| ASR 真实场景 | 口音 / 噪声 / 远场 / 术语 | ⬜ 待测（脚本已备） |

## 目录

```
llm/    llama.cpp 编译与测速、MLC 复现、上下文扫描、功耗采样
asr/    faster-whisper 中文 CER、RTF 曲线、自录测试集
```

两份完整报告：

- [llm/results-ctx.md](llm/results-ctx.md) —— 上下文 2K/4K/8K
- [asr/results-asr.md](asr/results-asr.md) —— 中文 CER 与「每句 3.6 秒」

## 测试环境（缺一项，数字就不可比）

| 项 | 值 |
|---|---|
| 设备 | Jetson Orin Nano Super 8GB 开发者套件 |
| 系统 | JetPack 6.2（L4T R36.4.3，aarch64） |
| CUDA | 12.6 |
| 功耗模式 | `MAXN_SUPER`（`nvpmodel -m 2`） |
| 频率 | `jetson_clocks` 锁定：CPU 1.728 GHz / GPU 1.02 GHz / EMC 3.199 GHz |
| 框架 | llama.cpp（master，sm_87） / MLC-LLM 0.20.0 / faster-whisper 1.2.1 |

## 每次测速前

```bash
./llm/env-check.sh    # 四条全绿再开始
```

`nvpmodel` 切换会**静默重置** `jetson_clocks`，没有任何提示——这是最常踩的坑。
