# core/bench/asr · 中文语音识别

本机实测。完整报告见 **[results-asr.md](results-asr.md)**。

## 结果一览

**faster-whisper small，CPU int8，AISHELL-1 test 随机 1,000 条**（83.2 分钟音频）：

| 指标 | 值 |
|---|---|
| CER | **10.04%**（95% CI 9.34–10.77%） |
| 完全正确的句子 | 41.8% |
| 错 20% 以上 | 18.0% |
| 单句延迟 | **3.64 s**（p50）/ 4.19 s（p95） |
| RTF（一句一次） | 0.738 → **1.36× 实时** |

**延迟的真相**：Whisper 按 30 秒窗口编码，2 秒的短句也要 3.1–3.2 秒。
「RTF 0.211 / 4.7× 实时」只在 30 秒长音频下成立——语音助手是一句一次，实际 1.4×。

**模型对比**（同 300 条子集）：

| 模型 | CER | 单句中位 |
|---|---|---|
| tiny | 22.40% | 0.69 s |
| base | 17.07% | 1.18 s |
| **small** | **9.54%** | 3.67 s |

**归一化决定报多少**：同一批音频，不做繁简 + 数字归一化，CER 从 10.04% 变成 **25.22%**
（15.5% 的句子输出是繁体）。CER 是「模型＋口径」的属性，不是模型属性。

## 文件

| 文件 | 作用 |
|---|---|
| `bench-asr-cer.py` | 中文 CER 评测（繁简 / 数字 / 标点归一化，逐条输出） |
| `bench-asr-rtf.py` | 单次输入长度 vs RTF 曲线 |
| `analyze-cer.py` | 归一化消融、bootstrap 置信区间、错误画像 |
| `record-terms.sh` | 自录术语 / 远场 / 噪声测试集（12 条，交互式） |
| `bench-asr-terms.py` | 自录集评估：CER + 术语命中率 |
| `record-terms.md` | 自录说明：录什么、怎么录、三个会让数据作废的细节 |
| `results/` | 逐条转写、summary JSON、RTF 曲线、消融分析 |

## 怎么跑

```bash
# 数据：AISHELL-1 test（2.45 GB，21 MB/s）
#   modelscope/speech_asr_aishell1_testsets → aishell1_test.csv（7,176 条）
python3 bench-asr-cer.py --model ~/models/fw-small --manifest aishell1_test.csv \
    --root ~/asr_data --limit 1000 --seed 20261204 --out-dir ~/asr_cer/small-1000

python3 bench-asr-rtf.py --model ~/models/fw-small --manifest aishell1_test.csv \
    --root ~/asr_data --durations 5,30,60,120 --out ~/asr_cer/rtf-curve.json

python3 analyze-cer.py --hyp ~/asr_cer/small-1000/fw-small-beam5-int8-hyp.csv \
    --out ~/asr_cer/analysis.json
```

## 已知缺口

- 只覆盖**朗读语料**；真实口音 / 客厅噪声 / 远场更差（自录脚本已备，结果待补）
- 技术词汇（Jetson / TensorRT）在公开集里没有，需自录对照
- 1,000 条随机样本；全量 7,176 条约 7.4 小时，未跑
