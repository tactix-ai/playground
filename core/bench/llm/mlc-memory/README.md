# Jetson 8GB 上的 Qwen2.5-7B 启动内存实验

2026-12-13，在同一块 Jetson Orin Nano Super 8GB 上重新编译四次。MLC-LLM 的 `local` 模式下，把预填充分块从 2,048 降到 512 后，两组都能完成问答。只把批大小上限从 80 降到 1，启动仍报内存不足。

| 编译批上限 | 分块（token） | local 序列上限 | 临时缓冲区估算（MB） | 启动日志 |
|---:|---:|---:|---:|---|
| 80 | 2048 | 4 | 3005.389 | [OOM](80-2048.log) |
| 1 | 2048 | 1 | 2998.353 | [OOM](1-2048.log) |
| 80 | 512 | 4 | 758.383 | [可对话](80-512.log) |
| 1 | 512 | 1 | 751.347 | [可对话](1-512.log) |

## 先用已有日志复算

在本目录运行下面的命令。只用 Python 3 标准库，无需 GPU。脚本会重新生成 [results.csv](results.csv)。

```bash
python3 summarize.py
```

[引擎源码](https://github.com/mlc-ai/mlc-llm/blob/d2118b3c9d56da6d1e66dfe2667f650020417010/cpp/serve/config.cc#L703-L807)在报错时把 KV 辅助工作区计入临时缓冲区，成功时把它计入 KVCache。CSV 的 reported_MB 保留原值，temp_excl_kv_aux_MB 对失败组减去第一组 kv_aux workspace（local），成功组直接取引擎的 Temporary buffer。engine_total_MB 只在启动成功时有值。日志保留原始数字，清除了终端颜色码和行尾空格。

## 在 Jetson 上复测

测试环境为 aarch64、Jetson Linux R36.4.3、nvidia-jetpack 6.2.1+b38、CUDA 12.6、Docker 和 NVIDIA 容器运行时。镜像标签为 `dustynv/mlc:0.20.0-r36.4.0`，复测脚本固定到本机拉取的 SHA-256 摘要。仅在可信环境运行，容器使用主机网络和 IPC 命名空间。

在 Jetson 上进入仓库的 `core/bench/llm/mlc-memory` 目录。已有模型可直接设置 MODEL_DIR 指向其绝对路径，跳过下载。在装有 pip 的 Python 环境中执行：

```bash
export MODEL_DIR="$HOME/models/mlc-7b"
python3 -m pip install modelscope
modelscope download --model mlc-ai/Qwen2.5-7B-Instruct-q4f16_1-MLC --local_dir "$MODEL_DIR"
bash run-all.sh
```

[run-all.sh](run-all.sh) 先校验 [93 个模型文件](model.sha256)，按实测顺序逐个启动临时容器，将日志和新 CSV 写入终端打印的新目录。若校验不匹配，先核对模型版本。仓库不分发权重。只想验证能否回答，可以单独运行 `bash case.sh 1 512`。

[case.sh](case.sh) 只读挂载模型。为便于复现，发布脚本改用仓库内的 [实验起始配置](base-config.json)，其中的 1 和 256 是机器原有值。每次编译前覆盖 model_config.max_batch_size、model_config.prefill_chunk_size 和顶层 prefill_chunk_size，再编译 sm_87 模型库。上下文窗口为 32768，成功组的 KV 缓存容量为 8192。每组只尝试一次中文问答，最多生成 128 个 token，回答文字可能变化。

两组 2048 都在引擎初始化时打印了 Insufficient GPU memory error，采集后手动停止了未自行退出的测试容器。复测脚本设置 150 秒推理超时和 10 秒退出宽限期。退出码本身不能证明 OOM。设备内存预算或引擎版本变化时结果可能不同。

## 整机采样与作图

[第一轮问答](original-inference.log)使用已有模型库，独立于四组实验。[tegrastats 记录](original-tegrastats.log)每 500 ms 采样一次，共 31 点。可在宿主机另一终端运行 `tegrastats --interval 500`，同时执行 `bash original-run.sh`，容器退出后停止采样。该脚本和第二轮的 run.sh 依赖已有的 ~/models/mlc-7b-q4f16_1-cuda.so，四组复测无需此文件。

安装 Matplotlib 和中文字体后，运行 `python3 plot_cases.py` 与 `python3 plot.py` 分别绘制配置对照和整机采样曲线。
