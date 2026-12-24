# Jetson 中文语音识别三模型横评

2026-12-19 的测量，Jetson Orin Nano Super 8GB，MAXN_SUPER，L4T R36.4.3，CPU 4 线程，INT8。只测离线整句识别。千句原音逐个模型独立跑，单请求，CPU 采样为 1,728 MHz。没有记录室温。三组加噪作业有其他任务并行，只比较字错率。

## 复算已发表的数字

在本目录下用 Python 3.9+ 执行 `python3 -I -B compare.py`。只需 [compare.py](compare.py) 和 [paired.csv](paired.csv)。脚本校验文件摘要、配对数量和分母，打印主表、整句匹配的交集、百分数对照与加噪表。新增文件不含录音、权重、原始转写或设备标识。

每行对应同一条 AISHELL-1 测试录音。`wav` 为语料文件名，`common300` 标出共同的 300 句，`chars` 为归一化参考字数，`samples` 为 16 kHz 采样点数。`para`、`sense`、`small` 分别代表 Paraformer、SenseVoice 和 Whisper small。

| 后缀 | 数值含义 |
| --- | --- |
| `_edits` | 原音识别结果与参考文本归一化后的字符编辑距离，0 表示整句一致 |
| `_ns` | 原音单句识别耗时，纳秒。中位数取中间两项均值，千句 P95 取升序第 950 项 |
| `_pct` | 原音额外展开百分数后的编辑距离。对两侧先执行 NFKC，再用 `re.sub(r"([0-9]+(?:\.[0-9]+)?)\s*%", r"百分之\1", text)`，最后走同一套 `norm`。本批参考文本不变 |
| `_10db` | 10 dB 信噪比下的编辑距离，未测行留空 |

字错率等于编辑距离之和除以参考总字数。主表为 1,000 句、14,406 字，编辑数依次为 278、433、1,447。加噪表两侧均为 300 句、4,370 字。逐句统计可以复算汇总，无法还原原文。要从音频独立算编辑距离，请按下文重跑。

## 从录音重跑

以下步骤整理自板端实验，尚未在全新系统从头安装一遍。使用 Linux aarch64、Python 3.10（实测 3.10.12）、Bash、curl、venv 和 sha256sum。先在文章所指的 Git 提交根目录执行以下命令。准备 [AISHELL-1 测试集](https://modelscope.cn/datasets/modelscope/speech_asr_aishell1_testsets)，将包含测试 WAV 的目录解压到 `~/asr_data`，保留原始文件名，每个文件仅一份。确认模型与数据集的许可适合自己的用途。

```bash
set -e
cd core/bench/asr/jetson-3way-20261219
python3 asr/prepare.py
echo "931c1448c2499e78431cde78ffd8b26df464eaa03c92dbe250a587a67717d99a  asr/manifest.csv" | sha256sum -c -
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 opencc-python-reimplemented==0.1.7 \
  faster-whisper==1.2.1 ctranslate2==4.9.1
python -m pip install --only-binary=:all: --require-hashes \
  --target deps/asr/python -r asr/sherpa-aarch64.txt
python asr/fetch.py sensevoice paraformer
```

`prepare.py` 从仓库原有的 [三份 Whisper 结果](../results/)重建清单，把 tiny、base、small 的交集放在前 300 行，其余 700 行随后，两组内各按文件名排序。不能直接截取旧 small 文件前 300 行。音频须为 16 kHz、单声道、PCM16 WAV。`bench.py` 对缺文件、同名重复文件和参考字数异常会报错。

[fetch.py](asr/fetch.py) 固定两款 sherpa-onnx 模型的提交、长度和 SHA-256。板端访问上游时遇到 `curl: (28) Failed to connect to huggingface.co port 443 after 6212 ms: 连接超时`，改用 `python asr/fetch.py --host hf-mirror.com sensevoice paraformer` 分段下载并核对散列。若安装 wheel 时遇到 `curl: (35) OpenSSL SSL_connect: 连接被对方重置 in connection to pypi.org:443`，在上面的 sherpa-onnx 安装命令末尾加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`，保留 `--require-hashes`。

Whisper 使用板上已有的 CTranslate2 格式 small 模型。下面的 [Systran 固定版本](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120) 提供散列一致的四个推理文件。实测目录还包含 README.md 和 configuration.json，这两个附加文件未参与下方校验。继续在同一个 shell 运行。

```bash
export TACTIX_MODELS="$PWD/deps/ct2"
mkdir -p "$TACTIX_MODELS/fw-small"
base=https://huggingface.co/Systran/faster-whisper-small/resolve/536b0662742c02347bc0e980a01041f333bce120
for f in config.json model.bin tokenizer.json vocabulary.txt; do
  curl -fLsS --retry 2 "$base/$f" -o "$TACTIX_MODELS/fw-small/$f"
done
python - <<'PY'
import hashlib, json, os
from pathlib import Path
folder = Path(os.environ["TACTIX_MODELS"]) / "fw-small"
expected = json.loads(Path("configs.json").read_text())["fw-small"]["model_sha256"]
for name in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"):
    h = hashlib.sha256()
    with (folder / name).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected[name]:
        raise ValueError(name)
    print(name, "OK")
PY
```

用 `sudo nvpmodel -q` 核对 MAXN_SUPER。避免其他负载，记录频率与散热条件。下列命令将六组实验依次运行。原始加噪实验仅用于复核文本，保留顺序执行可减少对其他测量的干扰。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
out=$(mktemp -d)
echo "$out"
for m in paraformer sensevoice fw-small; do
  python asr/bench.py "$m" --out "$out/$m"
  python asr/bench.py "$m" --noise-db 10 --limit 300 --out "$out/$m-10"
done
python asr/check.py --rescore "$out/paraformer" "$out/sensevoice" "$out/fw-small"
python asr/check.py --rescore --limit 300 \
  "$out/paraformer" "$out/sensevoice" "$out/fw-small" \
  "$out/paraformer-10" "$out/sensevoice-10" "$out/fw-small-10"
```

每个模型先用清单第一条原音预热一次，正式测量仍含第一条。解码前将 PCM16 除以 32768 转成 float32。计时覆盖 [transcribe_samples](asr/lab_asr.py) 到完整字符串返回，不含读盘、模型加载、预热、加噪或评分。两款 ONNX 模型走 greedy，SenseVoice 指定 zh 并关闭 ITN。Whisper 指定 zh，beam 5、temperature 0，禁用前文、VAD 与时间戳。加噪用文件名定种子，按整段能量缩放高斯白噪声，相加后峰值超过 1 才等比缩小，见 [perturb](asr/bench.py)。

对照 [configs.json](configs.json) 核验版本和散列。各组保留 `config.json`、`raw.jsonl` 和 `summary.json`。`check.py --rescore` 校验组间音频 SHA-256、采样点数和参考文本，按 [score.py](asr/score.py) 从本次输出重新算分，检查本次汇总。比较新旧得分时按 wav 对齐 `raw.jsonl` 与 `paired.csv`。耗时会随设备、温度与负载而变。
