#!/usr/bin/env python3
"""单次输入长度对 faster-whisper 吞吐的影响（RTF 曲线）

为什么要测：同样是 CPU int8，30 秒音频测出 RTF 0.211，5 秒短句却测出 0.7+。
差别不在模型，在**每次调用的固定开销**（特征提取 + 编码器起步）。
语音助手是「一句一句」喂进去的，所以短句 RTF 才是真实体验，长音频 RTF 是上限。

用法：
  python3 bench-asr-rtf.py --model ~/models/fw-small --manifest /tmp/aishell_test.csv \
      --root ~/asr_data --durations 5,30,60,120 --out ~/asr_cer/rtf-curve.json

做法：从测试集里按顺序拼接 wav 到目标时长，用同一个模型转写，记录耗时。
"""

import argparse
import json
import os
import subprocess
import tempfile
import time

import soundfile as sf


def pick_clips(manifest, root, target_sec):
    picks, total = [], 0.0
    with open(manifest, encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) < 2:
                continue
            wav = os.path.join(root, parts[0])
            try:
                dur = sf.info(wav).duration
            except Exception:  # noqa: BLE001
                continue
            picks.append(wav)
            total += dur
            if total >= target_sec:
                break
    return picks, total


def concat(clips, out_path):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        for c in clips:
            f.write(f"file '{c}'\n")
        listfile = f.name
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat",
                    "-safe", "0", "-i", listfile, "-ar", "16000", "-ac", "1",
                    out_path], check=True)
    os.unlink(listfile)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--durations", default="5,30,60,120")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from faster_whisper import WhisperModel

    t = time.time()
    model = WhisperModel(args.model, device="cpu", compute_type=args.compute_type,
                         cpu_threads=args.cpu_threads)
    load_s = time.time() - t

    rows = []
    tmpdir = tempfile.mkdtemp()
    for d in [float(x) for x in args.durations.split(",")]:
        clips, built = pick_clips(args.manifest, args.root, d)
        wav = os.path.join(tmpdir, f"concat-{int(d)}s.wav")
        concat(clips, wav)
        dur = sf.info(wav).duration
        # 预热一次，避免把模型首次推理的初始化算进去
        model.transcribe(wav, language="zh", beam_size=args.beam, vad_filter=False,
                         condition_on_previous_text=False, temperature=0.0)
        t = time.time()
        segments, _ = model.transcribe(wav, language="zh", beam_size=args.beam,
                                       vad_filter=False, condition_on_previous_text=False,
                                       temperature=0.0)
        text = "".join(s.text for s in segments)
        dec = time.time() - t
        row = {"target_s": d, "audio_s": round(dur, 1), "decode_s": round(dec, 2),
               "rtf": round(dec / dur, 3), "realtime_x": round(dur / dec, 2),
               "clips": len(clips), "chars": len(text)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    payload = {"model": args.model, "beam_size": args.beam,
               "compute_type": args.compute_type, "cpu_threads": args.cpu_threads,
               "model_load_s": round(load_s, 1), "rows": rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
