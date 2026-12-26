"""File-only Chinese speech synthesis and repeatable offline fixtures."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import time
import wave
from importlib.metadata import version
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "deps/voice/zh_CN-huayan-medium.onnx"
HASHES = {
    "": "9929917bf8cabb26fd528ea44d3a6699c11e87317a14765312420be230be0f3d",
    ".json": "d521dc45504a8ccc99e325822b35946dd701840bfb07e3dbb31a40929ed6a82b",
}
RATE = 22050
# Every two commands differ in just one important slot. No devices are controlled.
CASES = [
    ("on", "请打开客厅的灯。", ["打开|开启", "客厅", "灯"]),
    ("off", "请关闭客厅的灯。", ["关闭|关掉|关上|关了", "客厅", "灯"]),
    ("temp26", "请把空调调到二十六度。", ["空调", "二十六|26"]),
    ("temp24", "请把空调调到二十四度。", ["空调", "二十四|24"]),
    ("fan", "请打开卧室的风扇。", ["打开|开启", "卧室", "风扇"]),
    ("fan2", "请打开书房的风扇。", ["打开|开启", "书房", "风扇"]),
    ("up", "请把电视的音量调高一点。", ["电视", "调高|提高|加大|增大|调大"]),
    ("down", "请把电视的音量调低一点。", ["电视", "调低|降低|减小|调小"]),
    ("timer5", "请设置一个五分钟的计时器。", ["(?<![十0-9])[五5]分钟", "计时|定时"]),
    ("timer10", "请设置一个十分钟的计时器。", ["十分钟|10分钟", "计时|定时"]),
    ("open", "请拉开阳台的窗帘。", ["打开|拉开|开启", "阳台", "窗帘"]),
    ("close", "请拉上阳台的窗帘。", ["关闭|拉上|合上|关上", "阳台", "窗帘"]),
]
CLOCK = time.perf_counter


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        for data in iter(lambda: file.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def record(file, /, **data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), file=file, flush=True)


def pcm_to_wav(path, pcm, rate):
    import numpy as np
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    if len(samples) < 0.05 * rate or not np.any(samples):
        raise ValueError("empty, silent or very short PCM")
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes(pcm)
    return dict(file=path.name, rate_hz=rate, duration_s=len(samples)/rate,
                rms=float(np.sqrt(np.mean((samples/32768)**2))), sha256=sha256(path))


class Speaker:
    def __init__(self, threads):
        import onnxruntime as ort
        from piper.voice import PiperVoice, SynthesisConfig
        from piper.config import PiperConfig
        for ext, digest in HASHES.items():
            if sha256(str(MODEL)+ext) != digest:
                raise ValueError("Run bash fetch.sh and verify the Piper files")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        for pool in ("intra_op", "inter_op"):
            options.add_session_config_entry(f"session.{pool}.allow_spinning", "0")
        session = ort.InferenceSession(str(MODEL), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        cfg = PiperConfig.from_dict(json.loads(Path(str(MODEL)+".json").read_text()))
        self.voice = PiperVoice(session, cfg)
        self.config = SynthesisConfig(noise_scale=0.0, noise_w_scale=0.0)
        self.info = dict(model=MODEL.name, hashes=HASHES, piper=version("piper-tts"),
                         onnxruntime=version("onnxruntime"), providers=session.get_providers(),
                         threads=threads, noise_scale=0, noise_w_scale=0)

    def stream(self, text):
        for chunk in self.voice.synthesize(text, syn_config=self.config):
            if (chunk.sample_rate, chunk.sample_width, chunk.sample_channels) != (RATE, 2, 1):
                raise ValueError("Unexpected audio format")
            yield chunk.audio_int16_bytes

    def synth(self, text):
        start = CLOCK()
        chunks, offsets = [], []
        for pcm in self.stream(text):
            offsets.append(CLOCK()-start)
            chunks.append(pcm)
        if not chunks:
            raise ValueError("empty text or no PCM")
        audio = b"".join(chunks)
        elapsed = CLOCK()-start
        return audio, dict(text=text, elapsed_s=elapsed, first_pcm_s=offsets[0],
                           chunk_ready_s=offsets, rtf=elapsed/(len(audio)/(2*RATE)))


def fixture(out, speaker, limit):
    import numpy as np
    from scipy.signal import resample_poly
    with (out / "stimuli.jsonl").open("x") as file:
        for key, text, patterns in CASES[:limit]:
            if not all(re.search(p, text) for p in patterns):
                raise ValueError(key)
            pcm, metrics = speaker.synth(text)
            y = resample_poly(np.frombuffer(pcm, dtype="<i2").astype(np.float64), 320, 441)
            out16 = np.round(np.clip(y, -32768, 32767)).astype("<i2").tobytes()
            info = pcm_to_wav(out / f"{key}.wav", out16, 16000)
            record(file, key=key, patterns=patterns, **metrics, **info)
            print(key, info["file"], flush=True)


def bench(out, speaker, repeat):
    texts = ["好的。", "请打开客厅的灯。",
             "我听到的指令是把卧室空调调到二十六度。",
             "这是一次离线测试。系统已经识别到语音指令。屋内的设备不会发生任何变化。"]
    with (out / "tts.jsonl").open("x") as file:
        for trial in range(repeat):
            for j in range(len(texts)):
                i = (trial+j) % len(texts)
                pcm, metrics = speaker.synth(texts[i])
                info = pcm_to_wav(out / f"tts-{i}-{trial}.wav", pcm, RATE)
                record(file, trial=trial, case=i, **metrics, **info)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["fixture", "bench"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, choices=range(1, len(CASES)+1), default=len(CASES))
    p.add_argument("--threads", type=int, choices=range(1, 7), default=2)
    p.add_argument("--repeat", type=int, choices=range(1, 21), default=5)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = CLOCK()
    speaker = Speaker(args.threads)
    load_s = CLOCK()-start
    _, warm = speaker.synth("本地语音测试。")
    with (args.out / "info.json").open("x") as file:
        record(file, load_s=load_s, warm=warm, mode=args.mode, **speaker.info)
    if args.mode == "fixture":
        fixture(args.out, speaker, args.limit)
    else:
        bench(args.out, speaker, args.repeat)


if __name__ == "__main__":
    main()
