"""Check result integrity. Emits JSON lines, without changing lab files."""
from __future__ import annotations
import argparse
import array
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import sys
import wave

from tts import CASES, RATE, sha256


def require(value, label):
    if not value:
        raise ValueError(label)


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_wav(directory, info, rate, audio):
    name = info["file"]
    require(name == Path(name).name, name)
    require(info["rms"] > 0 and info["duration_s"] > 0 and info["rate_hz"] == rate, name)
    if not audio:
        return
    path = directory/name
    require(sha256(path) == info["sha256"], f"{name}: SHA256")
    with wave.open(str(path), "rb") as source:
        require(source.getframerate()==rate and source.getnchannels()==1 and
                source.getsampwidth()==2 and source.getcomptype()=="NONE", f"{name}: WAV")
        samples = array.array("h", source.readframes(source.getnframes()))
        if sys.byteorder != "little":
            samples.byteswap()
        require(len(samples)==source.getnframes() and
                len(samples)/rate==info["duration_s"], f"{name}: duration")
        rms = math.sqrt(sum(n*n for n in samples)/len(samples))/32768
        require(math.isclose(rms, info["rms"], rel_tol=1e-6), f"{name}: RMS")


def stats(values):
    ordered = sorted(values)
    require(ordered and all(math.isfinite(v) for v in ordered), "invalid metrics")
    return dict(median=median(ordered), p95_nearest_rank=ordered[math.ceil(.95*len(ordered))-1])


def audit_inputs(d, audio, count):
    manifest = rows(d/"stimuli.jsonl")
    require(len(manifest)==count, f"{d}: incomplete fixture set")
    for row, (key, text, patterns) in zip(manifest, CASES):
        require((row["key"], row["text"], row["patterns"])==(key,text,patterns), key)
        check_wav(d, row, 16000, audio)
    return {r["key"]:r for r in manifest}


def audit_bench(d, audio, repeat):
    data = rows(d/"tts.jsonl")
    info = load(d/"info.json")
    counts = Counter((r["case"],r["trial"]) for r in data)
    require(counts==Counter((c,t) for c in range(4) for t in range(repeat)), "incomplete TTS")
    summary = []
    for r in data:
        check_wav(d, r, RATE, audio)
        require(0 < r["first_pcm_s"] <= r["elapsed_s"] and
                math.isclose(r["elapsed_s"]/r["duration_s"],r["rtf"]), r["file"])
    for c in range(4):
        part = [r for r in data if r["case"]==c]
        summary.append(dict(case=c, n=len(part), text=part[0]["text"],
                            **{k:stats(r[k] for r in part) for k in
                               ["duration_s","first_pcm_s","elapsed_s","rtf"]}))
    return dict(folder=d.name, mode="tts", count=len(data), threads=info["threads"], cases=summary)


def audit_demo(d, inputs, audio):
    info = load(d/"info.json")
    data = rows(d/"cases.jsonl")
    modes = ["phrase","whole"] if info["mode"]=="both" else [info["mode"]]
    trials = range(info["repeats"])
    require(sha256(inputs/"stimuli.jsonl")==info["inputs_sha256"], "different WAV manifest")
    manifest = {r["key"]:r for r in rows(inputs/"stimuli.jsonl")[:info["cases"]]}
    expected = Counter((key, trial, mode) for key in manifest for trial in trials for mode in modes)
    actual = Counter((r["key"], r["trial"], r["mode"]) for r in data)
    require(expected==actual and len(manifest)==info["cases"], f"{d}: missing or repeated tests")
    for r in data:
        key = r["key"]
        require(r["input_sha256"]==manifest[key]["sha256"] and r["ref"]==manifest[key]["text"], key)
        check_wav(d,r["audio"],RATE,audio)
        require(0 < r["asr_s"] <= r["request_at_s"] <= r["first_text_s"] <= r["llm_end_s"]
                <= r["complete_s"] and r["first_text_s"] <= r["first_pcm_s"] <= r["complete_s"], key)
        require(math.isclose(r["request_at_s"]+r["llm_ttft_s"],r["first_text_s"]), key)
        require("".join(e[1] for e in r["events"])==r["reply"], key)
        require(r["pieces"] and math.isclose(r["pieces"][0]["start_s"]+
                                             r["pieces"][0]["first_pcm_s"],r["first_pcm_s"]),key)
        if r["mode"]=="whole":
            require(len(r["pieces"])==1 and r["first_pcm_s"] >= r["llm_end_s"], key)
    result = dict(folder=d.name,backend=info["backend"],llm=info["llm"],count=len(data))
    for mode in modes:
        part = [r for r in data if r["mode"]==mode]
        metrics = {k:stats(r[k] for r in part)
                   for k in ["asr_s","llm_ttft_s","llm_s","first_pcm_s","complete_s"]}
        result[mode] = dict(n=len(part),**metrics,
                            first_pcm_under_3s=sum(r["first_pcm_s"]<3 for r in part),
                            complete_under_3s=sum(r["complete_s"]<3 for r in part),
                            asr_slots=sum(r["asr_slots"] for r in part),
                            reply_slots=sum(r["reply_slots"] for r in part),
                            text_limit=sum(r["stop_type"]=="limit" for r in part))
    if info["mode"]=="both":
        lookup = {(r["key"], r["trial"], r["mode"]): r for r in data}
        pairs = [(lookup[k,t,"whole"],lookup[k,t,"phrase"]) for k in manifest for t in trials]
        same = [(w,p) for w,p in pairs if w["reply"]==p["reply"] and w["transcript"]==p["transcript"]]
        result["identical_text_pairs"] = len(same)
        if same:
            result["paired_whole_minus_phrase_s"] = {
                k:stats(w[k]-p[k] for w,p in same) for k in ["first_pcm_s","complete_s"]}
            result["phrase_first_pcm_earlier"] = sum(w["first_pcm_s"]>p["first_pcm_s"] for w,p in same)
    if (d/"interrupt.json").exists():
        r = load(d/"interrupt.json")
        result["client_disconnect_and_new_reply"] = bool(
            r["closed_before_stop"] and r["next_reply"] and r["next_stop"])
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("dirs", nargs="*", type=Path)
    p.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent/"stimuli")
    p.add_argument("--inputs-count", type=int, default=len(CASES))
    p.add_argument("--tts-repeat", type=int, default=5)
    p.add_argument("--no-audio", action="store_true")
    args=p.parse_args()
    audio = not args.no_audio
    manifest = audit_inputs(args.inputs,audio,args.inputs_count)
    print(json.dumps(dict(folder=args.inputs.name, checked_input_count=len(manifest),
                          check_wav_contents=audio)))
    for d in args.dirs:
        summary = audit_bench(d,audio,args.tts_repeat) if (d/"tts.jsonl").exists() else audit_demo(d,args.inputs,audio)
        print(json.dumps(summary,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
