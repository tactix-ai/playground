"""Paired timing analysis for the 12 prerecorded commands in this experiment."""
import argparse
import json
from pathlib import Path
from statistics import median
from math import isclose
import sys

ROOT = Path(__file__).resolve().parent


def require(test, msg):
    if not test:
        raise ValueError(msg)


def verify_run(source, pairs):
    """Check the original package or the complete new run, including its configuration."""
    sys.path.insert(0, str(ROOT / "voice"))
    from tts import CASES, HASHES, MODEL
    archived = json.loads((ROOT/"config.json").read_text(encoding="utf8"))
    model = json.loads((ROOT/"models.json").read_text(encoding="utf8"))["q4_k_m"]
    original = source.resolve() == (ROOT/"cases.jsonl").resolve()
    info = archived if original else json.loads((source.parent/"info.json").read_text(encoding="utf8"))
    expected = dict(backend="paraformer", asr_threads=4, llm=model["file"], llm_sha256=model["sha256"],
                    prompt=archived["prompt"], cases=12, repeats=1, mode="both", clock="time.perf_counter")
    tts = dict(model=MODEL.name, hashes=HASHES, piper="1.3.0", onnxruntime="1.23.2",
               threads=2, noise_scale=0, noise_w_scale=0, providers=["CPUExecutionProvider"])
    for group, settings in [(info,expected),(info["tts"],tts)]:
        for key, value in settings.items():
            require(group[key] == value, f"unexpected {key}: {group[key]!r}, expected {value!r}")
    for (_,p), (key,text,_) in zip(pairs, CASES):
        require((p["key"],p["ref"]) == (key,text), f"unexpected fixture or order: {key}")
    if not original:
        ref = paired(ROOT/"cases.jsonl")
        same = sum(p["input_sha256"] == r["input_sha256"] for (_,p),(_,r) in zip(pairs,ref))
        print(f"本次输入 WAV 与原实验一致 {same}/12")
        if info["server_sha256"] != archived["server_sha256"]:
            print("llama-server 程序散列有变化，请核对源码提交和构建选项。")


def paired(path):
    rows = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
    require(len(rows) == 24, "expected one paired run per command")
    seen = set()
    pairs = []
    for n in range(0,len(rows),2):
        pair = rows[n:n+2]
        order = ["whole","phrase"] if (n//2)%2 else ["phrase","whole"]
        require([r["mode"] for r in pair] == order, "wrong mode or order")
        p, w = sorted(pair, key=lambda r:r["mode"])
        for field in ("trial","key","ref","input_sha256","transcript","reply"):
            require(p[field] == w[field], f"{p['key']}: mismatched {field}")
        require(p["trial"] == 0 and p["input_sha256"] not in seen, "duplicate input or extra trial")
        seen.add(p["input_sha256"])
        for r in pair:
            require(0 < r["asr_s"] <= r["request_at_s"] <= r["first_text_s"] <= r["llm_end_s"] <= r["complete_s"],
                    "text timeline")
            require(r["stop_type"] == "eos", f"{r['key']}: unexpected stop type")
            require("".join(seg["text"] for seg in r["pieces"]) == r["reply"], "synthesis text mismatch")
            require(r["audio"]["rate_hz"] == 22050, "output sample rate")
            require("".join(part[1] for part in r["events"]) == r["reply"], "missing text events")
            first = r["pieces"][0]
            require(r["first_text_s"] <= first["start_s"] <= r["first_pcm_s"] <= r["complete_s"],
                    "audio timeline")
            require(isclose(first["start_s"]+first["chunk_ready_s"][0],r["first_pcm_s"]),
                    "inconsistent first audio timestamp")
            require(isclose(first["first_pcm_s"],first["chunk_ready_s"][0]), "inconsistent chunk time")
        require(len(w["pieces"]) == 1 and len(p["pieces"]) == 2, "expected one vs two synthesis calls")
        require(w["pieces"][0]["start_s"]>=w["llm_end_s"], "whole mode started early")
        pairs.append((w,p))
    require(len({p["key"] for w,p in pairs}) == 12, "duplicate keys")
    return pairs


def summarize(pairs, name):
    w = [a[name]*1000 for a,b in pairs]
    p = [b[name]*1000 for a,b in pairs]
    d = [x-y for x,y in zip(w,p)]
    return median(w), median(p), median(d), min(d), max(d), sum(t>0 for t in d)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", nargs="?", type=Path, default=ROOT/"cases.jsonl")
    path = parser.parse_args().file
    pairs = paired(path)
    verify_run(path,pairs)
    print("单位 ms。每行依次为整段、分句、逐对提前量的中位数，最小与最大提前量，提前对数")
    for key in ("first_pcm_s","complete_s"):
        a,b,d,lo,hi,n = summarize(pairs, key)
        print(f"{key} {a:.3f} {b:.3f} {d:.3f} {lo:.3f} {hi:.3f} {n}/12")
    print("输入、转写、回复相同 12/12，输出 WAV 哈希相同",
          sum(p["audio"]["sha256"] == w["audio"]["sha256"] for w,p in pairs))
    print("先跑分句、先跑整段各 6 条，首块 PCM 提前量中位数(ms)",
          [round(summarize(pairs[i::2],"first_pcm_s")[2],1) for i in (0,1)])
    print("分句组在模型结束前已拿到首段 PCM 的条数",
          sum(p["first_pcm_s"]<p["llm_end_s"] for w,p in pairs))
    print("分句组启动合成至模型返回结束事件的时间差中位数(ms)",
          round(1000*median(p["llm_end_s"]-p["pieces"][0]["start_s"] for w,p in pairs),3))
    print("Piper 开始合成到首块 PCM 的中位耗时(ms)，等全文、分句",
          [round(1000*median(pair[i]["pieces"][0]["first_pcm_s"] for pair in pairs),3) for i in [0,1]])
    print("指令  整段首音  分句首音  提前量(ms)")
    for w,p in pairs:
        a,b = w["first_pcm_s"]*1000,p["first_pcm_s"]*1000
        print(p["ref"], f"{a:.1f} {b:.1f} {a-b:.1f}")
        if p["key"] == "on":
            for r in [w,p]:
                print(r["mode"], "识别完、首文本、结束事件、开始合成、首 PCM、完整 PCM(ms)",
                      [round(t*1000,2) for t in [r["asr_s"], r["first_text_s"], r["llm_end_s"],
                       r["pieces"][0]["start_s"],r["first_pcm_s"],r["complete_s"]]])


if __name__ == "__main__":
    main()
