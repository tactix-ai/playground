"""Recompute pp/tg and task scores. Only Python 3.9+ standard library required."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from collections import Counter
import random
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "llm"))
from intents import CASES


def require(test, label):
    if not test:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def benchmark(path, m):
    pp, tg = read(path)
    stats = dict(size=m["bytes"] / 2**20)
    for data, kind, prompt, gen in [(pp,"pp",512,0), (tg,"tg",0,128)]:
        require(Path(data["model_filename"]).name == m["file"], f"{path}: wrong model")
        expected = dict(backends="CUDA", n_threads=6, n_batch=2048, n_ubatch=512,
                        n_prompt=prompt, n_gen=gen, n_depth=0, flash_attn=1,
                        type_k="f16", type_v="f16", n_gpu_layers=99, no_kv_offload=False)
        for key, value in expected.items():
            require(data[key] == value, f"{path} {kind}: {key}={data[key]!r}, expected {value!r}")
        times = data["samples_ns"]
        require(len(times)==5 and min(times)>0, f"{path}: expected five positive samples")
        rates = [(prompt+gen)*1e9/t for t in times]
        stats[kind] = mean(rates)
        stats[kind+"_range"] = (min(rates),max(rates))
        stats[kind+"_seconds"] = mean(times)/1e9
    return stats


def compare(a, b):
    print(f"Q4_K_M → Q3_K_M  文件减小 {100*(1-b['size']/a['size']):.1f}%  "
          f"tg128 降幅 {100*(1-b['tg']/a['tg']):.1f}%  "
          f"生成 128 个 token 的平均耗时变化 {b['tg_seconds']-a['tg_seconds']:+.2f} 秒")


def calc(folder):
    out = {}
    models = read(BASE / "models.json")
    reference_order = list(range(len(CASES)))
    random.Random(20261219).shuffle(reference_order)
    for key, m in models.items():
        path = folder / key
        stats = benchmark(path / "bench.json", m)
        rows = [json.loads(s) for s in (path/"requests.jsonl").read_text(encoding="utf8").splitlines()]
        rows = [r for r in rows if r["kind"] == "intent"]
        order = [r["case"] for r in rows]
        require(sorted(order) == list(range(48)), "48 distinct cases required")
        require(order == reference_order, "case order mismatch")
        answers = {}
        for r in rows:
            i = r["case"]
            require((r["group"],r["target"])==(CASES[i][0],CASES[i][2]), "case mismatch")
            require(not r["cache"] and r["timings"]["cache_n"] == 0, "unexpected prefix reuse")
            require(0 < r["first_text_s"] <= r["seconds"], f"{key}: invalid timing")
            answers[i] = r["answer"].strip()
        stats["answers"] = answers
        stats["correct"] = [answers[i] == c[2] for i,c in enumerate(CASES)]
        stats["hits"] = sum(stats["correct"])
        stats["full_ms"] = 1000*median(r["seconds"] for r in rows)
        stats["first_ms"] = 1000*median(r["first_text_s"] for r in rows)
        stats["output"] = [r["timings"]["predicted_n"] for r in rows]
        out[key] = stats
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--pair", action="store_true", help="read q4_k_m.json and q3_k_m.json only")
    args = parser.parse_args()
    if args.pair:
        models = read(BASE / "models.json")
        two = []
        for key in ("q4_k_m","q3_k_m"):
            path = args.directory/(key+".json") if args.directory else BASE/"runs"/key/"bench.json"
            v = benchmark(path, models[key])
            print(f"{key.upper()}  {v['tg']:.2f} tok/s  {v['tg_seconds']:.2f} 秒")
            two.append(v)
        compare(*two)
        return
    data = calc(args.directory or BASE/"runs")
    print("GGUF  文件(MiB)  pp512(tok/s)  tg128(tok/s)  命中/48  首段文本中位(ms)  完整请求中位(ms)")
    for key, v in data.items():
        print(f"{key.upper():7} {v['size']:8,.0f} {v['pp']:12,.2f} {v['tg']:12.2f}"
              f"  {v['hits']}/48 {v['first_ms']:14.1f} {v['full_ms']:14.1f}")
    print("GGUF  读入耗时均值(ms)  生成耗时均值(s)  生成速率范围(tok/s)")
    for key, v in data.items():
        lo, hi = v["tg_range"]
        print(f"{key.upper():7} {v['pp_seconds']*1000:10.2f} {v['tg_seconds']:12.4f}  {lo:.3f} – {hi:.3f}")
    a, b, c = [data[k] for k in ("q4_k_m","q3_k_m","q4_0")]
    compare(a, b)
    print("五组 predicted_n 中位数", [median(v["output"]) for v in data.values()])
    print(f"Q4_K_M → Q4_0  tg128 变化 {100*(c['tg']/a['tg']-1):+.1f}%")
    print("按 Q4_K_M、Q4_0 顺序逐题比较", Counter(zip(a['correct'],c['correct'])))
    for i, row in enumerate(CASES):
        if a['correct'][i] != c['correct'][i]:
            print(i, row[1], "目标", row[2], "Q4_K_M", repr(a['answers'][i]),
                  "Q4_0", repr(c['answers'][i]))


if __name__ == "__main__":
    main()
