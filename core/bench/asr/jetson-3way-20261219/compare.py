"""Recompute the article's aggregates from one paired numeric table, Python 3.9+."""
import collections
import csv
import hashlib
import io
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
DIGEST = 'a288cb81b18d04c3c5ffc608ad78749df3f750038c0c23e2975d9c08ebe4663c'
NAMES = {"para": "Paraformer", "sense": "SenseVoice", "small": "Whisper small"}


def read_rows():
    data = (ROOT / "paired.csv").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("paired.csv does not match this revision")
    rows = [{k: (v if k == "wav" else int(v) if v else None) for k, v in row.items()}
            for row in csv.DictReader(io.StringIO(data.decode("utf-8")))]
    sub = [r for r in rows if r["common300"] == 1]
    if (len(rows), len({r["wav"] for r in rows}), len(sub)) != (1000, 1000, 300):
        raise ValueError("Expected 1000 unique recordings with a 300-recording subset")
    if sum(r["chars"] for r in rows) != 14406 or sum(r["chars"] for r in sub) != 4370:
        raise ValueError("Unexpected denominator")
    for r in rows:
        for key in NAMES:
            if (r[key + "_10db"] is not None) != bool(r["common300"]):
                raise ValueError("Unpaired 10 dB row")
    return rows, sub


def rate(rows, field):
    return 100 * sum(r[field] for r in rows) / sum(r["chars"] for r in rows)


def stats(rows, key):
    # Each decode time is an integer number of ns. P95 uses nearest rank.
    times = sorted(r[key + "_ns"] / 1e6 for r in rows)
    errors = [r[key + "_edits"] for r in rows]
    return dict(edits=sum(errors), cer=rate(rows, key + "_edits"),
                exact=errors.count(0), median=median(times),
                p95=times[math.ceil(0.95 * len(times)) - 1])


def agreement(rows):
    return collections.Counter(tuple(r[m + "_edits"] == 0 for m in NAMES) for r in rows)


def main():
    rows, sub = read_rows()
    print(f"{len(rows)} 句，{sum(r['chars'] for r in rows)} 字，"
          f"{sum(r['samples'] for r in rows)/16000/60:.3f} 分钟，"
          f"录音时长中位数 {median(r['samples'] for r in rows)/16000:.3f} s")
    print("模型 | 编辑 | CER | 整句一致 | 中位数 | P95")
    for key, name in NAMES.items():
        s = stats(rows, key)
        print(f"{name} | {s['edits']} | {s['cer']:.3f}% | {s['exact']} | "
              f"{s['median']:.1f} ms | {s['p95']:.1f} ms")
    pairs = collections.Counter((r["para_edits"] == 0, r["sense_edits"] == 0) for r in rows)
    print(f"只比较 Paraformer 与 SenseVoice：均一致 {pairs[1,1]}，仅前者 {pairs[1,0]}，"
          f"仅后者 {pairs[0,1]}，均不一致 {pairs[0,0]}")
    print("三款中整句匹配的组合")
    for flags, count in agreement(rows).most_common():
        print(" + ".join(n for n, ok in zip(NAMES.values(), flags) if ok) or "均不匹配", count)
    print("百分数先展开，再评分（1000 句）")
    for key, name in NAMES.items():
        print(name, sum(r[key+"_pct"] for r in rows), f"{rate(rows, key+'_pct'):.3f}%")
    print(f"配对的 {len(sub)} 句，{sum(r['chars'] for r in sub)} 字，原音与 10 dB 白噪声")
    for key, name in NAMES.items():
        for f in (key+"_edits", key+"_10db"):
            print(name, f, sum(r[f] for r in sub), f"{rate(sub, f):.3f}%",
                  "整句一致", sum(r[f] == 0 for r in sub))


if __name__ == "__main__":
    main()
