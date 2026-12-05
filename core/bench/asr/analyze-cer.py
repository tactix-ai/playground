#!/usr/bin/env python3
"""对 bench-asr-cer.py 的逐条结果做事后分析

输出四类东西：
  1. 归一化消融：不做繁简 / 不做数字转换，CER 各差多少（证明方法学影响）
  2. 置信区间：对逐条结果 bootstrap，给 CER 的 95% CI
  3. 延迟分布：单句解码时间的 p50/p95，按音频时长分桶
  4. 错误画像：最常被替换的字对、完全正确的句子比例

用法：python3 analyze-cer.py --hyp ~/asr_cer/small-1000/fw-small-beam5-int8-hyp.csv --out ~/asr_cer/analysis.json
"""

import argparse
import csv
import importlib.util
import json
import os
import random
import re
import unicodedata
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_norm_module():
    spec = importlib.util.spec_from_file_location("bench_asr_cer",
                                                  os.path.join(_HERE, "bench-asr-cer.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load_norm_module()


def norm_variant(text, t2s=True, digits=True):
    s = text.strip()
    if t2s and B._CC is not None:
        s = B._CC.convert(s)
    s = unicodedata.normalize("NFKC", s).lower()
    if digits:
        s = B._digits_to_zh(s)
    return "".join(ch for ch in s
                   if not unicodedata.category(ch).startswith("P") and not ch.isspace())


def cer_of(rows, t2s, digits):
    ref_tot = err_tot = 0
    for r in rows:
        nr = norm_variant(r["ref"], t2s, digits)
        nh = norm_variant(r["hyp"], t2s, digits)
        ref_tot += len(nr)
        err_tot += B.edit_distance(nr, nh)
    return err_tot / max(ref_tot, 1), err_tot, ref_tot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    rows = []
    with open(args.hyp, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"wav": r["wav"], "ref": r["ref"], "hyp": r["hyp"],
                         "cer": float(r["cer"]), "dur": float(r["dur_s"]),
                         "dec": float(r["dec_s"])})

    ablation = {}
    for name, (t2s, digits) in {
        "naive_punct_only": (False, False),
        "+t2s": (True, False),
        "+t2s+digits (主口径)": (True, True),
    }.items():
        cer, err, refc = cer_of(rows, t2s, digits)
        ablation[name] = {"cer": cer, "edits": err, "ref_chars": refc}
        print(f"{name:24s} CER={cer*100:6.2f}%  edits={err}")

    # 逐条指标（主口径）
    per = []
    for r in rows:
        nr = norm_variant(r["ref"], True, True)
        nh = norm_variant(r["hyp"], True, True)
        d = B.edit_distance(nr, nh)
        per.append((len(nr), d, r["dur"], r["dec"], r["hyp"]))

    rnd = random.Random(args.seed)
    cer_boot = []
    n = len(per)
    for _ in range(args.boot):
        idx = [rnd.randrange(n) for _ in range(n)]
        refc = sum(per[i][0] for i in idx)
        errc = sum(per[i][1] for i in idx)
        cer_boot.append(errc / max(refc, 1))
    cer_boot.sort()
    ci = (cer_boot[int(0.025 * len(cer_boot))], cer_boot[int(0.975 * len(cer_boot)) - 1])

    perfect = sum(1 for refc, d, *_ in per if d == 0)
    digit_hyp = sum(1 for *_, h in per if re.search(r"\d", h))

    durs = sorted(r[2] for r in per)
    decs = sorted(r[3] for r in per)

    def pct(xs, p):
        return xs[min(len(xs) - 1, int(p * len(xs)))]

    buckets = [(0, 3), (3, 5), (5, 8), (8, 999)]
    by_dur = []
    for lo, hi in buckets:
        sel = [r for r in per if lo <= r[2] < hi]
        if not sel:
            continue
        refc = sum(r[0] for r in sel)
        errc = sum(r[1] for r in sel)
        dec = sum(r[3] for r in sel)
        aud = sum(r[2] for r in sel)
        by_dur.append({"bucket_s": f"{lo}-{hi}", "utts": len(sel), "cer": errc / max(refc, 1),
                       "audio_s": aud, "decode_s": dec, "rtf": dec / max(aud, 1e-9),
                       "median_decode_s": sorted(r[3] for r in sel)[len(sel) // 2]})

    # 最常见替换字对
    from difflib import SequenceMatcher
    pairs = Counter()
    for r in rows:
        nr = norm_variant(r["ref"], True, True)
        nh = norm_variant(r["hyp"], True, True)
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, nr, nh).get_opcodes():
            if tag == "replace" and (i2 - i1) == 1 and (j2 - j1) == 1:
                pairs[(nr[i1], nh[j1])] += 1
            elif tag == "delete" and (i2 - i1) == 1:
                pairs[(nr[i1], "∅")] += 1
            elif tag == "insert" and (j2 - j1) == 1:
                pairs[("∅", nh[j1])] += 1

    result = {
        "hyp": args.hyp,
        "utterances": n,
        "ablation": ablation,
        "cer": ablation["+t2s+digits (主口径)"]["cer"],
        "cer_ci95": list(ci),
        "perfect_utterances": perfect,
        "perfect_rate": perfect / n,
        "hyp_contains_digits": digit_hyp,
        "audio_minutes": sum(durs) / 60,
        "decode_minutes": sum(decs) / 60,
        "rtf": sum(decs) / sum(durs),
        "utterance_duration_s": {"p50": pct(durs, 0.5), "p95": pct(durs, 0.95), "max": durs[-1]},
        "utterance_decode_s": {"p50": pct(decs, 0.5), "p95": pct(decs, 0.95), "max": decs[-1]},
        "by_duration": by_dur,
        "top_confusions": [[a, b, c] for (a, b), c in pairs.most_common(15)],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\nCER 95% CI      [{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]  (bootstrap {args.boot})")
    print(f"完全正确        {perfect}/{n} = {perfect/n*100:.1f}%")
    print(f"输出含阿拉伯数字 {digit_hyp}/{n} = {digit_hyp/n*100:.1f}%")
    print(f"单句解码        p50={pct(decs,0.5):.2f}s  p95={pct(decs,0.95):.2f}s  max={decs[-1]:.2f}s")
    print("\n按音频时长分桶：")
    for b in by_dur:
        print(f"  {b['bucket_s']:>7s}s  n={b['utts']:4d}  CER={b['cer']*100:5.2f}%  "
              f"单句中位={b['median_decode_s']:.2f}s  RTF={b['rtf']:.3f}")
    print("\n最常见替换（ref → hyp）：")
    print("  " + "  ".join(f"{a}→{b}({c})" for a, b, c in result["top_confusions"][:12]))
    print(f"\nsaved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
