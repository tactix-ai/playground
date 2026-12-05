#!/usr/bin/env python3
"""自录测试集评估：CER + 术语命中率

对照 AISHELL（公开朗读集）看两件事：
  1. 同一模型在「自己说的、带术语的中文」上 CER 会不会明显变差
  2. 术语（Jetson / TensorRT / llama.cpp …）到底被听成了什么

用法：
  python3 bench-asr-terms.py --manifest ~/asr_terms/manifest.csv \
      --model ~/models/fw-small --out-dir ~/asr_cer/terms-small

分组按文件名前缀：t=近场术语、f=远场、n=噪声、s=语速
"""

import argparse
import csv
import importlib.util
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_norm_module():
    spec = importlib.util.spec_from_file_location(
        "bench_asr_cer", os.path.join(_HERE, "bench-asr-cer.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load_norm_module()

TERMS = ["jetson", "tensorrt", "yolov11", "yolo", "llamacpp", "llama", "cuda",
         "jetpack", "qwen", "gguf", "token", "gb"]

GROUPS = {"t": "近场·术语", "f": "远场 2m", "n": "噪声", "s": "语速/轻声"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    with open(args.manifest, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd, None)
        for r in rd:
            if len(r) >= 2 and r[0].strip():
                rows.append((r[0].strip(), r[1].strip()))
    if not rows:
        print("manifest 是空的，先跑 record-terms.sh", file=sys.stderr)
        return 2

    from faster_whisper import WhisperModel
    model = WhisperModel(args.model, device="cpu", compute_type=args.compute_type,
                         cpu_threads=args.cpu_threads)

    out_rows = []
    ref_tot = err_tot = 0
    term_total = term_hit = 0
    for wav, ref in rows:
        segments, info = model.transcribe(wav, language="zh", task="transcribe",
                                          beam_size=args.beam, temperature=0.0,
                                          condition_on_previous_text=False,
                                          vad_filter=False, without_timestamps=True)
        hyp = "".join(s.text for s in segments).strip()
        nr, nh = B.norm(ref), B.norm(hyp)
        d = B.edit_distance(nr, nh)
        ref_tot += len(nr)
        err_tot += d

        want = [t for t in TERMS if t in nr]
        hit = [t for t in want if t in nh]
        miss = [t for t in want if t not in nh]
        term_total += len(want)
        term_hit += len(hit)

        out_rows.append({"wav": os.path.basename(wav), "group": GROUPS.get(
            os.path.basename(wav)[:1], "其他"), "ref": ref, "hyp": hyp,
            "cer": d / max(len(nr), 1), "terms_in_ref": want,
            "terms_hit": hit, "terms_missed": miss, "dur": info.duration})
        print(f"{os.path.basename(wav):10s} CER={d/max(len(nr),1)*100:5.1f}%  "
              f"缺={','.join(miss) if miss else '-'}  hyp={hyp}", flush=True)

    by_group = {}
    for r in out_rows:
        g = by_group.setdefault(r["group"], {"n": 0, "cer_sum": 0.0, "term_miss": 0})
        g["n"] += 1
        g["cer_sum"] += r["cer"]
        g["term_miss"] += len(r["terms_missed"])

    summary = {
        "model": args.model,
        "utterances": len(out_rows),
        "cer": err_tot / max(ref_tot, 1),
        "ref_chars": ref_tot,
        "term_hit_rate": term_hit / max(term_total, 1),
        "terms": {"ref": term_total, "hit": term_hit},
        "by_group": {k: {"n": v["n"], "cer_macro": v["cer_sum"] / v["n"],
                         "term_missed": v["term_miss"]}
                     for k, v in by_group.items()},
        "rows": out_rows,
    }
    out = os.path.join(args.out_dir, "terms-summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== 汇总 ===")
    print(f"条数 {len(out_rows)}   CER {summary['cer']*100:.2f}%   "
          f"术语命中 {term_hit}/{term_total} = {summary['term_hit_rate']*100:.0f}%")
    for g, v in summary["by_group"].items():
        print(f"  {g:10s} n={v['n']:2d}  CER(句均)={v['cer_macro']*100:5.1f}%  "
              f"漏术语 {v['term_missed']}")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
