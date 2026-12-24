#!/usr/bin/env python3
"""Offline replay of paired AISHELL measurements. Requires only the standard library unless --rescore."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from fetch import MODELS

ROOT = Path(__file__).resolve().parent


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def quantile95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def metrics(rows, streaming):
    chars = sum(r["chars"] for r in rows)
    edits = sum(r["edits"] for r in rows)
    seconds = sum(r["n_samples"] for r in rows) / 16000
    result = dict(n=len(rows), ref_chars=chars, edits=edits, cer=edits / chars,
                  exact=sum(r["edits"] == 0 for r in rows), audio_s=seconds)
    if not streaming:
        times = [r["decode_ns"] / 1e9 for r in rows]
        result.update(median_s=statistics.median(times), p95_s=quantile95(times),
                      decode_s=sum(times), rtf=sum(times)/seconds,
                      empty=sum(not r["hyp"] for r in rows))
    else:
        active_s = sum(r["compute_ns"] for r in rows)/1e9
        result.update(active_s=active_s, active_rtf=active_s/seconds,
                      no_partial=sum(not r["changes"] for r in rows))
        for field in ("compute_ns", "flush_ns", "tail_ns", "max_lag_ns", "first_partial_ns"):
            data = [r[field] / 1e6 for r in rows if r[field] is not None]
            if data and (field != "first_partial_ns" or rows[0]["tail_ns"] is not None):
                result[field[:-2]+"ms"] = dict(n=len(data), median=statistics.median(data), p95=quantile95(data))
    return result


def compare(result, saved):
    for key, value in result.items():
        if isinstance(value, dict):
            compare(value, saved[key])
        else:
            require(math.isclose(value, saved[key], rel_tol=1e-10, abs_tol=1e-12), f"{key} disagrees")


def load(folder, refs, rescore):
    if rescore:
        from score import edit_distance, norm
    cfg = json.loads((folder/"config.json").read_text())
    full = json.loads((folder/"summary.json").read_text())
    streaming = cfg["model"] == "zipformer"
    require(cfg["p95"] == "nearest-rank", "Invalid percentile method")
    if (folder/"status.json").is_file():
        job = json.loads((folder/"status.json").read_text())
        require(job["rc"] == 0 and job["reason"] == "exited", f"{folder}: failed or incomplete")
    for name, digest in cfg["script_sha256"].items():
        require(Path(name).name == name, "Unexpected relative path")
        require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, f"{name} changed")
    if cfg["model"] in MODELS:
        pinned = {k: v[1] for k, v in MODELS[cfg["model"]][2].items()}
        require(cfg["model_sha256"] == pinned, f"{folder}: unexpected model")
    rows = [json.loads(line) for line in (folder/"raw.jsonl").read_text().splitlines()]
    require(len(rows) == full["requested_n"] == full["completed_n"] and 0 < len(rows) <= len(refs),
            f"{folder}: wrong number of samples")
    for ref, row in zip(refs, rows):
        require(all(row[k] == ref[k] for k in ref), f"{folder}: manifest mismatch")
        require(row["edits"] >= 0 and row["chars"] > 0 and row["n_samples"] > 0, "Invalid counts")
        require(len(row["wav_sha256"]) == 64, "Missing audio hash")
        if rescore:
            nr, nh = norm(row["ref"]), norm(row["hyp"])
            require((row["chars"], row["edits"]) == (len(nr), edit_distance(nr, nh)),
                    f"{folder}: {row['wav']} score mismatch")
        if streaming:
            require(0 <= row["flush_ns"] <= row["compute_ns"] <= row["stream_ns"], "Invalid streaming timing")
            if cfg["paced"]:
                require(row["tail_ns"] == row["stream_ns"] - row["n_samples"] * 62500,
                        "Incorrect final latency")
            for entry in row["changes"]:
                require(0 < entry["at_audio_ns"] <= row["n_samples"] * 62500
                        and 0 < entry["elapsed_ns"] <= row["stream_ns"], "Invalid partial update")
        else:
            require(row["decode_ns"] > 0, "Invalid decode time")
    compare(metrics(rows, streaming), full["selected"])
    if len(rows) >= 300:
        compare(metrics(rows[:300], streaming), full["common300"])
    return cfg, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--rescore", action="store_true", help="Check text from scratch with opencc-python-reimplemented")
    p.add_argument("--limit", type=int, help="Report a prefix of the matched set")
    args = p.parse_args()
    with (ROOT/"manifest.csv").open(encoding="utf8", newline="") as f:
        refs = list(csv.DictReader(f))
    data = [(d, *load(d, refs, args.rescore)) for d in args.runs]
    n = min(len(rows) for _, _, rows in data)
    if args.limit is not None:
        require(1 <= args.limit <= n, "Invalid comparison length")
        n = args.limit
    first = data[0][2][:n]
    if n in (300, 1000):
        require(sum(r["chars"] for r in first) == {300:4370,1000:14406}[n], "Reference length mismatch")
    print(json.dumps(dict(matched=n, rescored=args.rescore, baseline=data[0][0].name)))
    for folder, cfg, rows in data:
        selected = rows[:n]
        for a, b in zip(first, selected):
            require(all(a[k] == b[k] for k in ("wav_sha256","chars","n_samples")), "Unmatched audio/reference")
        report = metrics(selected, cfg["model"] == "zipformer")
        diffs = [b["edits"] - a["edits"] for a, b in zip(first, selected)]
        report.update(run=folder.name, model=cfg["model"], threads=cfg["threads"],
                      noise_db=cfg.get("awgn_db", cfg.get("noise_db")), itn=cfg.get("itn"),
                      delta_cer_pp_vs_first=sum(diffs)*100/report["ref_chars"],
                      fewer_errors=sum(x < 0 for x in diffs), more_errors=sum(x > 0 for x in diffs))
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
