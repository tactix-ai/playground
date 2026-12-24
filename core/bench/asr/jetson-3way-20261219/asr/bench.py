#!/usr/bin/env python3
"""Evaluate local speech models from the same mono PCM data, with per-row checkpoints."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from lab_asr import ASR, BACKENDS, DEPS, MODELS, ROOT, load_sherpa, read_wav
from score import edit_distance, norm


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get_samples(wav_root):
    with (ROOT / "manifest.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    needed = {r["wav"] for r in rows}
    common = [r for r in rows if r["common300"] == "1"]
    if len(needed) != 1000 or len(rows) != 1000 or len(common) != 300 or rows[:300] != common:
        raise ValueError("Expected 1,000 unique filenames with the common 300 first")
    if [sum(len(norm(r["ref"])) for r in group) for group in (rows, common)] != [14406, 4370]:
        raise ValueError("Normalization or reference mismatch")
    paths = {}
    for p in wav_root.rglob("*.wav"):
        if p.name not in needed:
            continue
        if p.name in paths:
            raise ValueError(f"Duplicate recording: {p.name}")
        paths[p.name] = p
    if len(paths) != 1000:
        raise ValueError(f"{len(paths)}/1000 audio files in {wav_root}")
    return rows, paths


def perturb(x, wav, db):
    """Deterministic full-utterance AWGN at the specified signal-to-noise ratio."""
    if db is None:
        return x
    seed = int.from_bytes(hashlib.sha256(("AWGN-1/" + wav).encode()).digest()[:8], "big")
    noise = np.random.default_rng(seed).standard_normal(x.shape)
    noise *= np.linalg.norm(x) / np.linalg.norm(noise) * 10 ** (-db / 20)
    noisy = x + noise
    return (noisy / max(1.0, np.max(np.abs(noisy)))).astype(np.float32)


def quantile95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def summary(rows):
    d = [r["decode_ns"] / 1e9 for r in rows]
    chars = sum(r["chars"] for r in rows)
    edits = sum(r["edits"] for r in rows)
    audio = sum(r["n_samples"] for r in rows) / 16000
    return dict(n=len(rows), ref_chars=chars, edits=edits, cer=edits/chars,
                exact=sum(r["edits"] == 0 for r in rows),
                empty=sum(not r["hyp"] for r in rows),
                median_s=statistics.median(d), p95_s=quantile95(d),
                audio_s=audio, decode_s=sum(d), rtf=sum(d)/audio)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def model_config(args):
    name = args.model
    fw = name.startswith("fw-")
    root = (MODELS if fw else DEPS) / name
    files = sorted(p for p in root.iterdir() if p.is_file() and not p.name.startswith(".")) if fw else [
        root / "model.int8.onnx", root / "tokens.txt"]
    packages = {"numpy": np.__version__}
    if not fw:
        packages["sherpa_onnx"] = load_sherpa().__version__
    else:
        for p in ("faster-whisper", "ctranslate2"):
            packages[p] = importlib.metadata.version(p)
    for p in ("opencc", "opencc-python-reimplemented"):
        try:
            packages[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    return dict(model=name, threads=args.threads, beam=args.beam if fw else None,
                itn=args.itn if name == "sensevoice" else None, awgn_db=args.noise_db,
                p95="nearest-rank", input="float32 PCM16/32768 single channel 16 kHz", hardware=platform.machine(),
                python=platform.python_version(), versions=packages, language="zh",
                model_sha256={p.name: sha256(p) for p in files},
                script_sha256={s: sha256(ROOT / s) for s in ("lab_asr.py", "bench.py", "score.py", "manifest.csv")})


def resume(old, config, refs, paths):
    if not old:
        return []
    if config != json.loads((old / "config.json").read_text()):
        raise ValueError("Refusing to mix incompatible configurations")
    done = []
    lines = (old / "raw.jsonl").read_bytes().splitlines(keepends=True)
    if len(lines) > len(refs):
        raise ValueError("Target limit below checkpoint size")
    for i, line in enumerate(lines):
        if not line.endswith(b"\n") and i == len(lines)-1:
            print("Ignoring partially written final line in source log")
            break
        r = json.loads(line)
        if r["wav"] != refs[i]["wav"] or r["ref"] != refs[i]["ref"] or sha256(paths[r["wav"]]) != r["wav_sha256"]:
            raise ValueError("Mismatched checkpoint")
        done.append(r)
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=BACKENDS)
    p.add_argument("--wav-root", type=Path, default=Path.home() / "asr_data")
    p.add_argument("--out", type=Path, default=os.getenv("LAB_OUT"))
    p.add_argument("--resume-from", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--noise-db", type=int, choices=(0, 5, 10, 15, 20))
    p.add_argument("--itn", action="store_true")
    args = p.parse_args()
    if args.out is None or not 1 <= args.limit <= 1000:
        p.error("Specify LAB_OUT (or --out) and a limit of 1 to 1000")
    if args.itn and args.model != "sensevoice":
        p.error("ITN only applies to SenseVoice")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any((out / n).exists() for n in ("config.json", "raw.jsonl", "summary.json")):
        raise FileExistsError("Choose a fresh output directory, optionally with --resume-from PREVIOUS_DIR")
    refs, paths = get_samples(args.wav_root)
    refs = refs[:args.limit]
    config = model_config(args)
    rows = resume(args.resume_from, config, refs, paths)
    save(out / "config.json", config)
    start = time.monotonic()
    asr = ASR(args.model, args.threads, itn=args.itn, beam=args.beam)
    load_s = time.monotonic() - start
    warm = asr.transcribe(paths[refs[0]["wav"]])
    info = dict(load_s=load_s, warm_wav=refs[0]["wav"], warm_output=warm,
                resumed_n=len(rows), requested_n=len(refs), source=args.resume_from.name if args.resume_from else None)
    print(json.dumps(info, ensure_ascii=False), flush=True)
    with (out / "raw.jsonl").open("x", encoding="utf8", buffering=1) as log:
        for obj in rows:
            print(json.dumps(obj, ensure_ascii=False), file=log)
        for ref in refs[len(rows):]:
            if time.time() >= int(os.getenv("LAB_END", 2**40)) - 10:
                break
            wav = ref["wav"]
            path = paths[wav]
            data = perturb(read_wav(path), wav, args.noise_db)
            t = time.monotonic_ns()
            hyp = asr.transcribe_samples(data)
            elapsed = time.monotonic_ns() - t
            nr = norm(ref["ref"])
            edits = edit_distance(nr, norm(hyp))
            obj = dict(**ref, hyp=hyp, chars=len(nr), edits=edits, n_samples=len(data),
                       start_mono_ns=t, decode_ns=elapsed, wav_sha256=sha256(path))
            print(json.dumps(obj, ensure_ascii=False), file=log)
            rows.append(obj)
            if len(rows) % 50 == 0 or len(rows) in (1, 5):
                print(json.dumps(summary(rows)), flush=True)
    if not rows:
        raise TimeoutError("No completed samples")
    info.update(peak_process_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                completed_n=len(rows), selected=summary(rows))
    if len(rows) >= 300:
        info["common300"] = summary(rows[:300])
    save(out / "summary.json", info)
    print(json.dumps(info, ensure_ascii=False), flush=True)
    if len(rows) != len(refs):
        sys.exit(124)


if __name__ == "__main__":
    main()
