"""Paired retrieval probe for b12233. Uses only synthetic records and loopback."""
import argparse
import json
import os
import random
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def make_cases():
    for seed in (1218, 1219):
        rng = random.Random(seed)
        numbers = rng.sample(range(100000, 1000000), 540)
        records = "".join(f"编号{i:03d}的验证码为{n}。\n" for i, n in enumerate(numbers))
        prefix = ("<|im_start|>system\n你是档案查询助手。<|im_end|>\n"
                  "<|im_start|>user\n" + records)
        # Eight different targets in each third of the list, shuffled once.
        targets = [i for start in (0, 180, 360) for i in rng.sample(range(start, start+180), 8)]
        rng.shuffle(targets)
        for target in targets:
            prompt = (prefix + f"查询编号{target:03d}的验证码。只输出六位数字，不要解释。"
                      "<|im_end|>\n<|im_start|>assistant\n")
            yield {"seed": seed, "target": target, "expected": str(numbers[target]),
                   "prompt": prompt}


def run(out, tag, kind, cases):
    bin_path = Path(os.environ["LLAMA_DIR"]) / "build/bin/llama-server"
    models = Path(os.environ.get("MODELS", Path.home() / "models"))
    suffix = "-00001-of-00002" if tag == "7b" else ""
    model = models / f"qwen2.5-{tag}-instruct-q4_k_m{suffix}.gguf"
    stem = out / f"{tag}-{kind}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    args = [bin_path, "-m", model, "--host", "127.0.0.1", "--port", str(port),
            "-ngl", "99", "-fa", "on", "-ctk", kind, "-ctv", kind, "-c", "8192",
            "-np", "1", "--no-webui"]
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{port}"
    print(tag, kind, flush=True)
    with stem.with_suffix(".log").open("w") as log, stem.with_suffix(".jsonl").open("w") as raw:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited: {proc.returncode}")
                try:
                    with http.open(url + "/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("server not ready")
            hits = 0
            for i, case in enumerate(cases, 1):
                req = dict(prompt=case["prompt"], n_predict=16, temperature=0,
                           seed=42, cache_prompt=True, id_slot=0, stream=False)
                try:
                    with http.open(url + "/completion", json.dumps(req).encode(), 120) as r:
                        result = json.load(r)
                except urllib.error.HTTPError as exc:
                    print(exc.read().decode(), flush=True)
                    raise
                print(json.dumps(result, ensure_ascii=False), file=raw, flush=True)
                if result.get("truncated") or "content" not in result:
                    raise ValueError("truncated input or missing answer")
                hits += result["content"].strip() == case["expected"]
                if i in (1, 24, 25, 48):
                    print(i, hits, result.get("tokens_evaluated"), repr(result["content"]), flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["3b", "7b"], choices=["3b", "7b"])
    args = ap.parse_args()
    out = Path(tempfile.mkdtemp(prefix="lookup-", dir="."))
    print(out, flush=True)
    cases = list(make_cases())
    with (out / "cases.jsonl").open("w") as f:
        for case in cases:
            print(json.dumps(case, ensure_ascii=False), file=f)
    for tag in args.models:
        for kind in ("f16", "q8_0"):
            run(out, tag, kind, cases)
