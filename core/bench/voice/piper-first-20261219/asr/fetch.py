#!/usr/bin/env python3
"""Fetch only pinned model data. Never run downloaded repository source."""
import argparse
import concurrent.futures
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

MODELS = {
    "sensevoice": ("sense-voice-zh-en-ja-ko-yue-2024-07-17", "2365baeacb507f821a0c8120fcee3d484dba7a07", {
        "model.int8.onnx": (239233841, "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"),
        "tokens.txt": (315894, "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc")}),
    "paraformer": ("paraformer-zh-2023-09-14", "def027084691107096b5ebba69785756d63de6c5", {
        "model.int8.onnx": (243371218, "f36a0433bcf096bd6d6f11b80a3ac8bed110bdca632fe0d731df8d1a84475945"),
        "tokens.txt": (75756, "59aba8873a2ed1e122c25fee421e25f283b63290efbde85c1f01a853d83cb6e6")}),
    "zipformer": ("streaming-zipformer-zh-int8-2025-06-30", "a65c41b60ff6b0a4da38b0e64eabf038861c2318", {
        "encoder.int8.onnx": (161141793, "5ac51e27981bb4dab01bb9be4958453ba50c3b61c063ddda0eab23fd3671aa4f"),
        "decoder.onnx": (5165083, "06522ad63cec0fdf6809f4e1db9bb4f7d710c34582e3b35db62ac60eccafac7e"),
        "joiner.int8.onnx": (1033416, "b34584dc6f561089e1d747fedebb3765f2caa72c927ef54d7ca55e5ae40a814b"),
        "tokens.txt": (20628, "6193c7ea1c96d0d9a1e9652789b40d13a8a913b434a5451e93158f5a09fd6652")})
}
ROOT = Path(__file__).resolve().parent.parent / "deps/asr"


def download(url, dst, num_bytes, digest, workers):
    def check(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for data in iter(lambda: f.read(1 << 20), b""):
                h.update(data)
        if path.stat().st_size != num_bytes or h.hexdigest() != digest:
            raise RuntimeError(f"Failed size or SHA256 verification: {path}")
        print(digest, dst.name, flush=True)

    if dst.exists():
        check(dst)
        return
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".parts-") as td:
        step = 4 * 1024 * 1024
        def piece(start):
            end = min(start + step, num_bytes) - 1
            size = end - start + 1
            target = Path(td, str(start))
            for _ in range(3):
                job = subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https",
                                      "-fsSL", "--connect-timeout", "15", "--max-time", "120",
                                      "--max-filesize", str(size), "--range", f"{start}-{end}",
                                      url, "-o", str(target)])
                if job.returncode == 0 and target.stat().st_size == size:
                    return target
            raise RuntimeError(f"{url} range {start}..{end}")
        merged = Path(td, "merged")
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool, merged.open("wb") as out:
            for path in pool.map(piece, range(0, num_bytes, step)):
                with path.open("rb") as inp:
                    shutil.copyfileobj(inp, out)
        check(merged)
        merged.replace(dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=MODELS)
    p.add_argument("--host", choices=("huggingface.co", "hf-mirror.com"), default="huggingface.co")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = p.parse_args()
    for model in args.models:
        out = Path(os.getenv("TACTIX_ASR_DEPS", ROOT)) / model
        out.mkdir(parents=True, exist_ok=True)
        name, rev, files = MODELS[model]
        print(model, rev, flush=True)
        for file, (num_bytes, sha) in files.items():
            url = f"https://{args.host}/csukuangfj/sherpa-onnx-{name}/resolve/{rev}/{file}"
            download(url, out / file, num_bytes, sha, args.workers)


if __name__ == "__main__":
    main()
