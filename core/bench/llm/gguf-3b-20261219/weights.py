"""Download the selected public GGUF files, or verify a local copy without network access."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "models.json").read_text(encoding="utf8"))


def verify(path, meta):
    if path.stat().st_size != meta["bytes"]:
        raise ValueError(f"unexpected file size: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    if digest.hexdigest() != meta["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="*", help=" ".join(MODELS))
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    directory = Path(os.environ.get("TACTIX_MODELS", ROOT / "models"))
    for key in args.keys or MODELS:
        if key not in MODELS:
            p.error(f"unknown model {key}")
        m = MODELS[key]
        dest = directory / m["file"]
        if args.check_only or dest.exists():
            verify(dest, m)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                part = Path(tmp) / dest.name
                for revision in (m["revision"], "master"):
                    url = ("https://modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct-GGUF/"
                           f"resolve/{revision}/{dest.name}")
                    job = subprocess.run(["curl", "-fLSs", "--retry", "2", "--connect-timeout", "15",
                                          "--max-time", "2400", "-o", str(part), url])
                    if job.returncode == 0:
                        break
                else:
                    raise RuntimeError(f"Download failed: {dest.name}")
                verify(part, m)
                part.rename(dest)
        print(dest.name, "OK")


if __name__ == "__main__":
    main()
