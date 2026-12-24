"""Rebuild the exact matched AISHELL-1 experiment without the old /tmp manifest."""
import argparse
import csv
import hashlib
from pathlib import Path


def get_rows(base, model):
    source = base / f"fw-{model}-beam5-int8-hyp.csv"
    with source.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {r["wav"]: r["ref"] for r in rows}
    if len(index) != len(rows) or any(not ref or Path(name).name != name for name, ref in index.items()):
        raise ValueError(f"Bad entries in {source}")
    print(source.name, len(index), hashlib.sha256(source.read_bytes()).hexdigest())
    return index


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=here.parents[1] / "results")
    p.add_argument("--output", type=Path, default=here / "manifest.csv")
    args = p.parse_args()
    tiny, base, small = [get_rows(args.source, model) for model in ("tiny", "base", "small")]
    shared = tiny.keys() & base.keys() & small.keys()
    if len(shared) != 300 or len(small) != 1000 or len(tiny) != 300 or len(base) != 300:
        raise ValueError("Expected 300 common and 1,000 total utterances")
    if any(tiny[k] != base[k] or tiny[k] != small[k] for k in shared):
        raise ValueError("Reference text mismatch")
    with args.output.open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("wav", "ref", "common300"))
        for key in sorted(small, key=lambda k: (k not in shared, k)):
            writer.writerow((key, small[key], int(key in shared)))
    print(args.output.name, hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
