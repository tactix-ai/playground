"""Use Python 3.9+. python3 analyze.py bench-... budget-... lookup-..."""
import argparse
from collections import Counter
import csv
import json
import re
import statistics
from pathlib import Path


def read_kv(log, kind, capacity):
    text = log.read_text()
    def number(label):
        vals = set(re.findall(label + r"\s+=\s+([\d.]+)", text))
        if len(vals) != 1:
            raise ValueError((log, label, vals))
        return float(vals.pop())
    if (number('n_ctx'), number('n_seq_max')) != (capacity, 1):
        raise ValueError(log)
    if not all(t in text for t in [f"K ({kind})", f"V ({kind})", "8192 cells" if capacity == 8192 else f"{capacity} cells"]):
        raise ValueError(log)
    if not re.search(r"flash_attn\s+= enabled", text):
        raise ValueError(log)
    size = number("llama_kv_cache: size")
    allocated = number("CUDA0 KV buffer size")
    # Check the log against model geometry, allowing for the logged 0.01 MiB precision.
    expected = (number('n_layer') * number('n_head_kv') *
                (number('n_embd_head_k') + number('n_embd_head_v')) *
                capacity * (2 if kind == 'f16' else 34/32) / 2**20)
    if abs(size - expected) > 0.0051:
        raise ValueError((log, expected, size))
    return [size, allocated, number('CUDA0 compute buffer size'), number('CUDA_Host compute buffer size')]


def write_table(dest, header, rows):
    with dest.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def benchmark(folder):
    if not (folder / "session.log").read_text().strip().endswith("exit=0"):
        raise ValueError("incomplete run")
    mem, speed = [], []
    for model in ('3b', '7b'):
        baseline = {}
        for kind in ('f16', 'q8_0'):
            stem = folder / f"{model}-{kind}"
            mem.append([model, kind, 8192, *read_kv(stem.with_suffix('.log'), kind, 8192)])
            tests = json.loads(stem.with_suffix('.json').read_text())
            if sorted(r["n_depth"] for r in tests) != [0, 4096, 8192]:
                raise ValueError(stem)
            for r in tests:
                if (r['n_prompt'], r['n_gen'], r['type_k'], r['type_v'], r['flash_attn'],
                    r['backends'], r['n_gpu_layers'], len(r['samples_ns'])) != (0,128,kind,kind,1,'CUDA',99,3):
                    raise ValueError(stem)
                x = [1e9 * 128 / n for n in r['samples_ns']]
                avg, sd = statistics.mean(x), statistics.stdev(x)
                if abs(avg-r['avg_ts']) > 1e-5 or abs(sd-r['stddev_ts']) > 1e-5:
                    raise ValueError(stem)
                depth = r['n_depth']
                delta = 100 * (avg / baseline.setdefault(depth, avg) - 1)
                speed.append([model, kind, depth, f'{avg:.2f}', f'{sd:.3f}', f'{delta:+.2f}'])
    return mem, speed


def retrieval(folder):
    cases = [json.loads(line) for line in (folder / "cases.jsonl").read_text().splitlines()]
    if len(cases) != 48 or len(set((c['seed'], c['target']) for c in cases)) != 48:
        raise ValueError("wrong case count")
    rows = []
    for model in ('3b', '7b'):
        answers = []
        for kind in ('f16', 'q8_0'):
            stem = folder / f'{model}-{kind}'
            log = stem.with_suffix('.log').read_text()
            if 'n_slots = 1, n_ctx_slot = 8192' not in log or f'qwen2.5-{model}-' not in log:
                raise ValueError(stem)
            proc = folder.parent / 'process-session.log'
            if proc.exists():
                port = re.search(r'listening on http://127\.0\.0\.1:(\d+)', log).group(1)
                cmd = f'--port {port} -ngl 99 -fa on -ctk {kind} -ctv {kind} -c 8192 -np 1'
                if not any(cmd in line and f'qwen2.5-{model}-' in line for line in proc.read_text().splitlines()):
                    raise ValueError(f"wrong command for {stem}")
            answers.append([json.loads(line) for line in stem.with_suffix('.jsonl').read_text().splitlines()])
        if any(len(group) != len(cases) for group in answers):
            raise ValueError("missing answers")
        for c, a, b in zip(cases, *answers):
            if any(r['truncated'] for r in (a,b)) or a['tokens_evaluated'] != b['tokens_evaluated']:
                raise ValueError(c['target'])
            for r in (a, b):
                cfg = r['generation_settings']
                if (r['prompt'], cfg['seed'], cfg['temperature'], r['id_slot']) != (c['prompt'],42,0,0):
                    raise ValueError(f"prompt or sampler mismatch: {c['target']}")
            x, y = a['content'].strip(), b['content'].strip()
            rows.append([model, c['seed'], c['target'], a['tokens_evaluated'], c['expected'],
                         x, y, int(x==c['expected']), int(y==c['expected']), int(x==y)])
    for model in ('3b', '7b'):
        group = [r for r in rows if r[0] == model]
        tally = Counter(tuple(r[-3:-1]) for r in group)
        print(model, "both / f16 only / q8 only / neither:",
              *(tally[key] for key in ((1,1), (1,0), (0,1), (0,0))),
              "different outputs:", sum(not r[-1] for r in group))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bench', type=Path)
    parser.add_argument('budget', type=Path)
    parser.add_argument('lookup', type=Path)
    args = parser.parse_args()
    mem, speed = benchmark(args.bench)
    for n, kind in [(4096, "f16"), (7680, "q8_0"), (7936, "q8_0")]:
        mem.append(["7b", kind, n, *read_kv(args.budget / f'{n}-{kind}.log', kind, n)])
    write_table(Path('memory.csv'), 'model type capacity kv_MiB cuda_kv_MiB cuda_compute_MiB host_compute_MiB', mem)
    write_table(Path('speed.csv'), 'model type depth tg128_tok_s sd_tok_s change_pct', speed)
    write_table(Path('retrieval.csv'), 'model seed target tokens expected f16 q8_0 f16_ok q8_ok same', retrieval(args.lookup))
