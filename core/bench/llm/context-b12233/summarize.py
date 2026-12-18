"""python3 summarize.py ctx-XXXXXXXX > results.csv"""
import csv
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["model", "metric", "tokens", "mean", "sd", "n", "change_pct"])
for name, per_k, reps in [('3b', 36, 5), ('7b', 56, 3)]:
    for cap in (2048, 4096, 8192):
        log = (root / f"{name}-{cap}.log").read_text()
        assert set(re.findall(r"n_ctx\s+=\s+(\d+)", log)) == {str(cap)}
        assert "K (f16)" in log and "V (f16)" in log
        assert re.search(r"flash_attn\s+= enabled", log)
        sizes = set(map(float, re.findall(r"CUDA0 KV buffer size =\s+([\d.]+) MiB", log)))
        assert sizes == {cap / 1024 * per_k}, (name, cap, sizes)
        writer.writerow([name, 'KV_MiB', cap, sizes.pop(), '', 1, ''])
    rows = json.loads((root / f"{name}.json").read_text())
    cases = {(r['n_depth'], r['n_prompt'], r['n_gen']): r for r in rows}
    assert len(cases) == len(rows) == 4
    for p, n, metric in ((512, 0, "pp512"), (0, 128, "tg128")):
        for depth in (0, 8192):
            r = cases[depth, p, n]
            assert (r['backends'], r['flash_attn'], r['type_k'], r['type_v'],
                    r['n_gpu_layers'], len(r['samples_ts'])) == ('CUDA', 1, 'f16', 'f16', 99, reps)
            delta = 100 * (r['avg_ts'] / cases[0, p, n]['avg_ts'] - 1)
            writer.writerow([name, metric, depth, f"{r['avg_ts']:.2f}", f"{r['stddev_ts']:.2f}",
                             reps, f'{delta:.2f}'])
assert (root / 'session.log').read_text().strip().endswith('exit=0')
