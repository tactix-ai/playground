"""Parse the four case.sh logs from the pinned MLC container.
Reference: mlc-ai/mlc-llm d2118b3, cpp/serve/config.cc lines 657-663,
703-738, 801-806 and 851-869. All memory units follow the logs.
"""
import csv
import re
from pathlib import Path
from decimal import Decimal as D

ROOT = Path(__file__).resolve().parent

def parse(batch, chunk):
    raw = (ROOT / f'{batch}-{chunk}.log').read_text()
    def find(expr):
        m = re.search(expr, raw)
        if not m:
            raise ValueError(f'{batch}/{chunk} missing {expr}')
        return m.group(1)
    conf = find(r'Creating model from: (.*)')
    for key, val in [('max_batch_size',batch), ('prefill_chunk_size',chunk),
                     ('context_window_size',32768),('num_attention_heads',28),
                     ('num_key_value_heads',4),('head_dim',128)]:
        assert f'{key}={val},' in conf
    assert 'q4f16_1' in raw and 'sm_87' in raw
    # local mode caps concurrent sequences at four unless overridden.
    n = min(batch,4)
    aux = D((n+1)*88 + chunk*29*8 + chunk*128*32*4 + 48*1024**2)/D(1024**2)
    if 'Insufficient GPU memory error' in raw:
        # MLC estimates local first, followed by interactive and server.
        reported = D(find(r'temporary buffer size \(([\d.]+) MB'))
        aux_log = D(find(r'kv_aux workspace = ([\d.]+)'))
        assert abs(aux_log-aux)<D('.00051')
        comparable = reported-aux_log
        parts = sum(D(find(x+r' = ([\d.]+)')) for x in
                    ('temp_buffer','model workspace','logit processor workspace'))
        assert abs(parts-comparable)<=D('.002')
        status = 'OOM'
        total = ''
    else:
        mode = find(r'The actual engine mode is "local"\.(.*)')
        assert f'max batch size is {n},' in mode and f'prefill chunk size is {chunk}.' in mode
        total = D(find(r'Estimated total single GPU memory usage: ([\d.]+)'))
        reported = comparable = D(find(r'KVCache: .*Temporary buffer: ([\d.]+)'))
        assert abs(total-D('4085.792')-D(find(r'KVCache: ([\d.]+)'))-reported)<=D('.002')
        assert re.search('[一-龥]', raw.strip().splitlines()[-1])
        status = 'OK'
    return batch,chunk,n,status,reported,comparable,total

if __name__=='__main__':
    rows = [parse(b,c) for c in [2048,512] for b in [80,1]]
    with (ROOT/'results.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('compile_batch prefill local_limit status reported_MB temp_excl_kv_aux_MB engine_total_MB'.split())
        writer.writerows(rows)
    for row in rows:
        print(*row)
