"""Recalculate all complete runs. Usage: python3 -B analyze.py raw"""
import csv, json, sys, statistics as s
from pathlib import Path
from energy import integrate
base=Path(sys.argv[1])
def table(file,cols,rows):
    with open(file,'w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(cols.split())
        for row in rows:
            w.writerow([round(v,6) if isinstance(v,float) else v for v in row])
            print(*[round(v,4) if isinstance(v,float) else v for v in row])
def benches():
    for sub in ('original','maxn'):
        files=sorted((base/sub).glob('*.json'))
        # short.sh also benchmarks tg32 with the November binary.
        if sub=='original' and (base/'short/gpu.json').exists():
            files.append(base/'short/gpu.json')
        for f in files:
            for r in json.loads(f.read_text()):
                t=r['n_prompt']+r['n_gen']
                v=[t*1e9/n for n in r['samples_ns']]
                assert abs(s.mean(v)-r['avg_ts'])<.001
                yield sub,('7b' if f.stem in ('default','cpu','gpu') else f.stem),r['n_gpu_layers'],r['n_prompt'],r['n_gen'],len(v),s.mean(v),s.stdev(v)
def energy():
    for folder in sorted(base.glob('*/*/power.csv')):
        with folder.open() as f:
            reader=csv.reader(f)
            header=next(reader)
            oc3=next(i for i,h in enumerate(header) if h.endswith('/oc3_event_cnt'))
            data=[tuple(map(int,row)) for row in reader]
        series=[(r[0],r[1]*r[2]/1e6) for r in data]
        runs=[json.loads(line) for line in (folder.parent/'requests.jsonl').read_text().splitlines()]
        assert len(runs)==6
        for req in runs[1:]:
            a,b=req['start'],req['end']
            n=req['result']['tokens_predicted']
            assert n==128 and not req['result']['truncated']
            t=(b-a)/1e9
            j=integrate(series,a,b)
            v=[r for r in data if a<=r[0]<=b]
            yield folder.parts[-3],folder.parts[-2],req['i'],t,j,j/t,n/t,n/j,len(v),min(r[3] for r in v),max(r[3] for r in v),max(r[4] for r in v),v[-1][oc3]-v[0][oc3]
def mlc():
    for f in sorted(list(base.glob('mlc*/*.log'))+list(base.glob('chunk*/session.log'))):
        for line in f.read_text().splitlines():
            if not line.startswith('ROW '): continue
            d=json.loads(line[4:]); u=d['usage']; k=u['completion_tokens']
            events=d.get('events',[])
            if events:
                assert k>1 and len(events)>1
                a,b=events[0][0],events[-1][0]
                assert abs((k-1)*1e9/(b-a)-d['decode'])<1e-6
                assert abs(a/1e9-d['ttft'])<1e-8
            assert abs(k/d['seconds']-d['tps'])<1e-6
            yield f.parent.name,f.stem,d['i'],d['limit'],u['prompt_tokens'],k,len(events),sum(l==0 for t,l in events),d['seconds'],d['tps'],d.get('decode',''),d.get('ttft',''),u['extra']['decode_tokens_per_s'],u['extra']['ttft_s']
table('bench.csv','build model ngl pp tg n mean_tps sd_tps',benches())
power=list(energy())
table('requests.csv','run model rep duration_s energy_J mean_W tok_s tok_J points gpu_min_Hz gpu_max_Hz peak_mC oc3_delta',power)
for k in sorted(set(r[:2] for r in power)):
    a=[r for r in power if r[:2]==k]
    print(k,'s, J, W, tok/s, tok/J, sd(tok/J), OC3',*[round(x,5) for x in
          [s.mean(r[3] for r in a),s.mean(r[4] for r in a),sum(r[4] for r in a)/sum(r[3] for r in a),
           640/sum(r[3] for r in a),640/sum(r[4] for r in a),s.stdev(r[7] for r in a),sum(r[-1] for r in a)]])
table('mlc.csv','run setting i limit input output events empty_events seconds tok_s decode_tps ttft_s engine_decode_tps engine_ttft_s',mlc())
def comparisons():
    f=base/'compare.jsonl'
    if not f.exists(): return
    for line in f.read_text().splitlines():
        d=json.loads(line)
        a=d['events']
        t=d['timings']
        n=t['predicted_n']
        assert n==len(a)
        yield d['i'],t['prompt_n'],n,len(a),d['seconds'],n/d['seconds'],(n-1)*1e9/(a[-1][0]-a[0][0]),a[0][0]/1e9
table('compare.csv','i input output events seconds tok_s decode_tps ttft_s',comparisons())
def short_runs():
    for f in sorted(base.glob('short/*.jsonl')):
        records=[json.loads(l) for l in f.read_text().splitlines()]
        assert len(records)==6
        for r in records[1:]:
            assert r['timings']['predicted_n']==40 and r['events']
            yield f.stem,r['i'],r['timings']['prompt_n'],40,len(r['events']),r['events'][0][0]/1e9,r['seconds']
table('short.csv','model rep input output content_events first_event_s total_s',short_runs())
