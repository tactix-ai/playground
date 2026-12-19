"""Independent consistency checks for the archived runs after analyze.py."""
from pathlib import Path
from statistics import mean,stdev
import json, csv
def records(name):
    return list(csv.DictReader(open(name+'.csv')))
for name in ('compare','mlc','short'):
    groups={}
    for r in records(name):
        if r.get('i')=='0': continue
        if 'events' in r and r['events']!='0': assert r['events']==r['output']
        groups.setdefault((r.get('run'),r.get('setting'),r.get('model'),r.get('limit')),[]).append(r)
    for key,rows in groups.items():
        print(name,key,len(rows),[r['output'] for r in rows])
        for metric in ('seconds','tok_s','decode_tps','ttft_s','first_event_s','total_s','engine_decode_tps'):
            if rows[0].get(metric):
                v=[float(r[metric]) for r in rows]
                print(metric,round(mean(v),5),round(stdev(v),5) if len(v)>1 else '-',min(v),max(v))
for f in Path('raw').glob('mlc*/*.freq'):
    data=[list(map(int,l.split())) for l in f.read_text().splitlines()]
    print(f,len(data),sorted(set(r[1] for r in data)),data[-1][-1]-data[0][-1])
for f in Path('raw').glob('*/session.log'):
    print(f, f.read_text().strip().splitlines()[-1][:75])

# Check the archived experiment only. A user's new run may have different counts.
from collections import Counter
from bisect import bisect_left, bisect_right

assert len(records('bench')) == 15
assert {r['ngl'] for r in records('bench') if r['tg']=='32'} == {'-1','0','99'}
assert all(r['n']=='3' for r in records('bench'))
assert [r['output'] for r in records('compare')] == ['16'] + ['128']*4
assert len(records('short')) == 15
assert all(r['output']=='40' and r['content_events']=='39' for r in records('short'))
assert len(records('mlc')) == 35
stream = [r for r in records('mlc') if r['decode_tps'] and r['i']!='0']
assert Counter(r['setting'] for r in stream)==dict(session=4,default=4,o3=4,repro=4)
for r in stream:
    assert r['output']==r['events']=='128' and r['empty_events']=='0'
    assert abs(float(r['decode_tps'])-float(r['engine_decode_tps']))<.002
for f in Path('raw').glob('*/session.log'):
    assert f.read_text().strip().endswith('exit=0'),f
assert len(Path('raw/model-check.log').read_text().splitlines())==93
assert all(l.endswith(': OK') for l in Path('raw/model-check.log').read_text().splitlines())
# Independent check of energy.py: interpolate both boundaries first, then sum trapezoids.
power = records('requests')
assert len(power)==30
for r in power:
    folder=Path('raw')/r['run']/r['model']
    req=json.loads((folder/'requests.jsonl').read_text().splitlines()[int(r['rep'])])
    assert req['result']['tokens_predicted']==128 and req['req']['cache_prompt'] is False
    a,b=req['start'],req['end']
    with (folder/'power.csv').open() as f:
        rows=csv.reader(f)
        next(rows)
        pts=[(int(t),int(v)*int(i)/1e6) for t,v,i,*rest in rows]
    ts=[t for t,_ in pts]
    def sample(t):
        k=bisect_right(ts,t)
        if t==ts[k-1]: return pts[k-1]
        x,y=pts[k-1]
        u,v=pts[k]
        return t,(y*(u-t)+v*(t-x))/(u-x)
    clip=[sample(a)]+pts[bisect_right(ts,a):bisect_left(ts,b)]+[sample(b)]
    j=sum((y+v)*(u-x)/2e9 for (x,y),(u,v) in zip(clip,clip[1:]))
    assert abs(j-float(r['energy_J']))<1e-6
print('Verified 30 energy integrals, 15 short replies, 16 MLC continuations and three GPU settings.')
