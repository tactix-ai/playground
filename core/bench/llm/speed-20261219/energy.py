"""Integrate board input power over each request, using monotonic timestamps."""
import csv, json, os, socket, subprocess, sys, threading, time, urllib.request
from pathlib import Path
from bisect import bisect_right
from statistics import mean, stdev

def integrate(rows, start, end):
    ts = [r[0] for r in rows]
    assert ts[0] <= start < end <= ts[-1]
    total = 0
    for i in range(bisect_right(ts,start)-1, bisect_right(ts,end-1)):
        t,p = rows[i]
        u,q = rows[i+1]
        assert 0 < u-t <= 250_000_000, 'sampling gap'
        a,b = max(start,t),min(end,u)
        total += (p+(q-p)*((a+b-2*t)/(2*(u-t))))*(b-a)/1e9
    return total

def measure(out, tag):
    hw = Path('/sys/class/hwmon')
    lab, = [p for p in hw.glob('hwmon*/in*_label') if p.read_text().strip()=='VDD_IN']
    index = lab.name[2:-6]
    sensors = [lab.with_name(f'{prefix}{index}_input') for prefix in ('in','curr')]
    sensors += [Path('/sys/class/devfreq/17000000.gpu/cur_freq'),
                Path('/sys/class/thermal/thermal_zone8/temp')]
    sensors += sorted(hw.glob('hwmon*/oc*_event_cnt'))
    stop = threading.Event()
    def sample():
        with (out/'power.csv').open('x',buffering=1) as f:
            w=csv.writer(f)
            w.writerow(['ns']+list(map(str,sensors)))
            while not stop.is_set():
                t=time.monotonic_ns()
                v=[int(p.read_text()) for p in sensors]
                w.writerow([(t+time.monotonic_ns())//2]+v)
                stop.wait(.05)
    suffix='-00001-of-00002' if tag=='7b' else ''
    model=Path.home()/'models'/f'qwen2.5-{tag}-instruct-q4_k_m{suffix}.gguf'
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=str(s.getsockname()[1])
    url='http://127.0.0.1:'+port
    http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    args=[os.environ['LLAMA_DIR']+'/build/bin/llama-server','-m',str(model),
          '--host','127.0.0.1','--port',port,'-ngl','99','-fa','on','-c','2048',
          '-ctk','f16','-ctv','f16','-np','1','--no-webui']
    out.mkdir()
    with (out/'server.log').open('w') as f, (out/'requests.jsonl').open('x') as raw:
        proc=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT)
        thread=threading.Thread(target=sample)
        try:
            for _ in range(180):
                if proc.poll() is not None: raise RuntimeError('server exited')
                try:
                    with http.open(url+'/health',timeout=2) as r:
                        if r.status==200: break
                except OSError: pass
                time.sleep(.5)
            else: raise TimeoutError('server')
            thread.start()
            time.sleep(1)
            for i,n in enumerate([32]+[128]*5):
                req=dict(prompt='请详细介绍太阳系的八颗行星。',n_predict=n,ignore_eos=True,
                         cache_prompt=False,stream=False,temperature=0,seed=42)
                t=time.monotonic_ns()
                with http.open(url+'/completion',json.dumps(req).encode(),timeout=120) as r:
                    data=r.read()
                end=time.monotonic_ns()
                result=json.loads(data)
                print(json.dumps(dict(i=i,start=t,end=end,req=req,result=result),
                                 ensure_ascii=False),file=raw,flush=True)
                assert thread.is_alive() and result['tokens_predicted']==n and not result.get('truncated')
                time.sleep(1)
        finally:
            stop.set()
            if thread.ident: thread.join()
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(15)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def summarize(out):
    with (out/'power.csv').open() as f:
        reader=csv.reader(f)
        next(reader)
        rows=[(int(t),int(v)*int(i)/1e6) for t,v,i,*_ in reader]
    runs=[json.loads(s) for s in (out/'requests.jsonl').read_text().splitlines()]
    assert [r['i'] for r in runs]==list(range(6))
    values=[]
    for r in runs[1:]:
        assert r['result']['tokens_predicted']==128
        sec=(r['end']-r['start'])/1e9
        joules=integrate(rows,r['start'],r['end'])
        values.append((sec,joules,joules/sec,128/sec,128/joules))
    print(out,'seconds J W tok/s tok/J')
    for v in values: print(*v)
    print('mean',*map(mean,zip(*values)))
    print('sd',*map(stdev,zip(*values)))
    print('total tok/J',640/sum(v[1] for v in values))

if __name__=='__main__':
    out=Path(sys.argv[1])
    if len(sys.argv)>2: measure(out,sys.argv[2])
    summarize(out)
