"""Use the same four completion strings as MLC. Record HTTP timing separately."""
import json,os,socket,time,subprocess,urllib.request
from pathlib import Path
model=Path.home()/'models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf'
prompts=json.loads((Path.home()/'models/prompts/completion_16.json').read_text())[:4]
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
url=f'http://127.0.0.1:{port}'
http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
args=[os.environ['LLAMA_DIR']+'/build/bin/llama-server','-m',str(model),
      '--host','127.0.0.1','--port',str(port),'-c','2048','-ngl','99','-np','1',
      '-fa','on','-ctk','f16','-ctv','f16','--no-webui']
proc=subprocess.Popen(args)
try:
    for _ in range(180):
        if proc.poll() is not None: raise RuntimeError('server exited')
        try:
            with http.open(url+'/health',timeout=2) as r:
                if r.status==200: break
        except OSError: pass
        time.sleep(.5)
    else: raise TimeoutError('server')
    for i,p in enumerate(['Warm up the model.']+[r['text'] for r in prompts]):
        req=dict(prompt=p,n_predict=128 if i else 16,temperature=0,cache_prompt=False,stream=True)
        events=[]
        start=time.monotonic_ns()
        with http.open(url+'/completion',json.dumps(req).encode(),timeout=120) as r:
            for line in r:
                ns=time.monotonic_ns()-start
                if not line.startswith(b'data: '): continue
                row=json.loads(line[6:])
                if row.get('stop'):
                    stats=row['timings']
                    break
                events.append([ns,len(row['content'])])
            else: raise ValueError('incomplete')
        print(json.dumps(dict(i=i,events=events,seconds=(time.monotonic_ns()-start)/1e9,
                              timings=stats)),flush=True)
finally:
    proc.terminate()
    try: proc.wait(15)
    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
