"""Single-slot loopback llama.cpp comparison. Use the same template, inputs and seed."""
import json,os,sys,socket,time,subprocess,urllib.request,random,statistics,hashlib
from pathlib import Path
from contextlib import contextmanager
from intents import CASES, check, render, ALLOWED
ROOT=Path(__file__).resolve().parents[1]
ORIG=Path(os.environ.get("TACTIX_MODELS",ROOT/"models"))
BIN=Path(os.environ["LLAMA_DIR"])/"build/bin"
FILES={k: ORIG / m["file"] for k,m in json.loads((ROOT/"models.json").read_text()).items()}
clock=time.monotonic
def log(fp,**row):
    print(json.dumps(row,ensure_ascii=False,separators=(',',':')),file=fp,flush=True)
http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
@contextmanager
def server(tag,out,ctx=2048,kv='f16'):
    model=FILES[tag]
    assert model.is_file(),model
    with socket.socket() as s:
        s.bind(('127.0.0.1',0)); port=str(s.getsockname()[1])
    url='http://127.0.0.1:'+port
    cmd=[str(BIN/'llama-server'),'-m',str(model),'--host','127.0.0.1','--port',port,'-ngl','99','-fa','on','-c',str(ctx),'-np','1','-ctk',kv,'-ctv',kv,'--no-webui']
    print(cmd,flush=True)
    with (out/'server.log').open('x') as fp:
        t=clock()
        p=subprocess.Popen(cmd,stdout=fp,stderr=subprocess.STDOUT)
        try:
            while clock()-t<110:
                if p.poll() is not None:raise RuntimeError('server failed')
                try:
                    with http.open(url+'/health',timeout=2) as r:
                        if r.status==200:break
                except OSError:pass
                time.sleep(.2)
            else:raise TimeoutError('server')
            print('ready',round(clock()-t,3),'s',flush=True)
            yield url
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(8)
                except subprocess.TimeoutExpired:p.kill();p.wait()
def completion(url,prompt,limit=32,cache=False,force=False,grammar=None):
    req=dict(prompt=prompt,n_predict=limit,temperature=0,seed=42,cache_prompt=cache,stream=True,ignore_eos=force)
    if grammar:req['grammar']=grammar
    data=json.dumps(req).encode()
    t=clock();events=[];words=[]
    with http.open(url+'/completion',data,timeout=100) as r:
        for line in r:
            sec=clock()-t
            if not line.startswith(b'data: '):continue
            x=json.loads(line[6:])
            if x.get('stop'):
                if x.get('truncated'):raise RuntimeError('context truncated')
                stats=x['timings']
                break
            text=x.get('content','')
            if text:words.append(text);events.append(round(sec,6))
        else:raise RuntimeError('stream incomplete')
    return dict(begin=t,seconds=clock()-t,first_text_s=events[0] if events else None,answer=''.join(words),timings=stats,offsets_s=events,cache=cache)
def main(tag,action,out):
    check()
    if action=='bench':
        cmd=[str(BIN/'llama-bench'),'-m',str(FILES[tag]),'-ngl','99','-p','512','-n','128','-r','5','-fa','1','-o','json']
        print(cmd)
        with (out/'bench.json').open('x') as f:subprocess.run(cmd,stdout=f,check=True)
        rows=json.loads((out/'bench.json').read_text())
        assert len(rows)==2 and all(len(row['samples_ns'])==5 for row in rows)
        print([x['avg_ts'] for x in rows]);return
    q3=tag.startswith('four')
    with server(tag,out) as url,(out/'requests.jsonl').open('x') as fp:
        log(fp,kind='warm',**completion(url,render('你好',q3=q3)))
        if action in ('intent','constrained','cache'):
            ids=list(range(len(CASES)))
            random.Random(20261219).shuffle(ids)
            grammar='root ::= '+' | '.join(json.dumps(w) for w in sorted(ALLOWED)) if action=='constrained' else None
            correct=0
            for i in ids:
                group,text,target,*ctx=CASES[i]
                prompt=render(text,*ctx,q3=q3)
                row=completion(url,prompt,cache=action=='cache',grammar=grammar)
                ans=row['answer'].strip()
                correct+=ans==target
                log(fp,kind=action,case=i,group=group,text=text,target=target,valid=ans in ALLOWED,correct=ans==target,**row)
            print(tag,action,correct,len(ids))
        elif action=='dialog':
            messages=[]
            for i in range(28):
                messages.append(f'<|im_start|>user\n请只回复“第{i+1}轮收到”。<|im_end|>\n')
                p=''.join(messages)+'<|im_start|>assistant\n'
                row=completion(url,p,limit=16,cache=True)
                messages.append('<|im_start|>assistant\n'+row['answer']+'<|im_end|>\n')
                log(fp,kind=action,turn=i+1,chars=len(p),**row)
            print('turns',i+1)
        else: raise ValueError(action)
if __name__=='__main__':main(*sys.argv[1:],Path(os.environ['LAB_OUT']))
