"""MLC 0.20 single-stream timing. Keep usage separate from content events."""
import json,sys,time
from pathlib import Path
from mlc_llm import MLCEngine
from mlc_llm.serve import EngineConfig

chunk,lib,task=sys.argv[1:]
base=Path('/tmp/test-model')
base.mkdir()
for f in Path('/models/mlc-7b').iterdir():
    if f.name=='mlc-chat-config.json':
        data=json.loads(f.read_text())
        data['prefill_chunk_size']=data['model_config']['prefill_chunk_size']=int(chunk)
        data['model_config']['max_batch_size']=1
        (base/f.name).write_text(json.dumps(data))
    else:
        (base/f.name).symlink_to(f)
cfg=EngineConfig(max_total_sequence_length=8192 if task=='chat' else 2048,
                 prefill_chunk_size=int(chunk),max_num_sequence=1,
                 prefix_cache_mode='disable')
engine=MLCEngine(model=str(base),device='cuda',mode='local',model_lib=lib,engine_config=cfg)
try:
    prompts=[d['text'] for d in json.load(open('/models/prompts/completion_16.json'))][:4]
    for i,p in enumerate(['Warm up the model.']+prompts):
        n=16 if i==0 else 128
        if task=='chat':
            if i==4: n=256
            messages=[dict(role='user',content='请连续数数，从 1 开始每个数字之间用逗号分隔，不要停，一直数下去：1, 2, 3,')]
            t=time.monotonic_ns()
            r=engine.chat.completions.create(messages=messages,max_tokens=n,temperature=0)
            elapsed=(time.monotonic_ns()-t)/1e9
            print('ROW',json.dumps(dict(i=i,limit=n,usage=r.usage.model_dump(),seconds=elapsed,
                                         tps=r.usage.completion_tokens/elapsed)))
            continue
        t=time.monotonic_ns()
        stamps=[]
        usage=None
        for event in engine.completions.create(prompt=p,max_tokens=n,temperature=0,stream=True,
                                                stream_options={'include_usage':True}):
            now=time.monotonic_ns()
            if event.usage is not None: usage=event.usage
            if event.choices:
                stamps.append((now-t,len(event.choices[0].text or '')))
        dt=(time.monotonic_ns()-t)/1e9
        assert usage is not None
        count=usage.completion_tokens
        first,last=stamps[0][0],stamps[-1][0]
        dec=(count-1)*1e9/(last-first) if count>1 and last>first else None
        print('ROW',json.dumps(dict(i=i,limit=n,events=stamps,usage=usage.model_dump(),
                                     seconds=dt,tps=count/dt,decode=dec,ttft=first/1e9)))
finally:
    engine.terminate()
