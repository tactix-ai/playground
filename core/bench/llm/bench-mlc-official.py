import json, time, statistics, sys
from mlc_llm import MLCEngine
from mlc_llm.serve import EngineConfig

lib = sys.argv[1] if len(sys.argv) > 1 else "/models/mlc-7b-repro.so"
cfg = EngineConfig(max_total_sequence_length=2048, prefill_chunk_size=256,
                   max_num_sequence=1, verbose=False)
print("loading engine (ctx=2048, prefill=256)...", flush=True)
engine = MLCEngine(model="/models/mlc-7b", model_lib=lib, engine_config=cfg)
print("engine ready", flush=True)

prompts = [d["text"] for d in json.load(open("/models/prompts/completion_16.json"))][:4]
list(engine.completions.create(prompt=prompts[0], max_tokens=16, stream=True))
print("warmup done", flush=True)

res = []
for i, p in enumerate(prompts):
    t0 = time.time(); tf = tl = None; n = 0
    for _ in engine.completions.create(prompt=p, max_tokens=128, stream=True):
        now = time.time()
        if tf is None: tf = now
        n += 1; tl = now
    dec = (n - 1) / (tl - tf) if n > 1 and tl > tf else float("nan")
    res.append(dec)
    print(f"prompt{i+1}  tokens={n:3d}  ttft={tf-t0:.3f}s  decode={dec:6.2f} tok/s", flush=True)

print(f"\n平均 decode = {statistics.mean(res):.2f} tok/s", flush=True)
print("对照：官方 21.75 / 上轮 chat 方式 15.92", flush=True)
