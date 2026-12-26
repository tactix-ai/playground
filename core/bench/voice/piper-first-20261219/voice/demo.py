"""Jetson offline WAV → ASR → local Qwen → Piper. Never opens an audio device."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from tts import CLOCK, RATE, ROOT, Speaker, pcm_to_wav, record, sha256

SYS = ("你是离线中文语音测试程序，不能实际操作设备。将用户指令复述成简短自然的中文，"
       "保留动作、对象、地点、数值和否定词。第一句只复述指令，以句号结尾。"
       "第二句只说「仅作模拟。」。不输出引号、解释、列表或其他内容。听不清时说「请再说一遍。」")
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
END = re.compile(r"[。！？!?；;\n]+")
MODELS = Path(os.getenv("TACTIX_MODELS", Path.home() / "models"))
SERVER = Path(os.getenv("LLAMA_DIR", Path.home() / "tagtest-b12233/llama.cpp")) / "build/bin/llama-server"


def slot_hit(text, patterns):
    """Heuristic only. Not a test that the right action was selected."""
    text = re.sub(r"\s+", "", text)
    return all(re.search(pat, text) for pat in patterns)


def model_file(tag):
    return MODELS / f"qwen2.5-{tag}-instruct-q4_k_m.gguf"


@contextmanager
def start_server(out, tag):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [str(SERVER), "-m", str(model_file(tag)), "--host", "127.0.0.1",
            "--port", str(port), "-c", "2048", "-ngl", "99", "-np", "1", "-fa", "on",
            "-ctk", "f16", "-ctv", "f16", "--no-webui"]
    with (out / "server.log").open("x") as log:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited; check server.log")
                try:
                    with HTTP.open(url+"/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError("llama-server did not become ready")
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def prompt(text):
    safe = text.replace("<|", "").replace("|>", "")
    return (f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n"
            f"{safe or '（无语音）'}<|im_end|>\n<|im_start|>assistant\n")


def tokens(url, user_text, max_tokens=56):
    req = dict(prompt=prompt(user_text), n_predict=max_tokens, seed=42,
               temperature=0.0, stop=["<|im_end|>", "<|im_start|>"], cache_prompt=False,
               stream=True)
    request = urllib.request.Request(url+"/completion", data=json.dumps(req).encode(),
                                     headers={"Content-Type": "application/json"})
    with HTTP.open(request, timeout=60) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            row = json.loads(line[6:])
            if row.get("error"):
                raise RuntimeError(row["error"])
            if row.get("content"):
                yield row["content"], None
            if row.get("stop"):
                yield "", {"timings": row.get("timings"), "stop_type": row.get("stop_type")}
                return
    raise RuntimeError("incomplete SSE response")


def speak_piece(speaker, text, origin):
    """Called only on a single serial worker while SSE keeps streaming."""
    started = CLOCK()-origin
    pcm, metrics = speaker.synth(text)
    return pcm, dict(start_s=started, **metrics)


def pipeline(url, rec, speaker, worker, wav, mode, convert):
    base = CLOCK()
    text = rec.transcribe(wav)
    asr_s = CLOCK()-base
    cleaned = convert(text)
    request_at = CLOCK()-base
    reply, pending = "", ""
    futures, events = [], []
    first_text_s, finish = None, None
    for token, stats in tokens(url, cleaned):
        arrived = CLOCK()-base
        if stats is not None:
            finish = stats
            break
        if first_text_s is None and token.strip():
            first_text_s = arrived
        events.append([arrived, token])
        reply += token
        pending += token
        if mode == "phrase":
            while (m := END.search(pending)):
                piece = pending[:m.end()].strip()
                pending = pending[m.end():]
                if re.search(r"\w", piece):
                    futures.append(worker.submit(speak_piece, speaker, piece, base))
    llm_end_s = CLOCK()-base
    if finish is None or first_text_s is None:
        raise RuntimeError("no completed text")
    if re.search(r"\w", pending):
        futures.append(worker.submit(speak_piece, speaker, pending.strip(), base))
    if not futures:
        raise RuntimeError("no spoken reply")
    parts = [f.result(timeout=90) for f in futures]
    output = b"".join(pcm for pcm, _ in parts)
    complete_s = CLOCK()-base
    pieces = [metrics for _, metrics in parts]
    first_pcm_s = pieces[0]["start_s"]+pieces[0]["first_pcm_s"]
    return output, dict(mode=mode, transcript=text, simplified=cleaned, reply=reply,
                        asr_s=asr_s, request_at_s=request_at, first_text_s=first_text_s,
                        llm_ttft_s=first_text_s-request_at, llm_end_s=llm_end_s,
                        llm_s=llm_end_s-request_at, first_pcm_s=first_pcm_s,
                        complete_s=complete_s, pieces=pieces, events=events, **finish)


def check_interrupt(url):
    """Cancel client consumption mid-stream, verify a fresh request still completes."""
    initial = CLOCK()
    partial = ""
    interrupted = False
    stream = tokens(url, "请把二楼书房的空调温度设置到二十六度，风速改成最低档。")
    try:
        for token, stats in stream:
            if stats is not None:
                break
            partial += token
            if len(partial.strip()) >= 3:
                interrupted = True
                break
    finally:
        stream.close()
    closed = CLOCK()
    reply = ""
    final = None
    for token, stats in tokens(url, "关闭客厅的灯。"):
        reply += token
        final = stats
    return dict(closed_before_stop=interrupted, partial=partial, close_s=closed-initial,
                next_reply=reply, next_s=CLOCK()-closed, next_stop=final)


def run(args):
    sys.path.insert(0, str(ROOT / "asr"))
    from lab_asr import ASR
    from opencc import OpenCC
    convert = OpenCC("t2s").convert
    rows = [json.loads(line) for line in (args.inputs / "stimuli.jsonl").read_text().splitlines()]
    if len(rows) < args.limit or len({c["key"] for c in rows}) != len(rows):
        raise ValueError("missing inputs or duplicate key")
    rows = rows[:args.limit]
    for row in rows:
        path = args.inputs/row["file"]
        if path.name != row["key"]+".wav" or sha256(path) != row["sha256"]:
            raise ValueError("mismatched input WAV")
    args.out.mkdir(parents=True, exist_ok=False)
    model = model_file(args.llm)
    info = dict(backend=args.asr, asr_threads=args.asr_threads, llm=model.name,
                llm_sha256=sha256(model), server_sha256=sha256(SERVER),
                prompt=SYS, cases=len(rows), repeats=args.repeat, mode=args.mode,
                clock="time.perf_counter", inputs_sha256=sha256(args.inputs/"stimuli.jsonl"))
    started = CLOCK()
    rec = ASR(args.asr, threads=args.asr_threads)
    info["asr_load_s"] = CLOCK()-started
    started = CLOCK()
    speaker = Speaker(args.tts_threads)
    info.update(tts_load_s=CLOCK()-started, tts=speaker.info)
    started = CLOCK()
    with start_server(args.out, args.llm) as url, ThreadPoolExecutor(max_workers=1) as worker:
        info["server_start_s"] = CLOCK()-started
        # Warm all models and the worker before measuring. Exclude from summaries.
        _, warm = pipeline(url, rec, speaker, worker, args.inputs/rows[0]["file"], "phrase", convert)
        with (args.out/"info.json").open("x") as file:
            record(file, **info, warm=warm)
        with (args.out/"cases.jsonl").open("x") as file:
            for trial in range(args.repeat):
                for idx, row in enumerate(rows):
                    key = row["key"]
                    modes = ["phrase", "whole"] if args.mode=="both" else [args.mode]
                    if (trial+idx) % 2:
                        modes.reverse()
                    for mode in modes:
                        pcm, report = pipeline(url, rec, speaker, worker,
                                               args.inputs/row["file"], mode, convert)
                        audio = pcm_to_wav(args.out/f"{key}-{mode}-{trial}.wav", pcm, RATE)
                        record(file, key=key, trial=trial, ref=row["text"],
                               input_sha256=row["sha256"], audio=audio, **report,
                               asr_slots=slot_hit(report["simplified"], row["patterns"]),
                               reply_slots=slot_hit(convert(report["reply"]), row["patterns"]))
                        print(key, mode, trial, report["first_pcm_s"], report["complete_s"], flush=True)
        if args.interrupt:
            with (args.out/"interrupt.json").open("x") as file:
                record(file, **check_interrupt(url))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, default=ROOT / "voice/stimuli")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--asr", choices=["sensevoice", "paraformer", "fw-base", "fw-small", "fw-tiny"],
                        default="sensevoice")
    parser.add_argument("--llm", choices=["1.5b", "3b"], default="3b")
    parser.add_argument("--mode", choices=["phrase", "whole", "both"], default="both")
    parser.add_argument("--asr-threads", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--tts-threads", type=int, choices=range(1, 7), default=2)
    parser.add_argument("--limit", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--repeat", type=int, choices=range(1, 21), default=1)
    parser.add_argument("--interrupt", action="store_true")
    signal.signal(signal.SIGTERM, lambda *args: sys.exit(143))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
