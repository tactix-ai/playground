#!/usr/bin/env python3
"""faster-whisper 中文识别质量评测（AISHELL-1 test）

算的是 CER（字错率）= 编辑距离 / 参考文本字数，字符级。
流程：读清单 → 抽样 → 转写 → 归一化（繁转简 / 去标点空格）→ CER

用法：
  python3 bench-asr-cer.py --model ~/models/fw-small --manifest /tmp/aishell_test.csv \
      --root ~/asr_data --limit 717 --seed 20261204 --out-dir ~/asr_cer/small-int8-beam5

要点（写文章时要交代的）：
  - language="zh"、task="transcribe"、temperature=0、condition_on_previous_text=False
  - 不开 vad_filter：AISHELL 每条就是一句话，开了反而会切掉头尾
  - 繁简不归一化，CER 会虚高；脚本同时统计「多少条输出里混了繁体」
  - 归一化只做四件事：繁转简、英文转小写、去标点、去空白。不做同音字合并。
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import unicodedata

try:
    from opencc import OpenCC
    _CC = OpenCC("t2s")
    HAS_OPENCC = True
except Exception:  # noqa: BLE001
    _CC = None
    HAS_OPENCC = False

_TRAD_HINT = re.compile(r"[繁體臺灣說話這個們時會發現實問題點兒東]")

CN = "零一二三四五六七八九"


def _int_to_zh(n: int) -> str:
    """0-9999 的常规读法：8→八，22→二十二，105→一百零五，1005→一千零五"""
    if n > 9999:
        return "".join(CN[int(c)] for c in str(n))
    if n < 10:
        return CN[n]
    if n < 20:
        return "十" + (CN[n % 10] if n % 10 else "")
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    if n < 1000:
        h, r = divmod(n, 100)
        s = CN[h] + "百"
        if r == 0:
            return s
        return s + ("零" + CN[r] if r < 10 else _int_to_zh(r))
    th, r = divmod(n, 1000)
    s = CN[th] + "千"
    if r == 0:
        return s
    return s + ("零" + _int_to_zh(r) if r < 100 else _int_to_zh(r))


def _year_to_zh(y: str) -> str:
    """年份逐位读：2019→二零一九"""
    return "".join(CN[int(c)] for c in y)


def _dec_to_zh(dec: str) -> str:
    return "点" + "".join(CN[int(c)] for c in dec)


def _digits_to_zh(s: str) -> str:
    """把输出里的阿拉伯数字转成与 AISHELL 转写一致的汉字写法。

    AISHELL 的参考文本全部用汉字数字（「八年」「五点六亿」「二零一四年」），
    Whisper 却常输出「8年」「5.6亿」「2014年」。不做这一步，CER 会把
    「写法差异」算成「识别错误」——那是冤枉模型，也是别人复现不出来的原因之一。
    """
    def _num_to_zh(num: str, unit: str = "") -> str:
        if unit == "年" and len(num) == 4 and num.startswith(("19", "20")):
            return _year_to_zh(num) + unit
        if "." in num:
            a, b = num.split(".", 1)
            return _int_to_zh(int(a)) + _dec_to_zh(b) + unit
        return _int_to_zh(int(num)) + unit

    # 数字 + 量词/单位优先；剩下的裸数字按常规读法
    s = re.sub(r"(\d+(?:\.\d+)?)(年|月|日|点|分|秒|个|人|次|岁|天|倍|米|公里|元|万|亿|%|％)",
               lambda m: _num_to_zh(m.group(1), m.group(2)), s)
    s = re.sub(r"\d+(?:\.\d+)?", lambda m: _num_to_zh(m.group(0)), s)
    return s


def norm(text: str) -> str:
    s = text.strip()
    if _CC is not None:
        s = _CC.convert(s)
    s = unicodedata.normalize("NFKC", s)
    s = s.lower()
    s = _digits_to_zh(s)
    # 去标点（unicode P*）与所有空白
    s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P") and not ch.isspace())
    return s


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def load_manifest(path: str, root: str, limit: int, seed: int):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        header = next(rd)
        for r in rd:
            if len(r) < 2 or not r[0].strip():
                continue
            rows.append((os.path.join(root, r[0].strip()), r[1].strip()))
    rows.sort()
    if limit and limit < len(rows):
        random.Random(seed).shuffle(rows)
        rows = sorted(rows[:limit])
    return rows, header


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="faster-whisper 模型目录或名字")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True, help="manifest 里 wav 路径的前缀")
    ap.add_argument("--limit", type=int, default=0, help="0 = 全部")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tag = os.path.basename(os.path.normpath(args.model))
    prefix = os.path.join(args.out_dir, f"{tag}-beam{args.beam}-{args.compute_type}")

    from faster_whisper import WhisperModel  # 延迟导入，--help 不需要它

    t_load = time.time()
    model = WhisperModel(args.model, device="cpu", compute_type=args.compute_type,
                         cpu_threads=args.cpu_threads)
    t_load = time.time() - t_load

    rows, header = load_manifest(args.manifest, args.root, args.limit, args.seed)
    print(f"[init] model={args.model} load={t_load:.1f}s utts={len(rows)} "
          f"opencc={'on' if HAS_OPENCC else 'OFF'} header={header}", flush=True)

    ref_tot = err_tot = 0
    audio_tot = 0.0
    dec_tot = 0.0
    trad_cnt = empty_cnt = 0
    per_cer = []
    t0 = time.time()

    with open(prefix + "-hyp.csv", "w", newline="", encoding="utf-8") as fcsv, \
            open(prefix + "-hyp.jsonl", "w", encoding="utf-8") as fjson:
        wr = csv.writer(fcsv)
        wr.writerow(["wav", "ref", "hyp", "cer", "dur_s", "dec_s", "trad"])
        for i, (wav, ref) in enumerate(rows, 1):
            t = time.time()
            segments, info = model.transcribe(
                wav, language="zh", task="transcribe", beam_size=args.beam,
                temperature=0.0, condition_on_previous_text=False,
                vad_filter=False, without_timestamps=True,
            )
            hyp = "".join(s.text for s in segments).strip()
            dt = time.time() - t

            had_trad = bool(_TRAD_HINT.search(hyp))
            nr, nh = norm(ref), norm(hyp)
            if not nh:
                empty_cnt += 1
            if had_trad:
                trad_cnt += 1
            d = edit_distance(nr, nh)
            cer = d / max(len(nr), 1)
            per_cer.append(cer)
            ref_tot += len(nr)
            err_tot += d
            audio_tot += info.duration
            dec_tot += dt

            wr.writerow([os.path.basename(wav), ref, hyp, f"{cer:.4f}",
                         f"{info.duration:.2f}", f"{dt:.2f}", int(had_trad)])
            fjson.write(json.dumps({"wav": os.path.basename(wav), "ref": ref, "hyp": hyp,
                                    "cer": cer, "dur": info.duration, "dec": dt,
                                    "trad": had_trad}, ensure_ascii=False) + "\n")

            if i % 50 == 0 or i == len(rows):
                fcsv.flush()
                fjson.flush()
                elapsed = time.time() - t0
                seen_audio = audio_tot
                print(f"[{i}/{len(rows)}] CER={err_tot/max(ref_tot,1)*100:.2f}% "
                      f"RTF={dec_tot/max(seen_audio,1e-9):.3f} "
                      f"audio={seen_audio/60:.1f}min wall={elapsed/60:.1f}min", flush=True)

    cer = err_tot / max(ref_tot, 1)
    summary = {
        "model": args.model,
        "beam_size": args.beam,
        "compute_type": args.compute_type,
        "cpu_threads": args.cpu_threads,
        "utterances": len(rows),
        "ref_chars": ref_tot,
        "edit_distance": err_tot,
        "cer": cer,
        "cer_macro": sum(per_cer) / max(len(per_cer), 1),
        "audio_minutes": audio_tot / 60,
        "decode_minutes": dec_tot / 60,
        "rtf": dec_tot / max(audio_tot, 1e-9),
        "rtf_x_realtime": audio_tot / max(dec_tot, 1e-9),
        "empty_hypotheses": empty_cnt,
        "hypotheses_with_traditional_hint": trad_cnt,
        "opencc": HAS_OPENCC,
        "model_load_s": round(t_load, 1),
        "wall_minutes": (time.time() - t0) / 60,
        "manifest": args.manifest,
        "limit": args.limit,
        "seed": args.seed,
    }
    with open(prefix + "-summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== 汇总 ===", flush=True)
    print(f"utterances      {summary['utterances']}")
    print(f"参考字数        {ref_tot}")
    print(f"编辑距离        {err_tot}")
    print(f"CER（语料级）   {cer*100:.2f}%")
    print(f"CER（句级均值） {summary['cer_macro']*100:.2f}%")
    print(f"音频            {audio_tot/60:.1f} min")
    print(f"解码            {dec_tot/60:.2f} min")
    print(f"RTF             {summary['rtf']:.3f}（{summary['rtf_x_realtime']:.2f} 倍实时）")
    print(f"空输出          {empty_cnt} 条")
    print(f"混繁体          {trad_cnt} 条（{trad_cnt/max(len(rows),1)*100:.1f}%）opencc={'on' if HAS_OPENCC else 'OFF'}")
    print(f"结果            {prefix}-summary.json / -hyp.csv", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
