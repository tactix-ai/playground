"""Same normalization as export/bench-2026-12/bench-asr-cer.py, fail if OpenCC is missing."""
import re
import unicodedata
from opencc import OpenCC
_CC = OpenCC("t2s")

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
