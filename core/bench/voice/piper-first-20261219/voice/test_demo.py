"""No models or hardware required."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import demo
import tts


class Audio:
    def synth(self, text):
        return text.encode(), dict(startup=0, first_pcm_s=0, text=text)


class Recognition:
    def transcribe(self, wav):
        return "请打开客厅的灯。"


def simulated_sse(url, text):
    for piece in ("请打开", "客厅的灯。仅", "作模拟。"):
        yield piece, None
    yield "", {"timings": {"predicted_n": 10}}


class TestDemo(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(len(tts.CASES), len(set(c[0] for c in tts.CASES)))
        for i, (_, text, pats) in enumerate(tts.CASES):
            self.assertTrue(demo.slot_hit(text, pats))
            self.assertFalse(demo.slot_hit(tts.CASES[i ^ 1][1], pats))

    def test_paths(self):
        with ThreadPoolExecutor(max_workers=1) as worker, patch("demo.tokens", simulated_sse):
            for mode, n in [("phrase", 2), ("whole", 1)]:
                pcm, info = demo.pipeline("fake", Recognition(), Audio(), worker, "file", mode, str)
                self.assertEqual(pcm.decode(), "请打开客厅的灯。仅作模拟。")
                self.assertEqual(len(info["pieces"]), n)
                self.assertEqual(info["reply"], pcm.decode())
                self.assertLessEqual(info["first_text_s"], info["first_pcm_s"])
                self.assertLessEqual(info["first_pcm_s"], info["complete_s"])
            result = demo.check_interrupt("fake")
            self.assertTrue(result["closed_before_stop"])
            self.assertTrue(result["next_reply"].endswith("仅作模拟。"))

    def test_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            info = Path(d)/"test.jsonl"
            with info.open('x') as out:
                tts.record(out, file="path.wav")
            self.assertEqual(json.loads(info.read_text())["file"], "path.wav")
            self.assertEqual(tts.sha256(info), hashlib.sha256(info.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
