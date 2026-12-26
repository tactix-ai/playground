"""Offline WAV / waveform transcription. Uses only local weights and CPU."""
from __future__ import annotations

import os
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEPS = Path(os.getenv("TACTIX_ASR_DEPS", ROOT.parent / "deps/asr"))
MODELS = Path(os.getenv("TACTIX_MODELS", Path.home() / "models"))
BACKENDS = ("sensevoice", "paraformer", "fw-small", "fw-base", "fw-tiny")


def read_wav(filename):
    with wave.open(str(filename), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError("Expected mono PCM16 16 kHz WAV")
        data = w.readframes(w.getnframes())
        if not data or len(data) != w.getnframes() * 2:
            raise ValueError("Empty or truncated WAV")
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def load_sherpa():
    if (DEPS / "python").is_dir() and str(DEPS / "python") not in sys.path:
        sys.path.insert(0, str(DEPS / "python"))
    import sherpa_onnx
    return sherpa_onnx


class ASR:
    def __init__(self, backend="sensevoice", threads=4, *, itn=False, beam=5):
        if backend not in BACKENDS or threads <= 0 or beam <= 0:
            raise ValueError((backend, threads, beam))
        if itn and backend != "sensevoice":
            raise ValueError("ITN flag only applies to SenseVoice")
        self.backend = backend
        self.beam = beam
        self.threads = threads
        if backend.startswith("fw-"):
            from faster_whisper import WhisperModel
            self.model = WhisperModel(str(MODELS / backend), device="cpu", compute_type="int8",
                                      cpu_threads=threads, local_files_only=True)
        else:
            sherpa = load_sherpa()
            model = DEPS / backend / "model.int8.onnx"
            tokens = DEPS / backend / "tokens.txt"
            for f in (model, tokens):
                if not f.is_file():
                    raise FileNotFoundError(f)
            options = dict(tokens=str(tokens), num_threads=threads, provider="cpu",
                           decoding_method="greedy_search", sample_rate=16000)
            if backend == "sensevoice":
                self.model = sherpa.OfflineRecognizer.from_sense_voice(
                    model=str(model), language="zh", use_itn=itn, **options)
            else:
                self.model = sherpa.OfflineRecognizer.from_paraformer(paraformer=str(model), **options)

    def transcribe_samples(self, samples, sample_rate=16000):
        if sample_rate != 16000:
            raise ValueError("Expected 16 kHz")
        samples = np.asarray(samples)
        if samples.ndim != 1 or not np.issubdtype(samples.dtype, np.floating):
            raise ValueError("Expected mono floating-point samples")
        samples = np.ascontiguousarray(samples, dtype=np.float32)
        if not samples.size or not np.isfinite(samples).all():
            raise ValueError("Samples are empty or not finite")
        if self.backend.startswith("fw-"):
            segments, _ = self.model.transcribe(
                samples, language="zh", task="transcribe", beam_size=self.beam, temperature=0.0,
                condition_on_previous_text=False, vad_filter=False, without_timestamps=True)
            return "".join(segment.text for segment in segments).strip()
        stream = self.model.create_stream()
        stream.accept_waveform(sample_rate, samples)
        self.model.decode_stream(stream)
        return stream.result.text.strip()

    def transcribe(self, wav_path):
        return self.transcribe_samples(read_wav(wav_path))

    __call__ = transcribe
