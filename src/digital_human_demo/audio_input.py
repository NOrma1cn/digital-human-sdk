from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import soundfile as sf


TARGET_SAMPLE_RATE = 16000
CHUNK_MS = 100


def _encode_audio_chunk(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def load_audio_as_pcm16(path: str | Path, target_sr: int = TARGET_SAMPLE_RATE) -> bytes:
    audio, sr = sf.read(str(path), always_2d=True)
    mono = audio.mean(axis=1).astype(np.float32)
    if sr != target_sr:
        source_x = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
        target_len = max(1, int(round(len(mono) * target_sr / sr)))
        target_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        mono = np.interp(target_x, source_x, mono).astype(np.float32)
    mono = np.clip(mono, -1.0, 1.0)
    return (mono * 32767.0).astype("<i2").tobytes()


def audio_file_to_omni_chunks(path: str | Path, *, chunk_ms: int = CHUNK_MS) -> list[str]:
    pcm = load_audio_as_pcm16(path)
    chunk_bytes = int(TARGET_SAMPLE_RATE * chunk_ms / 1000) * 2
    chunks = []
    for offset in range(0, len(pcm), chunk_bytes):
        chunk = pcm[offset : offset + chunk_bytes]
        if len(chunk) < chunk_bytes:
            chunk += b"\x00" * (chunk_bytes - len(chunk))
        chunks.append(_encode_audio_chunk(chunk))
    return chunks
