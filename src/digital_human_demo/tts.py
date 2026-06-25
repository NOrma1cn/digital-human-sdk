from __future__ import annotations

import struct
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator

import requests

from .config import DemoConfig
from .tts_text import normalize_tts_text


THIN_STREAM_BACKENDS = {"thin", "thin_stream", "thin-stream"}
WAV_HEADER_SIZE = 44
CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

# Shared HTTP session for connection reuse (avoids TCP handshake per TTS call)
_session: requests.Session | None = None


def _get_session() -> requests.Session:
    global _session
    if _session is None:
        _session = requests.Session()
    return _session


def is_thin_stream_backend(config: DemoConfig) -> bool:
    backend = str(config.tts_stream_backend or "").strip().lower()
    return backend in THIN_STREAM_BACKENDS or config.tts_server_url.rstrip("/").endswith(":9881")


def ensure_tts_voice(config: DemoConfig, timeout_s: float = 15.0) -> None:
    if is_thin_stream_backend(config):
        return

    base = config.tts_server_url.rstrip("/")
    session = _get_session()
    session.get(
        f"{base}/set_gpt_weights",
        params={"weights_path": str(config.tts_gpt_weights_path)},
        timeout=timeout_s,
    ).raise_for_status()
    session.get(
        f"{base}/set_sovits_weights",
        params={"weights_path": str(config.tts_sovits_weights_path)},
        timeout=timeout_s,
    ).raise_for_status()


def _official_tts_payload(text: str, config: DemoConfig, *, streaming_mode: bool) -> dict[str, Any]:
    return {
        "text": text,
        "text_lang": "zh",
        "ref_audio_path": str(config.tts_ref_audio_path),
        "prompt_lang": "zh",
        "prompt_text": config.tts_ref_text,
        "text_split_method": "cut5",
        "top_k": 15,
        "top_p": 0.6,
        "temperature": 0.6,
        "media_type": "wav",
        "streaming_mode": streaming_mode,
    }


def _stream_response(response: requests.Response) -> Iterator[bytes]:
    try:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=None):
            if chunk:
                yield chunk
    finally:
        response.close()


def stream_synthesized_text(text: str, config: DemoConfig, timeout_s: float = 120.0) -> Iterator[bytes]:
    base = config.tts_server_url.rstrip("/")
    normalized = normalize_tts_text(text)

    if is_thin_stream_backend(config):
        response = _get_session().post(
            f"{base}/stream",
            json={
                "text": normalized,
                "mode": config.tts_stream_mode,
                "seed": config.tts_stream_seed,
            },
            timeout=timeout_s,
            stream=True,
        )
        yield from _stream_response(response)
        return

    ensure_tts_voice(config)
    response = _get_session().post(
        f"{base}/tts",
        json=_official_tts_payload(normalized, config, streaming_mode=True),
        timeout=timeout_s,
        stream=True,
    )
    yield from _stream_response(response)


def _finalize_wav_header(audio: bytes) -> bytes:
    if len(audio) < 44 or not audio.startswith(b"RIFF") or audio[8:12] != b"WAVE":
        return audio

    fixed = bytearray(audio)
    data_size = len(fixed) - 44
    fixed[4:8] = struct.pack("<I", 36 + data_size)
    fixed[40:44] = struct.pack("<I", data_size)
    return bytes(fixed)


def wav_duration_s(audio: bytes) -> float | None:
    if len(audio) < WAV_HEADER_SIZE or not audio.startswith(b"RIFF") or audio[8:12] != b"WAVE":
        return None
    channels = struct.unpack("<H", audio[22:24])[0]
    sample_rate = struct.unpack("<I", audio[24:28])[0]
    bits_per_sample = struct.unpack("<H", audio[34:36])[0]
    if channels <= 0 or sample_rate <= 0 or bits_per_sample <= 0:
        return None
    data_index = audio.find(b"data", 12)
    if data_index < 0 or data_index + 8 > len(audio):
        return None
    data_size = len(audio) - (data_index + 8)
    byte_rate = sample_rate * channels * bits_per_sample / 8
    if byte_rate <= 0:
        return None
    return data_size / byte_rate


def expected_tts_duration_limit_s(text: str, config: DemoConfig) -> float:
    normalized = normalize_tts_text(text)
    char_count = len(CHINESE_CHAR_RE.findall(normalized))
    if char_count == 0:
        char_count = len(normalized)
    return config.tts_max_duration_padding_s + char_count * config.tts_max_duration_ratio


def is_abnormally_long_tts(text: str, audio: bytes, config: DemoConfig) -> bool:
    duration = wav_duration_s(audio)
    if duration is None:
        return False
    return duration > expected_tts_duration_limit_s(text, config)


def synthesize_text(text: str, config: DemoConfig, timeout_s: float = 60.0) -> bytes:
    if is_thin_stream_backend(config):
        seeds = (config.tts_stream_seed, *config.tts_stream_retry_seeds)
        last_audio = b""
        for index, seed in enumerate(seeds):
            attempt_config = replace(config, tts_stream_seed=seed, tts_stream_retry_seeds=())
            audio = _finalize_wav_header(b"".join(stream_synthesized_text(text, attempt_config, timeout_s=timeout_s)))
            last_audio = audio
            if index == len(seeds) - 1 or not is_abnormally_long_tts(text, audio, config):
                return audio
        return last_audio

    base = config.tts_server_url.rstrip("/")
    normalized = normalize_tts_text(text)
    ensure_tts_voice(config)
    response = _get_session().post(
        f"{base}/tts",
        json=_official_tts_payload(normalized, config, streaming_mode=False),
        timeout=timeout_s,
    )
    response.raise_for_status()
    return response.content


def save_synthesized_text(text: str, config: DemoConfig, out_path: Path) -> dict[str, Any]:
    audio = synthesize_text(text, config)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(audio)
    return {"ok": True, "path": str(out_path)}
