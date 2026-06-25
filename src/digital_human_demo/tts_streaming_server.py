from __future__ import annotations

import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .config import DemoConfig
from .tts_text import normalize_tts_text


DEFAULT_INSTALL_ROOT = Path(
    os.environ.get(
        "DIGITAL_HUMAN_GPT_SOVITS_ROOT",
        r"D:\docker-services\gpt-sovits\integrated\GPT-SoVITS-v2pro-20250604-nvidia50",
    )
)
DEFAULT_STREAM_MODE = int(os.environ.get("DIGITAL_HUMAN_TTS_STREAM_MODE", "3"))
DEFAULT_STREAM_SEED = int(os.environ.get("DIGITAL_HUMAN_TTS_STREAM_SEED", "8110"))
DEFAULT_SAMPLE_RATE = int(os.environ.get("DIGITAL_HUMAN_TTS_SAMPLE_RATE", "32000"))

app = FastAPI(title="Digital Human Thin Streaming TTS")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PIPELINE = None


class StreamRequest(BaseModel):
    text: str
    mode: int = DEFAULT_STREAM_MODE
    seed: int = DEFAULT_STREAM_SEED


def make_wav_header(sample_rate: int, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    # Use an open-ended RIFF header so clients can initialize playback before the final size is known.
    byte_rate = sample_rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8
    data_size = 0x7FFFFFFF
    riff_size = 36 + data_size
    return (
        b"RIFF"
        + struct.pack("<I", riff_size)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, byte_rate, block_align, bits_per_sample)
        + b"data"
        + struct.pack("<I", data_size)
    )


def audio_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    audio = np.asarray(audio)
    if audio.dtype == np.int16:
        return audio.tobytes()
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767.0).astype("<i2").tobytes()


def request_for(text: str, config: DemoConfig, *, mode: int, seed: int) -> dict:
    streaming = mode in (2, 3)
    return_fragment = mode == 1
    return {
        "text": normalize_tts_text(text),
        "text_lang": "zh",
        "ref_audio_path": str(config.tts_ref_audio_path),
        "aux_ref_audio_paths": [],
        "prompt_text": config.tts_ref_text,
        "prompt_lang": "zh",
        "top_k": 15,
        "top_p": 0.6,
        "temperature": 0.6,
        "text_split_method": "cut2",
        "batch_size": 1,
        "batch_threshold": 0.75,
        "split_bucket": not (streaming or return_fragment),
        "speed_factor": 1.0,
        "fragment_interval": 0.0,
        "seed": seed,
        "parallel_infer": not streaming,
        "repetition_penalty": 1.35,
        "sample_steps": 32,
        "super_sampling": False,
        "return_fragment": return_fragment,
        "streaming_mode": streaming,
        "fixed_length_chunk": mode == 3,
        "overlap_length": 2,
        "min_chunk_length": 10,
    }


def load_pipeline():
    global PIPELINE
    if PIPELINE is not None:
        return PIPELINE

    install_root = DEFAULT_INSTALL_ROOT
    if not install_root.exists():
        raise FileNotFoundError(
            "GPT-SoVITS install root not found. "
            "Set DIGITAL_HUMAN_GPT_SOVITS_ROOT to the GPT-SoVITS directory."
        )

    for extra in (install_root, install_root / "GPT_SoVITS"):
        if str(extra) not in sys.path:
            sys.path.insert(0, str(extra))
    os.chdir(install_root)

    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

    config = DemoConfig(dashscope_api_key="")
    pipeline_config = {
        "custom": {
            "bert_base_path": str(install_root / "GPT_SoVITS" / "pretrained_models" / "chinese-roberta-wwm-ext-large"),
            "cnhuhbert_base_path": str(install_root / "GPT_SoVITS" / "pretrained_models" / "chinese-hubert-base"),
            "device": os.environ.get("DIGITAL_HUMAN_TTS_DEVICE", "cuda"),
            "is_half": os.environ.get("DIGITAL_HUMAN_TTS_HALF", "1") != "0",
            "t2s_weights_path": str(config.tts_gpt_weights_path),
            "vits_weights_path": str(config.tts_sovits_weights_path),
            "version": "v2ProPlus",
        }
    }
    PIPELINE = TTS(TTS_Config(pipeline_config))
    list(PIPELINE.run(request_for("你好。", config, mode=DEFAULT_STREAM_MODE, seed=DEFAULT_STREAM_SEED)))
    return PIPELINE


@app.get("/health")
def health():
    return {
        "status": "ok",
        "server": "digital_human_thin_streaming_tts",
        "loaded": PIPELINE is not None,
        "streaming": True,
        "stream_api": "thin",
        "default_mode": DEFAULT_STREAM_MODE,
    }


@app.post("/stream")
def stream(payload: StreamRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    config = DemoConfig(dashscope_api_key="")
    pipeline = load_pipeline()
    started = time.perf_counter()

    def generate() -> Iterator[bytes]:
        yield make_wav_header(DEFAULT_SAMPLE_RATE)
        chunk_count = 0
        for sample_rate, audio_chunk in pipeline.run(
            request_for(text, config, mode=payload.mode, seed=payload.seed)
        ):
            chunk_count += 1
            data = audio_to_pcm16_bytes(audio_chunk)
            if not data:
                continue
            print(
                json.dumps(
                    {
                        "event": "thin_tts_chunk",
                        "chunk": chunk_count,
                        "elapsed_s": round(time.perf_counter() - started, 3),
                        "bytes": len(data),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            yield data

    return StreamingResponse(
        generate(),
        media_type="audio/wav",
        headers={
            "Cache-Control": "no-store, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


def main() -> None:
    import uvicorn

    host = os.environ.get("DIGITAL_HUMAN_TTS_HOST", "127.0.0.1")
    port = int(os.environ.get("DIGITAL_HUMAN_TTS_PORT", "9881"))
    print(json.dumps({"event": "thin_tts_loading"}, ensure_ascii=False), flush=True)
    load_pipeline()
    print(json.dumps({"event": "thin_tts_ready", "host": host, "port": port}, ensure_ascii=False), flush=True)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
