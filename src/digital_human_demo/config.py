from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .tts_reference import DEFAULT_TTS_REF_AUDIO_PATH, DEFAULT_TTS_REF_TEXT


PACKAGE_ROOT = Path(__file__).resolve().parent
ASSET_ROOT = PACKAGE_ROOT / "assets"
TTS_ASSET_ROOT = ASSET_ROOT / "tts"


@dataclass(slots=True)
class DemoConfig:
    dashscope_api_key: str
    scenic_guide_base_url: str = "http://127.0.0.1:8000"
    deepseek_model: str = "deepseek-v4-flash"
    omni_realtime_model: str = "qwen3.5-omni-flash-realtime"
    omni_front_voice: str = "Serena"
    prompt_path: Path = ASSET_ROOT / "prompt.txt"
    front_system_path: Path = ASSET_ROOT / "front_system.md"
    worker_system_path: Path = ASSET_ROOT / "worker_system.md"
    capability_manifest_path: Path = ASSET_ROOT / "capability_manifest.json"
    enable_web_search_tool: bool = False
    max_worker_delivery_turns: int = 4
    tts_server_url: str = "http://127.0.0.1:9881"
    tts_stream_backend: str = "thin"
    tts_stream_mode: int = 3
    tts_stream_seed: int = 8110
    tts_stream_retry_seeds: tuple[int, ...] = (8111, 8112)
    tts_max_duration_padding_s: float = 3.0
    tts_max_duration_ratio: float = 0.55
    tts_ref_audio_path: Path = DEFAULT_TTS_REF_AUDIO_PATH
    tts_ref_text: str = DEFAULT_TTS_REF_TEXT
    tts_gpt_weights_path: Path = Path(r"C:\Users\27719\Desktop\repo\digital-human-architecture\prototypes\gpt-sovits-tts\GPT_SoVITS\GPT_weights_v2ProPlus\hutao_16L_ce-final.ckpt")
    tts_sovits_weights_path: Path = TTS_ASSET_ROOT / "hutao_zh_v2ProPlus_abc_e10_s1290.pth"

    def read_prompt(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8").strip()
