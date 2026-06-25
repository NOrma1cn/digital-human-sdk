from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
TTS_ASSET_ROOT = PACKAGE_ROOT / "assets" / "tts"

DEFAULT_TTS_REF_AUDIO_PATH = TTS_ASSET_ROOT / "hutao_v4_default_reference.wav"
DEFAULT_TTS_REF_TEXT = "嘿嘿，毕竟找活人不是我擅长的事嘛，如果让我找的是边界另一边的人"
