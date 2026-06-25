from __future__ import annotations


TTS_UNSUPPORTED_PUNCTUATION = str.maketrans("", "", "()（）")


def normalize_tts_text(text: str) -> str:
    return str(text or "").translate(TTS_UNSUPPORTED_PUNCTUATION).strip()
