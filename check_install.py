from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digital_human_demo import DemoConfig, DigitalHumanSession
from digital_human_demo.config import TTS_ASSET_ROOT


def main() -> int:
    config = DemoConfig(dashscope_api_key="local-key-placeholder")
    session = DigitalHumanSession(config)
    required_assets = [
        config.prompt_path,
        config.tts_ref_audio_path,
        config.tts_gpt_weights_path,
        config.tts_sovits_weights_path,
    ]
    missing = [str(path) for path in required_assets if not Path(path).exists()]
    if missing:
        print("missing assets:")
        for path in missing:
            print(f"- {path}")
        return 1
    print("digital_human_demo import ok")
    print(f"session: {type(session).__name__}")
    print(f"tts assets: {TTS_ASSET_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
