import struct
import sys
import unittest
import asyncio
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digital_human_demo import DemoConfig
from digital_human_demo import tts_streaming_server
from digital_human_demo.tts_streaming_server import request_for
from digital_human_demo.tts import stream_synthesized_text
from digital_human_demo.tts import synthesize_text
from digital_human_demo.tts import wav_duration_s


class FakeResponse:
    def __init__(self, body=b"", chunks=None, status_code=200):
        self.content = body
        self._chunks = chunks if chunks is not None else [body]
        self.status_code = status_code
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=None):
        for chunk in self._chunks:
            yield chunk

    def close(self):
        self.closed = True


class FakeStreamingPipeline:
    def __init__(self):
        self.calls = []

    def run(self, payload):
        self.calls.append(payload)
        yield 32000, []
        yield 32000, [0.25, -0.25]


class FakeHttpSession:
    def __init__(self, *, get=None, post=None):
        self._get = get
        self._post = post

    def get(self, url, **kwargs):
        if self._get is None:
            raise AssertionError("unexpected GET")
        return self._get(url, **kwargs)

    def post(self, url, **kwargs):
        if self._post is None:
            raise AssertionError("unexpected POST")
        return self._post(url, **kwargs)


async def collect_streaming_response(response):
    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)
    return chunks


def wav_header(sample_rate=32000, data_size=0x7FFFFFFF):
    byte_rate = sample_rate * 2
    return (
        b"RIFF"
        + struct.pack("<I", 36 + data_size)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, byte_rate, 2, 16)
        + b"data"
        + struct.pack("<I", data_size)
    )


def wav_audio(duration_s, sample_rate=32000):
    pcm = b"\x00\x00" * int(sample_rate * duration_s)
    return wav_header(sample_rate=sample_rate, data_size=len(pcm)) + pcm


class TtsTest(unittest.TestCase):
    def test_default_tts_config_uses_thin_stream_mode_three_with_stable_seed(self):
        config = DemoConfig(dashscope_api_key="demo-key")

        self.assertEqual(config.tts_server_url, "http://127.0.0.1:9881")
        self.assertEqual(config.tts_stream_backend, "thin")
        self.assertEqual(config.tts_stream_mode, 3)
        self.assertEqual(config.tts_stream_seed, 8110)

    def test_sdk_thin_worker_mode_three_request_uses_fixed_length_chunks(self):
        config = DemoConfig(dashscope_api_key="demo-key")

        payload = request_for("游客中心（旁边）可以休息", config, mode=3, seed=8110)

        self.assertEqual(payload["text"], "游客中心旁边可以休息")
        self.assertTrue(payload["streaming_mode"])
        self.assertTrue(payload["fixed_length_chunk"])
        self.assertEqual(payload["min_chunk_length"], 10)
        self.assertEqual(payload["ref_audio_path"], str(config.tts_ref_audio_path))

    def test_sdk_thin_worker_streams_open_wav_header_before_audio(self):
        pipeline = FakeStreamingPipeline()

        with patch("digital_human_demo.tts_streaming_server.load_pipeline", return_value=pipeline):
            response = tts_streaming_server.stream(
                tts_streaming_server.StreamRequest(text="游客中心（旁边）可以休息", mode=3, seed=8110)
            )

        chunks = asyncio.run(collect_streaming_response(response))

        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]), 44)
        self.assertTrue(chunks[0].startswith(b"RIFF"))
        self.assertEqual(chunks[0][8:12], b"WAVE")
        self.assertEqual(struct.unpack("<I", chunks[0][40:44])[0], 0x7FFFFFFF)
        self.assertEqual(response.headers["Cache-Control"], "no-store, no-transform")
        self.assertEqual(response.headers["X-Accel-Buffering"], "no")
        self.assertEqual(pipeline.calls[0]["text"], "游客中心旁边可以休息")
        self.assertEqual(pipeline.calls[0]["seed"], 8110)

    def test_thin_stream_posts_to_stream_endpoint(self):
        calls = []

        def fake_post(url, **kwargs):
            calls.append((url, kwargs))
            return FakeResponse(chunks=[b"RIFF", b"audio"])

        config = DemoConfig(dashscope_api_key="demo-key")
        with patch("digital_human_demo.tts._get_session", return_value=FakeHttpSession(post=fake_post)):
            chunks = list(stream_synthesized_text("游客中心（旁边）可以休息", config))

        self.assertEqual(chunks, [b"RIFF", b"audio"])
        self.assertEqual(calls[0][0], "http://127.0.0.1:9881/stream")
        self.assertEqual(calls[0][1]["json"]["text"], "游客中心旁边可以休息")
        self.assertEqual(calls[0][1]["json"]["mode"], 3)
        self.assertEqual(calls[0][1]["json"]["seed"], 8110)
        self.assertTrue(calls[0][1]["stream"])

    def test_thin_synthesize_text_fixes_streaming_wav_header(self):
        pcm = b"\x01\x02\x03\x04"

        def fake_post(_url, **_kwargs):
            return FakeResponse(chunks=[wav_header(), pcm])

        config = DemoConfig(dashscope_api_key="demo-key")
        with patch("digital_human_demo.tts._get_session", return_value=FakeHttpSession(post=fake_post)):
            audio = synthesize_text("你好", config)

        self.assertEqual(audio[44:], pcm)
        self.assertEqual(struct.unpack("<I", audio[4:8])[0], 36 + len(pcm))
        self.assertEqual(struct.unpack("<I", audio[40:44])[0], len(pcm))

    def test_thin_synthesize_retries_abnormally_long_short_reply_with_next_seed(self):
        calls = []
        long_audio = wav_audio(30.0)
        normal_audio = wav_audio(3.0)

        def fake_post(_url, **kwargs):
            calls.append(kwargs["json"])
            body = long_audio if len(calls) == 1 else normal_audio
            return FakeResponse(chunks=[body])

        config = DemoConfig(
            dashscope_api_key="demo-key",
            tts_stream_seed=8108,
            tts_stream_retry_seeds=(8110,),
        )
        with patch("digital_human_demo.tts._get_session", return_value=FakeHttpSession(post=fake_post)):
            audio = synthesize_text("好的，儿童票是吧，我记下了。", config)

        self.assertEqual([call["seed"] for call in calls], [8108, 8110])
        self.assertAlmostEqual(wav_duration_s(audio), 3.0, places=3)

    def test_official_synthesize_path_still_sets_voice_weights(self):
        get_calls = []
        post_calls = []

        def fake_get(url, **kwargs):
            get_calls.append((url, kwargs))
            return FakeResponse()

        def fake_post(url, **kwargs):
            post_calls.append((url, kwargs))
            return FakeResponse(body=b"official wav")

        config = DemoConfig(
            dashscope_api_key="demo-key",
            tts_server_url="http://127.0.0.1:9880",
            tts_stream_backend="official",
        )
        with patch("digital_human_demo.tts._get_session", return_value=FakeHttpSession(get=fake_get, post=fake_post)):
            audio = synthesize_text("你好", config)

        self.assertEqual(audio, b"official wav")
        self.assertEqual(len(get_calls), 2)
        self.assertEqual(post_calls[0][0], "http://127.0.0.1:9880/tts")
        self.assertFalse(post_calls[0][1]["json"]["streaming_mode"])


if __name__ == "__main__":
    unittest.main()
