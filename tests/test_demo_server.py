import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digital_human_demo import demo_server


class DemoServerTest(unittest.TestCase):
    def setUp(self):
        demo_server.SESSIONS.clear()

    def test_index_contains_three_audio_auto_test_button(self):
        client = TestClient(demo_server.app)

        response = client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("自动跑三段音频", response.text)
        self.assertIn("/api/test-scenarios", response.text)
        self.assertIn("/chat/audio", response.text)
        self.assertIn("自动测试失败", response.text)
        self.assertIn("前台即时回复", response.text)
        self.assertIn("回复", response.text)
        self.assertIn("blobToPcmChunks", response.text)
        self.assertIn("sendBlobOverWebSocket", response.text)
        self.assertIn("Promise.all([playbackDone, sendBlobOverWebSocket", response.text)
        self.assertIn("worker_tool_call", response.text)

    def test_index_contains_microphone_websocket_test_bench(self):
        client = TestClient(demo_server.app)

        response = client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("麦克风流式测试", response.text)
        self.assertIn("new WebSocket", response.text)
        self.assertIn("/chat/ws", response.text)
        self.assertIn("audio_chunk", response.text)
        self.assertIn("audio_commit", response.text)
        self.assertIn("encodePcm16Base64", response.text)
        self.assertIn("16000", response.text)

    def test_test_scenarios_exposes_three_audio_turns(self):
        client = TestClient(demo_server.app)

        response = client.get("/api/test-scenarios")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["scenario"]["id"], "ticket_child")
        self.assertEqual([turn["label"] for turn in payload["scenario"]["turns"]], ["你好你好", "我想问一下门票价格是多少", "重点是儿童票"])
        self.assertTrue(payload["scenario"]["turns"][0]["audio_url"].endswith("你好你好.m4a"))

    def test_chat_audio_reuses_session_id_across_turns(self):
        client = TestClient(demo_server.app)

        class FakeReply:
            def __init__(self, reply, transcript, front_reply):
                self.reply = reply
                self._transcript = transcript
                self._front_reply = front_reply
                self._tool_results = [{"name": "query_scenic_info", "arguments": {"kind": "ticket"}, "result": {"ok": True}}]
                self._deepseek_result = {
                    "report_type": "final",
                    "merged_request": "门票价格",
                    "worker_brief": "门票价格已查询。",
                }

        class FakeSession:
            created = 0

            def __init__(self, _config):
                FakeSession.created += 1
                self.calls = 0

            def respond_to_audio_file(self, _path):
                self.calls += 1
                return FakeReply(f"reply-{self.calls}", f"transcript-{self.calls}", f"front-{self.calls}")

        with patch.object(demo_server, "DigitalHumanSession", FakeSession):
            first = client.post(
                "/chat/audio",
                data={"api_key": "demo-key", "session_id": "formal-compare"},
                files={"audio": ("first.wav", b"one", "audio/wav")},
            )
            second = client.post(
                "/chat/audio",
                data={"api_key": "demo-key", "session_id": "formal-compare"},
                files={"audio": ("second.wav", b"two", "audio/wav")},
            )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(FakeSession.created, 1)
        self.assertEqual(first.json()["reply"], "reply-1")
        self.assertNotIn("front_reply", first.json())
        self.assertEqual(first.json()["tool_results"][0]["name"], "query_scenic_info")
        self.assertEqual(first.json()["deepseek_result"]["report_type"], "final")
        self.assertEqual(second.json()["reply"], "reply-2")
        self.assertNotIn("front_reply", second.json())
        self.assertEqual(second.json()["session_id"], "formal-compare")
        self.assertEqual(second.json()["transcript"], "transcript-2")

    def test_chat_audio_converts_m4a_upload_before_session(self):
        client = TestClient(demo_server.app)
        converted_inputs = []
        session_inputs = []

        class FakeReply:
            reply = "reply"
            _transcript = "transcript"
            _front_reply = "front-reply"
            _tool_results = [{"name": "query_scenic_info", "arguments": {"kind": "ticket"}, "result": {"ok": True}}]
            _deepseek_result = {"report_type": "final", "worker_brief": "查到了。"}

        class FakeSession:
            def __init__(self, _config):
                pass

            def respond_to_audio_file(self, path):
                session_inputs.append(Path(path))
                return FakeReply()

        def fake_convert(path):
            converted_inputs.append(Path(path))
            return str(Path(path).with_suffix(".wav"))

        with (
            patch.object(demo_server, "DigitalHumanSession", FakeSession),
            patch.object(demo_server, "_convert_audio_to_omni_wav", fake_convert),
        ):
            response = client.post(
                "/chat/audio",
                data={"api_key": "demo-key", "session_id": "formal-compare"},
                files={"audio": ("first.m4a", b"one", "audio/mp4")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["reply"], "reply")
        self.assertNotIn("front_reply", response.json())
        self.assertEqual(response.json()["tool_results"][0]["arguments"]["kind"], "ticket")
        self.assertEqual(response.json()["deepseek_result"]["worker_brief"], "查到了。")
        self.assertEqual(converted_inputs[0].suffix, ".m4a")
        self.assertEqual(session_inputs[0].suffix, ".wav")

    def test_chat_websocket_streams_audio_chunks_and_commits_turn(self):
        client = TestClient(demo_server.app)

        class FakeReply:
            reply = "你好呀，今天想玩点什么？"
            _transcript = "你好你好"
            _front_reply = "我帮你看一下。"
            _tool_results = [{"name": "query_scenic_info", "arguments": {"kind": "ticket"}, "result": {"ok": True}}]
            _deepseek_result = {"report_type": "final", "worker_brief": "查到了。"}

        class FakeSession:
            created = 0

            def __init__(self, _config):
                FakeSession.created += 1
                self.chunks = []
                self.finished_turns = []

            def append_audio_chunk(self, chunk):
                self.chunks.append(chunk)

            def begin_streamed_audio(self):
                return {
                    "transcript": "你好你好",
                    "reply": "我帮你看一下。",
                    "needs_worker": True,
                    "front": {"front_reply": "我帮你看一下。"},
                }

            def finish_front_turn(self, turn, event_sink=None):
                self.finished_turns.append(turn)
                if event_sink:
                    event_sink(
                        {
                            "type": "worker_tool_call",
                            "name": "query_scenic_info",
                            "arguments": {"kind": "ticket", "query": "游客问门票"},
                        }
                    )
                return FakeReply()

        with patch.object(demo_server, "DigitalHumanSession", FakeSession):
            with client.websocket_connect("/chat/ws?api_key=demo-key&session_id=stream-demo") as ws:
                ready = ws.receive_json()
                self.assertEqual(ready["type"], "ready")
                self.assertEqual(ready["session_id"], "stream-demo")

                ws.send_json({"type": "audio_chunk", "chunk": "chunk-a"})
                self.assertEqual(ws.receive_json()["type"], "audio_chunk_ack")
                ws.send_json({"type": "audio_chunk", "chunk": "chunk-b"})
                self.assertEqual(ws.receive_json()["type"], "audio_chunk_ack")
                ws.send_json({"type": "audio_commit"})
                transcript = ws.receive_json()
                front_reply = ws.receive_json()
                worker_tool_call = ws.receive_json()
                reply = ws.receive_json()

        self.assertEqual(FakeSession.created, 1)
        self.assertEqual(transcript["type"], "transcript")
        self.assertEqual(transcript["transcript"], "你好你好")
        self.assertEqual(front_reply["type"], "front_reply")
        self.assertEqual(front_reply["reply"], "我帮你看一下。")
        self.assertEqual(worker_tool_call["type"], "worker_tool_call")
        self.assertEqual(worker_tool_call["name"], "query_scenic_info")
        self.assertEqual(worker_tool_call["arguments"]["kind"], "ticket")
        self.assertNotIn("result", worker_tool_call)
        self.assertEqual(reply["type"], "reply")
        self.assertEqual(reply["session_id"], "stream-demo")
        self.assertEqual(reply["transcript"], "你好你好")
        self.assertNotIn("front_reply", reply)
        self.assertEqual(reply["reply"], "你好呀，今天想玩点什么？")
        self.assertEqual(reply["tool_results"][0]["name"], "query_scenic_info")
        self.assertEqual(reply["deepseek_result"]["report_type"], "final")
        self.assertEqual(demo_server.SESSIONS["stream-demo"].chunks, ["chunk-a", "chunk-b"])
        self.assertEqual(len(demo_server.SESSIONS["stream-demo"].finished_turns), 1)


if __name__ == "__main__":
    unittest.main()
