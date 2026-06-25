import threading
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digital_human_demo import DemoConfig, DigitalHumanSession
from digital_human_demo.front_worker import OmniFrontRealtimeSession, get_capability_manifest, get_front_system, get_worker_system
from digital_human_demo.tts_reference import DEFAULT_TTS_REF_TEXT
from digital_human_demo.tts_text import normalize_tts_text


def front_decision(*, reply, needs_worker=False, worker_text="", action=None, transcript=""):
    action = action or ("send_worker" if needs_worker else "chat")
    return {
        "front_reply": reply,
        "action": action,
        "worker_text": worker_text,
        "relation": "new" if needs_worker else "",
        "needs_worker": needs_worker,
        "reason": "test",
        "transcript": transcript,
        "raw": "",
    }


class FakeFrontSession:
    def __init__(self, *_args, text_results=None, audio_results=None, **_kwargs):
        self.text_results = list(text_results or [])
        self.audio_results = list(audio_results or [])
        self.text_calls = []
        self.audio_calls = []
        self.streamed_chunks = []
        self.closed = False

    def decide_text(self, user_text, state_summary, *, front_memory=None, worker_result=None, timeout_s=45.0):
        self.text_calls.append(
            {
                "user_text": user_text,
                "state_summary": state_summary,
                "front_memory": front_memory,
                "worker_result": worker_result,
                "timeout_s": timeout_s,
            }
        )
        if not self.text_results:
            raise AssertionError("unexpected decide_text call")
        return dict(self.text_results.pop(0))

    def decide_audio(self, audio_chunks, state_summary, *, front_memory=None, timeout_s=45.0):
        self.audio_calls.append(
            {
                "audio_chunks": audio_chunks,
                "state_summary": state_summary,
                "front_memory": front_memory,
                "timeout_s": timeout_s,
            }
        )
        if not self.audio_results:
            raise AssertionError("unexpected decide_audio call")
        return dict(self.audio_results.pop(0))

    def stream_audio_chunk(self, chunk):
        self.streamed_chunks.append(chunk)

    def decide_streamed_audio(self, state_summary, *, front_memory=None, timeout_s=45.0):
        return self.decide_audio(
            list(self.streamed_chunks),
            state_summary,
            front_memory=front_memory,
            timeout_s=timeout_s,
        )

    def deliver_result(self, worker_result, state_summary, front_memory=None, *, timeout_s=45.0):
        return self.decide_text(
            "",
            state_summary,
            front_memory=front_memory,
            worker_result=worker_result,
            timeout_s=timeout_s,
        )

    def close(self):
        self.closed = True


class FakeWaiter:
    def __init__(self, *, ready=True, on_wait=None, set_after_timeout=None):
        self.ready = ready
        self.on_wait = on_wait
        self.set_after_timeout = set_after_timeout
        self.timeouts = []

    def clear(self):
        self.ready = False

    def set(self):
        self.ready = True

    def is_set(self):
        return self.ready

    def wait(self, timeout=None):
        self.timeouts.append(timeout)
        if self.on_wait:
            self.on_wait(timeout)
        if self.set_after_timeout is not None and timeout is not None and timeout >= self.set_after_timeout:
            self.ready = True
        return self.ready


class FakeRealtimeCallback:
    def __init__(self):
        self.done = FakeWaiter(ready=True)
        self.transcript_done = FakeWaiter(ready=False, set_after_timeout=5.0)
        self.session_updated = FakeWaiter(ready=True)
        self.transcript = ""
        self.response_text = "chat|听到了。||test"
        self.errors = []

    def begin_response(self):
        self.done.ready = True
        self.transcript_done.ready = False
        self.transcript = ""


class FakeRealtimeConversation:
    def __init__(self):
        self.appended = []
        self.commits = 0
        self.responses = []

    def append_audio(self, chunk):
        self.appended.append(chunk)

    def commit(self):
        self.commits += 1

    def create_response(self, **kwargs):
        self.responses.append(kwargs)


class SessionTest(unittest.TestCase):
    def test_front_and_worker_prompts_are_current_chain_contracts(self):
        front_prompt = get_front_system()
        worker_prompt = get_worker_system()

        self.assertIn("前台数字向导", front_prompt)
        self.assertIn("action|front_reply|worker_text|reason", front_prompt)
        self.assertIn("持续线程", worker_prompt)
        self.assertIn("query_scenic_info", worker_prompt)

    def test_default_prompt_asset_paths_load_prototype_prompts(self):
        config = DemoConfig(dashscope_api_key="demo-key")

        self.assertTrue(config.front_system_path.exists())
        self.assertTrue(config.worker_system_path.exists())
        self.assertTrue(config.capability_manifest_path.exists())

        front_prompt = get_front_system(config.front_system_path)
        worker_prompt = get_worker_system(config.worker_system_path)
        manifest = get_capability_manifest(config.capability_manifest_path)

        self.assertIn("典型情景示范", front_prompt)
        self.assertIn("游客补充了地点，主动将话题拉回业务主线继续确认反馈", front_prompt)
        self.assertIn("并行调用优先", worker_prompt)
        self.assertIn("严禁单独输出 `process`", worker_prompt)
        self.assertIn("查询景区公开信息、票价参考", manifest["can_do"][0])

    def test_default_models_match_current_omni_deepseek_chain(self):
        config = DemoConfig(dashscope_api_key="demo-key")

        self.assertEqual(config.omni_realtime_model, "qwen3.5-omni-flash-realtime")
        self.assertEqual(config.deepseek_model, "deepseek-v4-flash")

    def test_tts_reference_text_avoids_parentheses(self):
        config = DemoConfig(dashscope_api_key="demo-key")

        self.assertEqual(config.tts_ref_text, DEFAULT_TTS_REF_TEXT)
        self.assertNotIn("(", config.tts_ref_text)
        self.assertNotIn(")", config.tts_ref_text)
        self.assertNotIn("（", config.tts_ref_text)
        self.assertNotIn("）", config.tts_ref_text)

    def test_tts_text_normalization_removes_parentheses_only(self):
        self.assertEqual(
            normalize_tts_text("游客中心（湖畔广场旁）可以休息(有空调)。"),
            "游客中心湖畔广场旁可以休息有空调。",
        )

    def test_text_chat_can_finish_in_omni_front_without_deepseek(self):
        fake_front = FakeFrontSession(
            text_results=[
                front_decision(reply="你好呀，有什么想问的？"),
            ]
        )
        config = DemoConfig(dashscope_api_key="demo-key")
        session = DigitalHumanSession(config, front_session=fake_front)

        with patch("digital_human_demo.front_worker.chat_completion") as mocked_chat:
            reply = session._ask_text("你好")

        mocked_chat.assert_not_called()
        self.assertEqual(reply.reply, "你好呀，有什么想问的？")
        self.assertEqual(reply._front_reply, "")
        self.assertEqual(len(session.history), 1)
        self.assertEqual(fake_front.text_calls[0]["user_text"], "你好")

    def test_text_business_turn_runs_deepseek_worker_then_omni_delivery(self):
        fake_front = FakeFrontSession(
            text_results=[
                front_decision(reply="我帮你查一下。", needs_worker=True, worker_text="游客问门票价格"),
                front_decision(reply="查到了，成人票参考价二百一十元。"),
            ]
        )
        chat_outputs = [
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_ticket",
                        "type": "function",
                        "function": {
                            "name": "query_scenic_info",
                            "arguments": '{"kind":"ticket","query":"游客问门票价格"}',
                        },
                    }
                ],
            },
            {
                "content": (
                    '{"report_type":"final","merged_request":"游客问门票价格",'
                    '"worker_note":"成人票参考价二百一十元。",'
                    '"worker_brief":"成人票参考价二百一十元。",'
                    '"facts":["成人票参考价二百一十元"],"uncertainty":[],'
                    '"missing_info":[],"recommended_next_action":"answer"}'
                )
            },
        ]
        tool_calls = []

        def fake_tool(name, arguments):
            tool_calls.append((name, arguments))
            return {"kind": "ticket", "facts": ["成人票参考价二百一十元"]}

        session = DigitalHumanSession(DemoConfig(dashscope_api_key="demo-key"), front_session=fake_front)
        with (
            patch("digital_human_demo.front_worker.chat_completion", side_effect=chat_outputs) as mocked_chat,
            patch("digital_human_demo.front_worker.run_registered_tool", side_effect=fake_tool),
        ):
            reply = session._ask_text("门票多少钱")

        self.assertEqual(mocked_chat.call_count, 2)
        self.assertEqual(tool_calls[0][0], "query_scenic_info")
        self.assertEqual(reply.reply, "查到了，成人票参考价二百一十元。")
        self.assertEqual(reply._front_reply, "我帮你查一下。")
        self.assertEqual(reply._tool_results[0]["name"], "query_scenic_info")
        self.assertEqual(fake_front.text_calls[-1]["worker_result"]["facts"], ["成人票参考价二百一十元"])

    def test_audio_file_uses_current_omni_front_chunks_then_worker_chain(self):
        fake_front = FakeFrontSession(
            audio_results=[
                front_decision(
                    reply="两大一小是吧，记下了。",
                    needs_worker=True,
                    worker_text="游客补充两大一小",
                    transcript="两个大人一个小孩",
                )
            ],
            text_results=[
                front_decision(reply="我按两大一小帮你看好了。"),
            ],
        )
        chat_outputs = [
            {
                "content": (
                    '{"report_type":"final","merged_request":"两大一小门票",'
                    '"worker_note":"两大一小门票信息已整理。",'
                    '"worker_brief":"两大一小门票信息已整理。",'
                    '"facts":["两大一小门票信息已整理"],"uncertainty":[],'
                    '"missing_info":[],"recommended_next_action":"answer"}'
                )
            }
        ]

        session = DigitalHumanSession(DemoConfig(dashscope_api_key="demo-key"), front_session=fake_front)
        session._audio_chunk_loader = lambda _path: ["chunk-a", "chunk-b"]
        with patch("digital_human_demo.front_worker.chat_completion", side_effect=chat_outputs):
            result = session.respond_to_audio_file("fake.wav")

        self.assertEqual(fake_front.audio_calls[0]["audio_chunks"], ["chunk-a", "chunk-b"])
        self.assertEqual(result._transcript, "两个大人一个小孩")
        self.assertEqual(result.reply, "我按两大一小帮你看好了。")

    def test_audio_transcript_is_optional_for_worker_chain(self):
        fake_front = FakeFrontSession(
            audio_results=[
                front_decision(
                    reply="我帮你查一下。",
                    needs_worker=True,
                    worker_text="游客问门票价格",
                    transcript="",
                )
            ],
            text_results=[
                front_decision(reply="资料暂时查不到。"),
            ],
        )
        chat_outputs = [
            {
                "content": (
                    '{"report_type":"final","merged_request":"游客问门票价格",'
                    '"worker_note":"资料暂时查不到。",'
                    '"worker_brief":"资料暂时查不到。",'
                    '"facts":[],"uncertainty":["资料暂时查不到"],'
                    '"missing_info":[],"recommended_next_action":"answer"}'
                )
            }
        ]

        session = DigitalHumanSession(DemoConfig(dashscope_api_key="demo-key"), front_session=fake_front)
        session._audio_chunk_loader = lambda _path: ["chunk-a"]
        with patch("digital_human_demo.front_worker.chat_completion", side_effect=chat_outputs) as mocked_chat:
            result = session.respond_to_audio_file("fake.wav")

        self.assertEqual(mocked_chat.call_count, 1)
        self.assertEqual(result._transcript, "")
        self.assertEqual(result.reply, "资料暂时查不到。")
        self.assertIn("游客问门票价格", session._conversation.memory.to_context())

    def test_streaming_audio_chunks_commit_through_current_chain(self):
        fake_front = FakeFrontSession(
            audio_results=[
                front_decision(reply="你好呀，今天想玩点什么？", transcript="你好你好")
            ],
        )
        session = DigitalHumanSession(DemoConfig(dashscope_api_key="demo-key"), front_session=fake_front)

        session.append_audio_chunk("chunk-a")
        session.append_audio_chunk("chunk-b")
        with patch("digital_human_demo.front_worker.chat_completion") as mocked_chat:
            result = session.commit_audio()

        mocked_chat.assert_not_called()
        self.assertEqual(fake_front.streamed_chunks, ["chunk-a", "chunk-b"])
        self.assertEqual(fake_front.audio_calls[0]["audio_chunks"], ["chunk-a", "chunk-b"])
        self.assertEqual(result._transcript, "你好你好")
        self.assertEqual(result.reply, "你好呀，今天想玩点什么？")

    def test_streaming_audio_can_emit_front_reply_before_worker_finishes(self):
        fake_front = FakeFrontSession(
            audio_results=[
                front_decision(
                    reply="我帮你看一下门票价格。",
                    needs_worker=True,
                    worker_text="游客问门票价格",
                    transcript="门票多少钱",
                )
            ],
            text_results=[
                front_decision(reply="成人票参考价二百一十元。"),
            ],
        )
        chat_outputs = [
            {
                "content": (
                    '{"report_type":"final","merged_request":"游客问门票价格",'
                    '"worker_note":"成人票参考价二百一十元。",'
                    '"worker_brief":"成人票参考价二百一十元。",'
                    '"facts":["成人票参考价二百一十元"],"uncertainty":[],'
                    '"missing_info":[],"recommended_next_action":"answer"}'
                )
            }
        ]
        session = DigitalHumanSession(DemoConfig(dashscope_api_key="demo-key"), front_session=fake_front)
        session.append_audio_chunk("chunk-a")

        with patch("digital_human_demo.front_worker.chat_completion") as mocked_chat:
            turn = session.begin_streamed_audio()

        mocked_chat.assert_not_called()
        self.assertEqual(turn["reply"], "我帮你看一下门票价格。")
        self.assertTrue(turn["needs_worker"])
        with patch("digital_human_demo.front_worker.chat_completion", side_effect=chat_outputs) as mocked_chat:
            result = session.finish_front_turn(turn)

        self.assertEqual(mocked_chat.call_count, 1)
        self.assertEqual(result._front_reply, "我帮你看一下门票价格。")
        self.assertEqual(result.reply, "成人票参考价二百一十元。")

    def test_streaming_audio_emits_tool_call_event_before_tool_result(self):
        fake_front = FakeFrontSession(
            audio_results=[
                front_decision(
                    reply="我帮你查一下。",
                    needs_worker=True,
                    worker_text="游客问门票价格",
                    transcript="门票多少钱",
                )
            ],
            text_results=[
                front_decision(reply="成人票参考价二百一十元。"),
            ],
        )
        chat_outputs = [
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_ticket",
                        "type": "function",
                        "function": {
                            "name": "query_scenic_info",
                            "arguments": '{"kind":"ticket","query":"游客问门票价格"}',
                        },
                    }
                ],
            },
            {
                "content": (
                    '{"report_type":"final","merged_request":"游客问门票价格",'
                    '"worker_note":"成人票参考价二百一十元。",'
                    '"worker_brief":"成人票参考价二百一十元。",'
                    '"facts":["成人票参考价二百一十元"],"uncertainty":[],'
                    '"missing_info":[],"recommended_next_action":"answer"}'
                )
            },
        ]
        events = []

        def event_sink(event):
            events.append(dict(event))

        def fake_tool(_name, _arguments):
            self.assertEqual(events[0]["type"], "worker_tool_call")
            self.assertEqual(events[0]["name"], "query_scenic_info")
            self.assertEqual(events[0]["arguments"]["kind"], "ticket")
            self.assertNotIn("result", events[0])
            return {"kind": "ticket", "facts": ["成人票参考价二百一十元"]}

        session = DigitalHumanSession(DemoConfig(dashscope_api_key="demo-key"), front_session=fake_front)
        session.append_audio_chunk("chunk-a")
        turn = session.begin_streamed_audio()
        with (
            patch("digital_human_demo.front_worker.chat_completion", side_effect=chat_outputs),
            patch("digital_human_demo.front_worker.run_registered_tool", side_effect=fake_tool),
        ):
            result = session.finish_front_turn(turn, event_sink=event_sink)

        self.assertEqual(result.reply, "成人票参考价二百一十元。")
        self.assertEqual(len(events), 1)

    def test_omni_file_audio_is_paced_for_realtime_input(self):
        callback = FakeRealtimeCallback()
        conversation = FakeRealtimeConversation()
        front = OmniFrontRealtimeSession(
            "demo-key",
            audio_chunk_interval_s=0.1,
            input_transcript_timeout_s=5.0,
        )
        front.callback = callback
        front.conversation = conversation

        with patch("digital_human_demo.front_worker.time.sleep") as mocked_sleep:
            front.decide_audio(["chunk-a", "chunk-b", "chunk-c"], {}, front_memory="")

        self.assertEqual(conversation.appended, ["chunk-a", "chunk-b", "chunk-c"])
        self.assertEqual([call.args[0] for call in mocked_sleep.call_args_list], [0.1, 0.1])

    def test_omni_audio_waits_for_late_input_transcript(self):
        callback = FakeRealtimeCallback()

        def fill_transcript(timeout):
            if timeout is not None and timeout >= 5.0:
                callback.transcript = "我想问一下门票价格是多少。"

        callback.transcript_done.on_wait = fill_transcript
        conversation = FakeRealtimeConversation()
        front = OmniFrontRealtimeSession(
            "demo-key",
            audio_chunk_interval_s=0.0,
            input_transcript_timeout_s=5.0,
        )
        front.callback = callback
        front.conversation = conversation

        result = front.decide_audio(["chunk-a"], {}, front_memory="")

        self.assertEqual(result["transcript"], "我想问一下门票价格是多少。")
        self.assertEqual(callback.transcript_done.timeouts[-1], 5.0)

    def test_omni_streamed_audio_does_not_wait_for_late_input_transcript(self):
        callback = FakeRealtimeCallback()
        conversation = FakeRealtimeConversation()
        front = OmniFrontRealtimeSession(
            "demo-key",
            audio_chunk_interval_s=0.0,
            input_transcript_timeout_s=5.0,
        )
        front.callback = callback
        front.conversation = conversation

        result = front.decide_streamed_audio({}, front_memory="")

        self.assertEqual(result["front_reply"], "听到了。")
        self.assertEqual(callback.transcript_done.timeouts, [])
        self.assertIn("输出前台决策 JSON", conversation.responses[0]["instructions"])
        self.assertIn("只输出一行紧凑 JSON", conversation.responses[0]["instructions"])

    def test_worker_caps_repeated_identical_tool_calls(self):
        fake_front = FakeFrontSession(
            text_results=[
                front_decision(reply="我帮你查一下。", needs_worker=True, worker_text="游客问门票价格"),
                front_decision(reply="资料暂时查不到。"),
            ]
        )
        repeated_tool = {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_ticket",
                    "type": "function",
                    "function": {
                        "name": "query_scenic_info",
                        "arguments": '{"kind":"ticket","query":"游客问门票价格"}',
                    },
                }
            ],
        }
        final_report = {
            "content": (
                '{"report_type":"final","merged_request":"游客问门票价格",'
                '"worker_note":"资料暂时查不到。","worker_brief":"资料暂时查不到。",'
                '"facts":[],"uncertainty":["资料暂时查不到"],'
                '"missing_info":[],"recommended_next_action":"answer"}'
            )
        }
        tool_calls = []

        def fake_tool(name, arguments):
            tool_calls.append((name, arguments))
            return {"error": "tool_request_failed", "tool_name": name}

        session = DigitalHumanSession(DemoConfig(dashscope_api_key="demo-key"), front_session=fake_front)
        with (
            patch("digital_human_demo.front_worker.chat_completion", side_effect=[repeated_tool, repeated_tool, repeated_tool, final_report]),
            patch("digital_human_demo.front_worker.run_registered_tool", side_effect=fake_tool),
        ):
            reply = session._ask_text("门票多少钱")

        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(reply._tool_results[-1]["result"]["error"], "tool_repeat_budget_exceeded")
        self.assertTrue(reply._tool_results[-1]["skipped"])

    def test_worker_runs_multiple_tool_calls_in_parallel(self):
        fake_front = FakeFrontSession(
            text_results=[
                front_decision(reply="我帮你一起查一下。", needs_worker=True, worker_text="游客问票价和路线"),
                front_decision(reply="票价和路线都查到了。"),
            ]
        )
        chat_outputs = [
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_ticket",
                        "type": "function",
                        "function": {
                            "name": "query_scenic_info",
                            "arguments": '{"kind":"ticket","query":"游客问票价"}',
                        },
                    },
                    {
                        "id": "call_route",
                        "type": "function",
                        "function": {
                            "name": "query_scenic_info",
                            "arguments": '{"kind":"route","query":"游客问路线"}',
                        },
                    },
                ],
            },
            {
                "content": (
                    '{"report_type":"final","merged_request":"游客问票价和路线",'
                    '"worker_note":"票价和路线已查到。","worker_brief":"票价和路线已查到。",'
                    '"facts":["票价已查到","路线已查到"],"uncertainty":[],'
                    '"missing_info":[],"recommended_next_action":"answer"}'
                )
            },
        ]
        barrier = threading.Barrier(2, timeout=1.0)

        def fake_tool(_name, arguments):
            barrier.wait()
            return {"ok": True, "kind": arguments["kind"]}

        session = DigitalHumanSession(DemoConfig(dashscope_api_key="demo-key"), front_session=fake_front)
        with (
            patch("digital_human_demo.front_worker.chat_completion", side_effect=chat_outputs),
            patch("digital_human_demo.front_worker.run_registered_tool", side_effect=fake_tool),
        ):
            reply = session._ask_text("票价和路线")

        self.assertEqual(reply.reply, "票价和路线都查到了。")
        self.assertEqual([item["result"]["ok"] for item in reply._tool_results], [True, True])


if __name__ == "__main__":
    unittest.main()
