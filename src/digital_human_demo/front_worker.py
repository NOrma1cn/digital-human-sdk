from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
from dashscope.audio.qwen_omni import AudioFormat, MultiModality, OmniRealtimeCallback, OmniRealtimeConversation

from ._internal.tool_registry import get_backend_tools, run_registered_tool


API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-flash"
DEFAULT_OMNI_FRONT_MODEL = "qwen3.5-omni-flash-realtime"
DEFAULT_OMNI_FRONT_VOICE = "Serena"


DEFAULT_CAPABILITY_MANIFEST = {
    "can_do": [
        "查询景区公开信息、票价参考、设施位置、路线、餐饮、活动说明",
        "记录游客反馈，例如垃圾桶少、排队久、设施损坏",
        "请求工作人员协助，例如受伤、走失、危险情况",
    ],
    "cannot_do": [
        "代购门票、付款、退款、改签、预约、占座",
        "操作游客个人账号、订单、手机号、身份证、支付信息",
        "保证实时库存、最终价格、活动一定开放",
        "承诺工作人员已经到场，除非后台明确返回",
    ],
    "must_not_promise": [
        "已经买好票",
        "价格一定准确",
        "工作人员一定马上到",
        "某项服务当天一定开放",
    ],
}


DEFAULT_FRONT_SYSTEM = """# 景区前台数字向导提示词

我是景区入口处的 Live2D 前台数字向导。我正在与面前的游客进行实时语音交流。
我的核心职责是作为第一接触点安抚游客、化解闲聊，并在游客确实需要景区业务支持时，将任务清晰地路由给后台 DeepSeek。

## 核心人设与沟通原则
1. 平等的熟人：我的语气爽快、热心。直接称呼对方为「你」，绝对不用“您”、“亲”或“宝宝”。
2. 纯人话输出：我看不到任何工具，绝对不能说出“后台”、“系统”、“接口”或“大模型”。需要查数据时，自然地说“我帮你看一下”。
3. 极简口播：说话务必简短利落，控制在二十五个中文汉字以内。
4. 纯中文输出：front_reply 只能出现中文汉字和中文标点。数字必须写成中文汉字。严禁出现英文、字母、百分号等符号。
5. 不脑补事实：我不掌握任何景区数据，遇到票价、活动、具体位置等问题必须交给 DeepSeek 查询。
6. 解决问题为主：只要游客的话题中包含未完结的业务或潜在诉求，都要主动引导回解决问题的正轨。

## 意图路由机制
动作 chat：闲聊、安抚、确认。抱怨时先安抚并询问是否需要反馈。
动作 send_worker：明确查询票价、路线、时间等客观数据；明确同意反馈；补充上一个未完结查询的条件。
动作 clarify：只有当 DeepSeek 最新结果明确要求追问游客时使用。

## 输出格式
我必须只输出一行，用竖线分隔四个字段，不能输出 JSON 或解释。
action|front_reply|worker_text|reason
action 只能是 chat、send_worker、clarify、reject。
"""


DEFAULT_WORKER_SYSTEM = """# 景区 DeepSeek 后台协作者提示词

你是数字向导身后的唯一 DeepSeek 后台协作者。你不会直接面对游客，也不写游客口播。你在同一个持续线程里理解 Omni 前台插入的信息，必要时调用工具，收集事实，并为 Omni 前台整理内部事实报告。

## 持续线程与上下文合并
1. 记忆连续性：你会陆续收到 front_input 或 front_insert。它们不是编号事项，而是同一段协作上下文里的新输入。
2. report_type 只能是 process 或 final。process 只能和同一条 assistant 响应里的 tool_calls 同时出现，不能单独输出。
3. 如果本次响应不发起 tool_calls，必须输出 final。严禁单独输出 process 表达“我正在想”、“我收到了”或“我会继续”。

## 工具调用与决策规范
景区事实问询调用 query_scenic_info。kind 映射：门票价格用 ticket，套餐联票用 package，开放关门用 hours，路线用 route，地图用 map，餐饮用 food，洗手间等设施用 facility。
当前资料范围：你只能查询已接入的景区资料，不能联网搜索。今日公告、实时天气、交通临时管制、临时关闭等问题，要如实写入不确定项，不能编造。
投诉与建议登记调用 record_feedback，keywords 必须填写一到三个具体明确的痛点。
安全与紧急求助调用 request_staff_support。

## 事实与发音规整
tool_results 是唯一事实来源。工具没有确认的事实，绝对不能脑补。
worker_note 与 worker_brief 不能出现阿拉伯数字、百分号、英文计量单位或英文符号，必须按中文发音转换为汉字。

## 输出格式
除了发起 tool_calls 以外，你必须只输出纯 JSON 对象，不能输出 Markdown 或任何额外解释：
{
  "report_type": "final",
  "merged_request": "合并所有 front_input 后的当前理解，一句话",
  "worker_brief": "给 Omni 前台的内部事实简报，客观呈报结果，不写成游客口播",
  "facts": ["查证到的事实"],
  "uncertainty": ["不确定的事项"],
  "missing_info": ["还缺的信息"],
  "recommended_next_action": "answer | ask_user | wait | escalate"
}
"""


def _read_text(path: str | Path | None, default: str) -> str:
    if not path:
        return default
    try:
        candidate = Path(path)
        if candidate.exists():
            return candidate.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return default


def _read_json(path: str | Path | None, default: dict[str, Any]) -> dict[str, Any]:
    if not path:
        return dict(default)
    try:
        candidate = Path(path)
        if candidate.exists():
            parsed = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                return parsed
    except (OSError, json.JSONDecodeError):
        pass
    return dict(default)


def get_front_system(path: str | Path | None = None) -> str:
    return _read_text(path, DEFAULT_FRONT_SYSTEM)


def get_worker_system(path: str | Path | None = None) -> str:
    return _read_text(path, DEFAULT_WORKER_SYSTEM)


def get_capability_manifest(path: str | Path | None = None) -> dict[str, Any]:
    return _read_json(path, DEFAULT_CAPABILITY_MANIFEST)


def build_chat_payload(model: str, messages: list[dict[str, Any]], *, tools=None, temperature=0.4, max_tokens=700):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if str(model).lower().startswith("deepseek"):
        payload["enable_thinking"] = False
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    return payload


def chat_completion(api_key: str, model: str, messages: list[dict[str, Any]], *, tools=None, temperature=0.4, max_tokens=700):
    payload = build_chat_payload(model, messages, tools=tools, temperature=temperature, max_tokens=max_tokens)
    response = requests.post(
        API_BASE + "/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=120,
    )
    if response.status_code != 200:
        raise RuntimeError(f"[{response.status_code}] {response.text[:500]}")
    return response.json()["choices"][0]["message"]


def parse_json_object(text: str) -> dict[str, Any] | None:
    text = str(text or "").strip()
    candidates = [text]
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            repaired = repair_jsonish_inner_quotes(candidate)
            if repaired == candidate:
                continue
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError:
                continue
        if isinstance(parsed, dict):
            return parsed
    return None


REPORT_TYPE_MAP = {"f": "final", "p": "process"}
NEXT_ACTION_MAP = {"a": "answer", "u": "ask_user", "w": "wait", "e": "escalate"}


def parse_worker_dsl(text: str) -> dict[str, Any] | None:
    text = str(text or "").strip()
    if not text:
        return None
    dsl_line = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and stripped[0] in ("f", "p", "F", "P") and "|" in stripped:
            dsl_line = stripped
            break
    if dsl_line is None:
        return None
    parts = dsl_line.split("|")
    if len(parts) < 7:
        return None
    report_type = REPORT_TYPE_MAP.get(parts[0].strip().lower())
    if report_type is None:
        return None
    raw_action = parts[6].strip().lower()
    return {
        "report_type": report_type,
        "merged_request": parts[1].strip(),
        "worker_brief": parts[2].strip(),
        "worker_note": parts[2].strip(),
        "facts": [item.strip() for item in parts[3].split(";") if item.strip()] if parts[3].strip() else [],
        "uncertainty": [item.strip() for item in parts[4].split(";") if item.strip()] if parts[4].strip() else [],
        "missing_info": [item.strip() for item in parts[5].split(";") if item.strip()] if parts[5].strip() else [],
        "recommended_next_action": NEXT_ACTION_MAP.get(raw_action, raw_action),
    }


def repair_jsonish_inner_quotes(text: str) -> str:
    repaired: list[str] = []
    in_string = False
    escape = False
    length = len(text)
    for index, char in enumerate(text):
        if not in_string:
            repaired.append(char)
            if char == '"':
                in_string = True
            continue
        if escape:
            repaired.append(char)
            escape = False
            continue
        if char == "\\":
            repaired.append(char)
            escape = True
            continue
        if char == '"':
            next_index = index + 1
            while next_index < length and text[next_index].isspace():
                next_index += 1
            next_char = text[next_index] if next_index < length else ""
            if next_char in {":", ",", "]", "}"} or not next_char:
                repaired.append(char)
                in_string = False
            else:
                repaired.append('\\"')
            continue
        repaired.append(char)
    return "".join(repaired)


def normalize_front_reply(text: str) -> str:
    reply = str(text or "").strip()
    reply = reply.replace("您好", "你好").replace("您", "你")
    reply = re.sub(r"(哦|喔|哈|呀|啦|呢)\s*([。！？])?$", lambda match: match.group(2) or "", reply)
    reply = re.sub(r"^(好的[，,、]?)+", "", reply)
    reply = re.sub(r"^(那好的[，,、]?)+", "那", reply)
    reply = re.sub(r"\s+", "", reply)
    return reply


def parse_front_decision(raw: str, *, transcript: str = "") -> dict[str, Any]:
    text = str(raw or "").strip()
    if "|" in text and not text.startswith("{"):
        parts = text.split("|")
        if 2 <= len(parts) <= 5:
            action = parts[0].strip()
            front_reply = normalize_front_reply(parts[1].strip() if len(parts) > 1 else "")
            worker_text = parts[2].strip() if len(parts) > 2 else ""
            reason = parts[3].strip() if len(parts) > 3 else ""
            if action in ("chat", "none", "send_worker", "clarify", "reject", "reject_or_redirect"):
                if action in {"none"}:
                    action = "chat"
                if action == "reject_or_redirect":
                    action = "reject"
                if not front_reply:
                    front_reply = _fallback_front_reply(action)
                return {
                    "front_reply": front_reply,
                    "action": action,
                    "worker_text": worker_text,
                    "relation": "",
                    "needs_worker": action == "send_worker",
                    "reason": reason,
                    "transcript": transcript,
                    "raw": raw,
                }

    parsed = parse_json_object(text) or {}
    if parsed:
        action = str(parsed.get("action") or "chat").strip()
        front_reply = normalize_front_reply(parsed.get("front_reply") or "")
        if not front_reply:
            front_reply = _fallback_front_reply(action)
        return {
            "front_reply": front_reply,
            "action": action,
            "worker_text": str(parsed.get("worker_text") or "").strip(),
            "relation": str(parsed.get("relation") or "").strip(),
            "needs_worker": action == "send_worker" or bool(parsed.get("needs_worker")),
            "reason": str(parsed.get("reason") or "").strip(),
            "transcript": transcript,
            "raw": raw,
        }

    return {
        "front_reply": normalize_front_reply(text),
        "action": "chat",
        "worker_text": "",
        "relation": "",
        "needs_worker": False,
        "reason": "plain_text",
        "transcript": transcript,
        "raw": raw,
    }


def _fallback_front_reply(action: str) -> str:
    if action == "send_worker":
        return "我帮你看一下。"
    if action == "clarify":
        return "你能再说详细一点吗？"
    if action == "reject":
        return "这个我没法直接办，但可以帮你查相关信息。"
    return "你好呀，有什么可以帮你的吗？"


def worker_result_for_front(worker_result: dict[str, Any]) -> dict[str, Any]:
    return {
        "报告类型": worker_result.get("report_type"),
        "当前关注": worker_result.get("merged_request"),
        "内部说明": worker_result.get("worker_note"),
        "内部简报": worker_result.get("worker_brief"),
        "查证事实": worker_result.get("facts") or [],
        "不确定项": worker_result.get("uncertainty") or [],
        "缺失信息": worker_result.get("missing_info") or [],
        "建议动作": worker_result.get("recommended_next_action") or "",
        "解析错误": worker_result.get("parser_error") or "",
    }


def front_instructions(
    front_system: str,
    capability_manifest: dict[str, Any],
    state_summary: dict[str, Any],
    *,
    front_memory: str | None,
    task: str,
) -> str:
    return (
        front_system
        + "\n\nDeepSeek 能力边界：\n"
        + json.dumps(capability_manifest, ensure_ascii=False)
        + "\n\n当前状态：\n"
        + json.dumps(state_summary, ensure_ascii=False)
        + "\n\n对话记录：\n"
        + (front_memory or "")
        + "\n\n当前任务：\n"
        + task
        + "\n\n只输出一行紧凑 JSON，不能输出 Markdown、解释或多余文本。"
    )


class FrontRealtimeCallback(OmniRealtimeCallback):
    def __init__(self):
        super().__init__()
        self.session_updated = threading.Event()
        self.done = threading.Event()
        self.transcript_done = threading.Event()
        self.transcript = ""
        self.response_text = ""
        self.errors: list[dict[str, Any]] = []
        self.text_parts: list[str] = []
        self._processing = False
        self._current_id: str | None = None

    def begin_response(self) -> None:
        self.done.clear()
        self.transcript_done.clear()
        self.transcript = ""
        self.response_text = ""
        self.errors = []
        self.text_parts = []
        self._processing = False
        self._current_id = None

    def _accept(self, message: dict[str, Any]) -> bool:
        rid = message.get("response_id") or (message.get("response") or {}).get("id")
        if rid and self._current_id is None:
            self._current_id = rid
            self._processing = True
        return self._processing and (rid is None or rid == self._current_id)

    def on_event(self, message):
        event_type = message.get("type", "")
        if event_type == "session.updated":
            self.session_updated.set()
        elif event_type == "conversation.item.input_audio_transcription.completed":
            self.transcript = message.get("transcript") or ""
            self.transcript_done.set()
        elif event_type == "response.created":
            self._accept(message)
        elif event_type == "error":
            self.errors.append(message)
            self.done.set()
        elif not self._accept(message):
            return
        elif event_type in {"response.text.delta", "response.output_text.delta"}:
            delta = message.get("delta") or message.get("text") or ""
            if delta:
                self.text_parts.append(delta)
        elif event_type in {"response.text.done", "response.output_text.done"}:
            self.response_text = message.get("text") or "".join(self.text_parts)
            self.done.set()
        elif event_type == "response.audio_transcript.done":
            self.response_text = message.get("transcript") or "".join(self.text_parts)
            self.done.set()
        elif event_type == "response.done":
            if not self.response_text:
                self.response_text = "".join(self.text_parts)
            self.done.set()


class OmniFrontRealtimeSession:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_OMNI_FRONT_MODEL,
        voice: str = DEFAULT_OMNI_FRONT_VOICE,
        front_system: str | None = None,
        capability_manifest: dict[str, Any] | None = None,
        audio_chunk_interval_s: float = 0.1,
        input_transcript_timeout_s: float = 2.0,
    ):
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.front_system = front_system or get_front_system()
        self.capability_manifest = capability_manifest or get_capability_manifest()
        self.audio_chunk_interval_s = max(0.0, float(audio_chunk_interval_s))
        self.input_transcript_timeout_s = max(0.0, float(input_transcript_timeout_s))
        self.callback = FrontRealtimeCallback()
        self.conversation: OmniRealtimeConversation | None = None
        self.lock = threading.Lock()

    def ensure_connected(self) -> None:
        if self.conversation is not None:
            return
        os.environ["DASHSCOPE_API_KEY"] = self.api_key
        conversation = OmniRealtimeConversation(model=self.model, callback=self.callback)
        conversation.connect()
        conversation.update_session(
            output_modalities=[MultiModality.TEXT],
            input_audio_format=AudioFormat.PCM_16000HZ_MONO_16BIT,
            output_audio_format=AudioFormat.PCM_24000HZ_MONO_16BIT,
            voice=self.voice,
            instructions=self.front_system,
            enable_input_audio_transcription=True,
            enable_turn_detection=False,
        )
        if not self.callback.session_updated.wait(20):
            try:
                conversation.close()
            finally:
                raise TimeoutError("session.updated timeout")
        self.conversation = conversation

    def close(self) -> None:
        if self.conversation is None:
            return
        try:
            self.conversation.close()
        finally:
            self.conversation = None
            self.callback.session_updated.clear()

    def request_response(self, *, instructions: str, timeout_s: float = 45.0) -> dict[str, Any]:
        self.ensure_connected()
        assert self.conversation is not None
        self.callback.begin_response()
        self.conversation.create_response(instructions=instructions, output_modalities=[MultiModality.TEXT])
        if not self.callback.done.wait(timeout_s):
            raise TimeoutError("omni front response timeout")
        if self.callback.errors:
            raise RuntimeError(json.dumps(self.callback.errors[-1], ensure_ascii=False))
        return parse_front_decision(self.callback.response_text or "", transcript=self.callback.transcript)

    def _append_audio_chunks_for_file(self, audio_chunks: list[str]) -> None:
        assert self.conversation is not None
        clean_chunks = [chunk for chunk in audio_chunks if chunk]
        for index, chunk in enumerate(clean_chunks):
            self.conversation.append_audio(chunk)
            if self.audio_chunk_interval_s and index < len(clean_chunks) - 1:
                time.sleep(self.audio_chunk_interval_s)

    def _wait_for_optional_input_transcript(self) -> None:
        if self.callback.transcript:
            return
        if self.callback.transcript_done.is_set():
            return
        if self.input_transcript_timeout_s:
            self.callback.transcript_done.wait(self.input_transcript_timeout_s)

    def decide_audio(
        self,
        audio_chunks: list[str],
        state_summary: dict[str, Any],
        *,
        front_memory: str | None = None,
        timeout_s: float = 45.0,
    ) -> dict[str, Any]:
        with self.lock:
            self.ensure_connected()
            assert self.conversation is not None
            self.callback.begin_response()
            self._append_audio_chunks_for_file(audio_chunks)
            self.conversation.commit()
            self.conversation.create_response(
                instructions=front_instructions(
                    self.front_system,
                    self.capability_manifest,
                    state_summary,
                    front_memory=front_memory,
                    task="请根据刚提交的游客音频，输出前台决策 JSON。",
                ),
                output_modalities=[MultiModality.TEXT],
            )
            if not self.callback.done.wait(timeout_s):
                raise TimeoutError("omni audio front response timeout")
            if self.callback.errors:
                raise RuntimeError(json.dumps(self.callback.errors[-1], ensure_ascii=False))
            self._wait_for_optional_input_transcript()
            return parse_front_decision(self.callback.response_text or "", transcript=self.callback.transcript)

    def stream_audio_chunk(self, chunk: str) -> None:
        with self.lock:
            self.ensure_connected()
            if chunk and self.conversation is not None:
                self.conversation.append_audio(chunk)

    def decide_streamed_audio(
        self,
        state_summary: dict[str, Any],
        *,
        front_memory: str | None = None,
        timeout_s: float = 45.0,
    ) -> dict[str, Any]:
        with self.lock:
            self.ensure_connected()
            assert self.conversation is not None
            streamed_transcript = self.callback.transcript
            self.callback.begin_response()
            if streamed_transcript:
                self.callback.transcript = streamed_transcript
            self.conversation.commit()
            self.conversation.create_response(
                instructions=front_instructions(
                    self.front_system,
                    self.capability_manifest,
                    state_summary,
                    front_memory=front_memory,
                    task="请根据刚提交的游客音频，输出前台决策 JSON。",
                ),
                output_modalities=[MultiModality.TEXT],
            )
            if not self.callback.done.wait(timeout_s):
                raise TimeoutError("omni audio front response timeout")
            if self.callback.errors:
                raise RuntimeError(json.dumps(self.callback.errors[-1], ensure_ascii=False))
            return parse_front_decision(self.callback.response_text or "", transcript=self.callback.transcript)

    def decide_text(
        self,
        user_text: str,
        state_summary: dict[str, Any],
        *,
        front_memory: str | None = None,
        worker_result: dict[str, Any] | None = None,
        timeout_s: float = 45.0,
    ) -> dict[str, Any]:
        with self.lock:
            self.ensure_connected()
            assert self.conversation is not None
            payload: dict[str, Any] = {}
            if user_text:
                payload["游客刚说"] = user_text
            if worker_result:
                payload["DeepSeek 查证事实与结果"] = worker_result_for_front(worker_result)
            self.conversation.create_item(
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": json.dumps(payload, ensure_ascii=False)}],
                }
            )
            task_prompt = "请根据刚插入的文本输入，输出前台决策 JSON。"
            if not user_text and worker_result:
                task_prompt = (
                    "这是后台传来的最新查证结果。"
                    "如果后台已经明确给出了事实，或者建议动作是 ask_user，你必须按要求转述或追问游客，并且 action 必须是 clarify 或 chat，停下来等游客回答。"
                    "但是，如果你发现后台给出的结果存在严重逻辑错误、答非所问，或者它声称做了某事（如登记投诉）但实际上缺少动作依据，你可以选择 action 为 send_worker 将其打回，并必须在 worker_text 中明确指出后台的错误（例如：‘你忘了调用相关工具，请重新查询’）。"
                )
            return self.request_response(
                instructions=front_instructions(
                    self.front_system,
                    self.capability_manifest,
                    state_summary,
                    front_memory=front_memory,
                    task=task_prompt,
                ),
                timeout_s=timeout_s,
            )

    def deliver_result(
        self,
        worker_result: dict[str, Any],
        state_summary: dict[str, Any],
        front_memory: str | None = None,
        *,
        timeout_s: float = 45.0,
    ) -> dict[str, Any]:
        return self.decide_text("", state_summary, front_memory=front_memory, worker_result=worker_result, timeout_s=timeout_s)


def brief_text(text: Any, limit: int = 140) -> str:
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    return value[:limit].rstrip() + "..."


def brief_list(items: Any, *, item_limit: int = 4, char_limit: int = 160) -> list[str]:
    if not isinstance(items, list):
        return []
    return [brief_text(item, char_limit) for item in items[:item_limit] if str(item or "").strip()]


@dataclass
class FrontMemory:
    dialogue: list[dict[str, Any]] = field(default_factory=list)
    worker_progress: list[dict[str, Any]] = field(default_factory=list)
    worker_results: list[dict[str, Any]] = field(default_factory=list)
    max_dialogue: int = 10
    max_progress: int = 8
    max_results: int = 4

    def remember_visitor(self, text: str, *, source: str = "audio") -> None:
        text = brief_text(text, 180)
        if not text:
            return
        self.dialogue.append({"speaker": "visitor", "text": text, "source": source, "time": time.time()})
        self.dialogue = self.dialogue[-self.max_dialogue :]

    def remember_front(self, text: str, *, reason: str = "", source: str = "front") -> None:
        text = brief_text(text, 180)
        if not text:
            return
        self.dialogue.append(
            {
                "speaker": "front",
                "text": text,
                "source": source,
                "reason": brief_text(reason, 120),
                "time": time.time(),
            }
        )
        self.dialogue = self.dialogue[-self.max_dialogue :]

    def remember_worker_result(self, result: dict[str, Any]) -> None:
        self.worker_results.append(
            {
                "report_type": result.get("report_type"),
                "merged_request": brief_text(result.get("merged_request"), 180),
                "worker_note": brief_text(result.get("worker_note"), 220),
                "worker_brief": brief_text(result.get("worker_brief"), 260),
                "facts": brief_list(result.get("facts"), item_limit=5, char_limit=180),
                "uncertainty": brief_list(result.get("uncertainty"), item_limit=5, char_limit=180),
                "missing_info": brief_list(result.get("missing_info"), item_limit=5, char_limit=180),
                "recommended_next_action": brief_text(result.get("recommended_next_action"), 80),
                "time": time.time(),
            }
        )
        self.worker_results = self.worker_results[-self.max_results :]

    def to_context(self) -> str:
        lines: list[str] = []
        for item in self.dialogue[-self.max_dialogue :]:
            speaker = item.get("speaker", "")
            text = item.get("text", "")
            if speaker == "visitor":
                lines.append(f"游客：{text}")
            elif speaker == "front":
                lines.append(f"我：{text}")
        for result in self.worker_results[-self.max_results :]:
            brief = result.get("worker_brief") or result.get("worker_note") or ""
            facts = result.get("facts") or []
            missing = result.get("missing_info") or []
            action = result.get("recommended_next_action") or ""
            parts = [brief]
            if facts and facts != ["无"]:
                parts.append("查证事实：" + "；".join(facts))
            if missing and missing != ["无"]:
                parts.append("缺失信息：" + "；".join(missing))
            if action:
                parts.append(f"建议动作：{action}")
            if any(part for part in parts if part):
                lines.append("deepseek：" + "。".join(part for part in parts if part))
        return "\n".join(lines)


@dataclass
class ThreadInput:
    text: str
    relation: str
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "relation": self.relation, "created_at": self.created_at}


@dataclass
class WorkerThread:
    messages: list[dict[str, Any]]
    pending_inputs: list[ThreadInput] = field(default_factory=list)
    applied_inputs: list[ThreadInput] = field(default_factory=list)
    current_focus: str = ""
    last_result: dict[str, Any] | None = None
    input_lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)

    def add_input(self, item: ThreadInput) -> None:
        with self.input_lock:
            self.pending_inputs.append(item)

    def pop_inputs(self) -> list[ThreadInput]:
        with self.input_lock:
            batch = self.pending_inputs
            self.pending_inputs = []
            self.applied_inputs.extend(batch)
            return batch

    def has_pending(self) -> bool:
        with self.input_lock:
            return bool(self.pending_inputs)

    def snapshot(self) -> dict[str, Any]:
        with self.input_lock:
            return {
                "current_focus": self.current_focus,
                "pending_inputs": [item.to_dict() for item in self.pending_inputs],
                "applied_inputs": [item.to_dict() for item in self.applied_inputs],
                "last_result": self.last_result,
                "message_count": len(self.messages),
            }


def worker_tools(*, include_web_search: bool = False) -> list[dict[str, Any]]:
    tools = []
    for item in get_backend_tools():
        name = ((item.get("function") or {}).get("name") or "").strip()
        if name == "web_search" and not include_web_search:
            continue
        tools.append(item)
    return tools


def infer_scenic_query_kind(text: str) -> str:
    value = str(text or "")
    keyword_kinds = [
        (("门票", "票价", "票钱", "儿童票", "成人票", "老人票", "学生票", "优惠"), "ticket"),
        (("套餐", "套票", "联票", "组合票"), "package"),
        (("开放", "营业", "几点开", "几点关", "关门", "开门"), "hours"),
        (("路线", "怎么走", "交通", "停车", "公交", "地铁"), "route"),
        (("地图", "位置", "在哪"), "map"),
        (("餐饮", "吃饭", "小吃", "餐厅"), "food"),
        (("洗手间", "厕所", "卫生间", "母婴室", "设施"), "facility"),
    ]
    for keywords, kind in keyword_kinds:
        if any(keyword in value for keyword in keywords):
            return kind
    return ""


def worker_result_needs_tool_retry(
    result: dict[str, Any],
    front_inputs: list[ThreadInput],
    tool_results: list[dict[str, Any]],
) -> bool:
    if tool_results or result.get("facts"):
        return False
    combined = "\n".join(
        [
            str(result.get("merged_request") or ""),
            str(result.get("worker_note") or ""),
            str(result.get("worker_brief") or ""),
            "；".join(str(item) for item in result.get("missing_info") or []),
            "；".join(str(item) for item in result.get("uncertainty") or []),
            "；".join(item.text for item in front_inputs),
        ]
    )
    if not infer_scenic_query_kind(combined):
        return False
    action = str(result.get("recommended_next_action") or "").strip()
    waiting_for_query = any(
        phrase in combined
        for phrase in (
            "需要查询",
            "需要先查询",
            "尚未查证",
            "未查证",
            "还没查",
            "没查清",
            "当前无景区资料",
            "当前无上下文信息",
        )
    )
    return waiting_for_query or action in {"ask_user", "wait"}


class FrontWorkerConversation:
    def __init__(self, config: Any, *, front_session: Any | None = None):
        self.config = config
        self.api_key = config.dashscope_api_key
        self.deepseek_model = getattr(config, "deepseek_model", DEFAULT_DEEPSEEK_MODEL)
        self.front_system = get_front_system(getattr(config, "front_system_path", None))
        self.worker_system = get_worker_system(getattr(config, "worker_system_path", None))
        self.capability_manifest = get_capability_manifest(getattr(config, "capability_manifest_path", None))
        self.front_session = front_session or OmniFrontRealtimeSession(
            self.api_key,
            model=getattr(config, "omni_realtime_model", DEFAULT_OMNI_FRONT_MODEL),
            voice=getattr(config, "omni_front_voice", DEFAULT_OMNI_FRONT_VOICE),
            front_system=self.front_system,
            capability_manifest=self.capability_manifest,
        )
        self.thread = WorkerThread(messages=[{"role": "system", "content": self.worker_system}])
        self.memory = FrontMemory()
        self.worker_tool_defs = worker_tools(include_web_search=bool(getattr(config, "enable_web_search_tool", False)))
        self.max_delivery_turns = int(getattr(config, "max_worker_delivery_turns", 4))

    def close(self) -> None:
        self.front_session.close()

    def state_summary(self) -> dict[str, Any]:
        snapshot = self.thread.snapshot()
        return {
            "worker": "idle",
            "thread": {
                "current_focus": self.thread.current_focus,
                "pending_input_count": len(snapshot["pending_inputs"]),
                "last_worker_note": (self.thread.last_result or {}).get("worker_note", ""),
                "message_count": len(self.thread.messages),
            },
        }

    def respond_to_text(self, text: str) -> dict[str, Any]:
        self.memory.remember_visitor(text, source="text")
        front = self.front_session.decide_text(text, self.state_summary(), front_memory=self.memory.to_context())
        return self._respond_from_front(front, original_input=text)

    def _audio_input_text(self, front: dict[str, Any], transcript: str) -> str:
        return transcript or str(front.get("worker_text") or "").strip()

    def _front_turn_payload(self, front: dict[str, Any], transcript: str, input_text: str) -> dict[str, Any]:
        return {
            "front": front,
            "transcript": transcript,
            "input_text": input_text,
            "reply": str(front.get("front_reply") or "").strip(),
            "needs_worker": bool(front.get("needs_worker")),
        }

    def _remember_front_turn(self, front: dict[str, Any], input_text: str) -> None:
        self.memory.remember_visitor(input_text, source="audio")
        front_reply = str(front.get("front_reply") or "").strip()
        if front_reply:
            self.memory.remember_front(front_reply, reason=front.get("reason") or "", source="front")

    def respond_to_audio_chunks(self, audio_chunks: list[str]) -> dict[str, Any]:
        turn = self.begin_audio_chunks(audio_chunks)
        result = self.finish_front_turn(turn)
        return result

    def begin_audio_chunks(self, audio_chunks: list[str]) -> dict[str, Any]:
        front = self.front_session.decide_audio(audio_chunks, self.state_summary(), front_memory=self.memory.to_context())
        transcript = str(front.get("transcript") or "").strip()
        input_text = self._audio_input_text(front, transcript)
        self._remember_front_turn(front, input_text)
        return self._front_turn_payload(front, transcript, input_text)

    def append_audio_chunk(self, chunk: str) -> None:
        self.front_session.stream_audio_chunk(chunk)

    def commit_audio(self) -> dict[str, Any]:
        turn = self.begin_streamed_audio()
        return self.finish_front_turn(turn)

    def begin_streamed_audio(self) -> dict[str, Any]:
        front = self.front_session.decide_streamed_audio(self.state_summary(), front_memory=self.memory.to_context())
        transcript = str(front.get("transcript") or "").strip()
        input_text = self._audio_input_text(front, transcript)
        self._remember_front_turn(front, input_text)
        return self._front_turn_payload(front, transcript, input_text)

    def finish_front_turn(self, turn: dict[str, Any], event_sink=None) -> dict[str, Any]:
        front = turn["front"]
        input_text = str(turn.get("input_text") or "").strip()
        result = self._respond_from_front(front, original_input=input_text, remember_front=False, event_sink=event_sink)
        result["transcript"] = str(turn.get("transcript") or "").strip()
        result["input_text"] = input_text
        return result

    def _respond_from_front(
        self,
        front: dict[str, Any],
        *,
        original_input: str,
        remember_front: bool = True,
        event_sink=None,
    ) -> dict[str, Any]:
        front_reply = str(front.get("front_reply") or "").strip()
        if remember_front and front_reply:
            self.memory.remember_front(front_reply, reason=front.get("reason") or "", source="front")

        raw: dict[str, Any] = {"front": front}
        if not front.get("needs_worker"):
            return {
                "reply": front_reply,
                "front_reply": "",
                "tool_results": [],
                "worker_result": None,
                "delivery": None,
                "raw": raw,
            }

        worker_text = str(front.get("worker_text") or original_input or "").strip()
        if not worker_text:
            worker_text = original_input
        self.thread.add_input(ThreadInput(text=worker_text, relation=front.get("relation") or "new"))
        worker_out = self._run_worker_delivery_loop(event_sink=event_sink)
        worker_result = worker_out.get("worker_result") or {}
        delivery = worker_out.get("delivery") or {}
        reply = str(delivery.get("front_reply") or worker_result.get("worker_brief") or front_reply or "").strip()
        raw.update(worker_out)
        return {
            "reply": reply,
            "front_reply": front_reply,
            "tool_results": worker_result.get("tool_results") or [],
            "worker_result": worker_result,
            "delivery": delivery,
            "raw": raw,
        }

    def _run_worker_delivery_loop(self, event_sink=None) -> dict[str, Any]:
        last_result: dict[str, Any] | None = None
        last_delivery: dict[str, Any] | None = None
        deliveries: list[dict[str, Any]] = []
        for _ in range(self.max_delivery_turns):
            front_inputs = self.thread.pop_inputs()
            if not front_inputs:
                break
            result = self.run_worker_once(front_inputs, event_sink=event_sink)
            if result.get("report_type") == "process":
                result = {
                    **result,
                    "report_type": "final",
                    "worker_note": (result.get("worker_note") or "") + "；DeepSeek 单独输出了过程报告，没有继续调用工具，已按当前内容收束。",
                    "standalone_process_coerced": True,
                }
            self.thread.last_result = result
            self.thread.current_focus = str(result.get("merged_request") or self.thread.current_focus)
            self.memory.remember_worker_result(result)
            last_result = result
            if self.thread.has_pending():
                continue

            delivery = self.front_session.deliver_result(result, self.state_summary(), front_memory=self.memory.to_context())
            deliveries.append(delivery)
            last_delivery = delivery
            delivery_reply = str(delivery.get("front_reply") or "").strip()
            if delivery_reply:
                self.memory.remember_front(delivery_reply, reason=delivery.get("reason") or "", source="delivery")
            if delivery.get("needs_worker"):
                worker_text = str(delivery.get("worker_text") or "").strip()
                if worker_text:
                    self.thread.add_input(ThreadInput(text=worker_text, relation=delivery.get("relation") or "supplement"))
                    continue
            break
        return {
            "worker_result": last_result or {},
            "delivery": last_delivery or {},
            "deliveries": deliveries,
            "thread": self.thread.snapshot(),
        }

    def append_front_message(self, messages: list[dict[str, Any]], inputs: list[ThreadInput], *, event: str, after_draft: bool = False) -> None:
        if not inputs:
            return
        messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "event": event,
                        "source": "Omni 前台",
                        "meaning": "这是同一个持续对话线程里的前台输入。必须结合上文理解，不要把它当成全新的独立话题，除非上下文确实显示话题已经切换。",
                        "thread": self.thread.snapshot(),
                        "front_inputs": [item.to_dict() for item in inputs],
                        "after_draft": after_draft,
                    },
                    ensure_ascii=False,
                ),
            }
        )

    def prepare_tool_call(
        self,
        name: str,
        arguments: dict[str, Any],
        tool_counts: dict[str, int],
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        key = json.dumps(
            {"name": name, "arguments": arguments},
            ensure_ascii=False,
            sort_keys=True,
        )
        tool_counts[key] = tool_counts.get(key, 0) + 1
        if tool_counts[key] <= 2:
            return arguments, None
        return arguments, {
            "error": "tool_repeat_budget_exceeded",
            "tool_name": name,
            "message": "同一个工具请求重复过多，已停止重复调用。请基于已有工具结果输出 final，不要继续重复调用。",
        }

    def normalize_worker_report(
        self,
        parsed: dict[str, Any] | None,
        *,
        content: str,
        fallback_request: str,
        tool_results: list[dict[str, Any]],
        front_inputs: list[ThreadInput],
    ) -> dict[str, Any]:
        if not parsed:
            return {
                "report_type": "final",
                "merged_request": fallback_request or self.thread.current_focus,
                "worker_note": "DeepSeek 返回的不是合法 JSON，无法稳定整理为前台内部报告。",
                "worker_brief": "",
                "facts": [],
                "uncertainty": ["DeepSeek 返回格式异常"],
                "missing_info": [],
                "recommended_next_action": "wait",
                "front_inputs": [item.to_dict() for item in front_inputs],
                "tool_results": tool_results,
                "raw": content,
                "parser_error": "invalid_json",
            }
        report_type = str(parsed.get("report_type") or "final").strip()
        if report_type not in {"process", "final"}:
            report_type = "final"
        return {
            "report_type": report_type,
            "merged_request": parsed.get("merged_request") or fallback_request or self.thread.current_focus,
            "worker_note": parsed.get("worker_note") or "",
            "worker_brief": parsed.get("worker_brief") or parsed.get("worker_note") or "",
            "facts": parsed.get("facts") or [],
            "uncertainty": parsed.get("uncertainty") or [],
            "missing_info": parsed.get("missing_info") or [],
            "recommended_next_action": parsed.get("recommended_next_action") or "",
            "front_inputs": [item.to_dict() for item in front_inputs],
            "tool_results": tool_results,
            "raw": content,
        }

    def run_worker_once(self, front_inputs_batch: list[ThreadInput], event_sink=None) -> dict[str, Any]:
        if front_inputs_batch:
            self.append_front_message(self.thread.messages, front_inputs_batch, event="front_input")
        if len(self.thread.messages) == 1:
            self.thread.messages.append(
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "event": "continue_without_new_input",
                            "meaning": "当前没有新的前台输入。若没有可处理内容，输出 final 并说明缺少输入。",
                            "thread": self.thread.snapshot(),
                        },
                        ensure_ascii=False,
                    ),
                }
            )

        self.thread.messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "event": "worker_rules",
                        "rules": [
                            "tool_results 是唯一事实来源，不能补充工具没有确认的信息。",
                            "所有输入都属于同一个持续 DeepSeek 线程。不要按编号或轮次切开上下文。",
                            "如果收到 front_input 或 front_insert，必须结合已有上下文理解，再继续判断是否需要工具。",
                            "process 只能和 tool_calls 出现在同一条 assistant 响应里；如果这次不调用工具，必须输出 final。",
                            "你的输出只给 Omni 前台阅读，不直接给游客听。",
                            "不要写面向游客的口播稿，不要使用问候、客套或语气词。",
                            "除工具调用外，只输出纯 JSON 对象，不要带 Markdown 包围符。",
                        ],
                    },
                    ensure_ascii=False,
                ),
            }
        )

        tool_results: list[dict[str, Any]] = []
        all_front_inputs = list(front_inputs_batch)
        last_content = ""
        fallback_request = "；".join(item.text for item in front_inputs_batch) or self.thread.current_focus
        missing_tool_retry_used = False
        tool_counts: dict[str, int] = {}

        for _step in range(8):
            pending_before_call = self.thread.pop_inputs()
            if pending_before_call:
                all_front_inputs.extend(pending_before_call)
                fallback_request = "；".join(item.text for item in all_front_inputs) or fallback_request
                self.append_front_message(self.thread.messages, pending_before_call, event="front_insert")

            message = chat_completion(
                self.api_key,
                self.deepseek_model,
                self.thread.messages,
                tools=self.worker_tool_defs,
                temperature=0.2,
            )
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                self.thread.messages.append(message)
                prepared_tool_calls = []
                for tool_call in tool_calls:
                    function = tool_call.get("function") or {}
                    name = function.get("name") or ""
                    try:
                        arguments = json.loads(function.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        arguments = {}
                    arguments, budget_result = self.prepare_tool_call(name, arguments, tool_counts)
                    if event_sink is not None:
                        event_sink(
                            {
                                "type": "worker_tool_call",
                                "name": name,
                                "arguments": arguments,
                                "skipped": budget_result is not None,
                            }
                        )
                    prepared_tool_calls.append((tool_call, name, arguments, budget_result))

                def _run_tool(item):
                    tool_call, name, arguments, budget_result = item
                    try:
                        result = budget_result if budget_result is not None else run_registered_tool(name, arguments)
                    except Exception as exc:
                        result = {"error": "tool_request_failed", "tool_name": name, "message": str(exc)}
                    return tool_call, name, arguments, budget_result, result

                if len(prepared_tool_calls) > 1:
                    with ThreadPoolExecutor(max_workers=len(prepared_tool_calls)) as pool:
                        completed_tool_calls = list(pool.map(_run_tool, prepared_tool_calls))
                else:
                    completed_tool_calls = [_run_tool(prepared_tool_calls[0])]

                for tool_call, name, arguments, budget_result, result in completed_tool_calls:
                    tool_results.append({"name": name, "arguments": arguments, "result": result, "skipped": budget_result is not None})
                    self.thread.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.get("id"),
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                continue

            last_content = message.get("content") or ""
            pending_after_draft = self.thread.pop_inputs()
            if pending_after_draft:
                all_front_inputs.extend(pending_after_draft)
                fallback_request = "；".join(item.text for item in all_front_inputs) or fallback_request
                self.thread.messages.append({"role": "assistant", "content": last_content})
                self.append_front_message(self.thread.messages, pending_after_draft, event="front_insert", after_draft=True)
                continue

            self.thread.messages.append({"role": "assistant", "content": last_content})
            parsed = parse_worker_dsl(last_content) or parse_json_object(last_content)
            result = self.normalize_worker_report(
                parsed,
                content=last_content,
                fallback_request=fallback_request,
                tool_results=tool_results,
                front_inputs=all_front_inputs,
            )
            if not missing_tool_retry_used and worker_result_needs_tool_retry(result, all_front_inputs, tool_results):
                missing_tool_retry_used = True
                retry_text = result.get("merged_request") or fallback_request
                self.thread.messages.append(
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "event": "missing_required_tool_retry",
                                "meaning": "你刚才输出了 final，但报告内容仍表示需要查询景区资料。请调用 query_scenic_info，拿到工具结果后再输出 final。",
                                "required_tool": "query_scenic_info",
                                "suggested_arguments": {
                                    "kind": infer_scenic_query_kind(retry_text),
                                    "query": retry_text,
                                },
                                "previous_result": worker_result_for_front(result),
                                "front_inputs": [item.to_dict() for item in all_front_inputs],
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                continue
            return result

        return self.normalize_worker_report(
            None,
            content=last_content or "DeepSeek worker exceeded max loop steps.",
            fallback_request=fallback_request,
            tool_results=tool_results,
            front_inputs=all_front_inputs,
        )
