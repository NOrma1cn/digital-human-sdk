from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from .audio_input import audio_file_to_omni_chunks
from .config import DemoConfig
from .front_worker import FrontWorkerConversation
from .models import ConversationTurn, DemoReply


class DigitalHumanSession:
    def __init__(
        self,
        config: DemoConfig,
        history: Iterable[ConversationTurn] | None = None,
        *,
        front_session=None,
    ):
        self.config = config
        self.history = list(history or [])
        self._audio_chunk_loader = audio_file_to_omni_chunks
        self._configure_internal_runtime()
        self._conversation = FrontWorkerConversation(config, front_session=front_session)
        for item in self.history:
            self._conversation.memory.remember_visitor(item.user, source="history")
            self._conversation.memory.remember_front(item.assistant, source="history")

    def _configure_internal_runtime(self) -> None:
        from ._internal import tool_registry
        from ._internal.scenic_guide_client import ScenicGuideClient
        from ._internal.tool_backend import ScenicGuideToolBackend

        os.environ["SCENIC_GUIDE_BASE_URL"] = self.config.scenic_guide_base_url
        tool_registry.TOOL_BACKEND = ScenicGuideToolBackend(
            client=ScenicGuideClient(base_url=self.config.scenic_guide_base_url)
        )

    def _reply_from_result(self, user_text: str, result: dict, *, transcript: str = "") -> DemoReply:
        reply = DemoReply(
            reply=result.get("reply") or "",
            _transcript=transcript,
            _front_reply=result.get("front_reply") or "",
            _tool_results=result.get("tool_results") or [],
            _deepseek_result=result.get("worker_result") or {},
            _raw=result.get("raw") or result,
        )
        self.history.append(ConversationTurn(user=user_text, assistant=reply.reply))
        return reply

    def _ask_text(self, text: str) -> DemoReply:
        self._configure_internal_runtime()
        result = self._conversation.respond_to_text(text)
        return self._reply_from_result(text, result)

    def respond_to_audio_file(self, wav_path: str | Path) -> DemoReply:
        self._configure_internal_runtime()
        audio_chunks = self._audio_chunk_loader(wav_path)
        result = self._conversation.respond_to_audio_chunks(audio_chunks)
        transcript = str(result.get("transcript") or "").strip()
        input_text = str(result.get("input_text") or transcript).strip()
        return self._reply_from_result(input_text, result, transcript=transcript)

    def append_audio_chunk(self, chunk: str) -> None:
        self._conversation.append_audio_chunk(chunk)

    def commit_audio(self) -> DemoReply:
        self._configure_internal_runtime()
        result = self._conversation.commit_audio()
        transcript = str(result.get("transcript") or "").strip()
        input_text = str(result.get("input_text") or transcript).strip()
        return self._reply_from_result(input_text, result, transcript=transcript)

    def begin_streamed_audio(self) -> dict:
        self._configure_internal_runtime()
        return self._conversation.begin_streamed_audio()

    def finish_front_turn(self, turn: dict, event_sink=None) -> DemoReply:
        self._configure_internal_runtime()
        result = self._conversation.finish_front_turn(turn, event_sink=event_sink)
        transcript = str(result.get("transcript") or "").strip()
        input_text = str(result.get("input_text") or transcript).strip()
        return self._reply_from_result(input_text, result, transcript=transcript)

    def close(self) -> None:
        self._conversation.close()
