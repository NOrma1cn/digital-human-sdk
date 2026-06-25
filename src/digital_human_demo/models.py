from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ConversationTurn:
    user: str
    assistant: str


@dataclass(slots=True)
class DemoReply:
    reply: str
    _transcript: str = ""
    _front_reply: str = ""
    _tool_results: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _deepseek_result: dict[str, Any] = field(default_factory=dict, repr=False)
    _raw: dict[str, Any] = field(default_factory=dict, repr=False)
