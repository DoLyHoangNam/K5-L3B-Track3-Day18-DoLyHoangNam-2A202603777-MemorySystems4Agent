from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model

_RECALL_TRIGGER_RE = re.compile(
    r"(\?|nhắc lại|tóm tắt|mô tả|tên gì|ở đâu|làm nghề gì|là gì|"
    r"nuôi con gì|như thế nào|đâu mới là|có biết\b|có sống ở|còn ở)",
    re.IGNORECASE,
)

_FIELD_QUERY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("name", re.compile(r"\b(tên|là ai|biết\s+.+\s+không|mô tả|tóm tắt)\b", re.IGNORECASE)),
    ("location", re.compile(r"\b(ở đâu|nơi ở|đang ở|còn ở|sống ở|đang sống|nơi\s+[\wÀ-ỹ\s]{0,15}sống|địa chỉ)\b", re.IGNORECASE)),
    ("profession", re.compile(r"\b(nghề|công việc|làm gì)\b", re.IGNORECASE)),
    ("response_style", re.compile(r"\b(style|kiểu trả lời|cách trả lời|trả lời như thế nào|phong cách)\b", re.IGNORECASE)),
    ("interests", re.compile(r"\b(quan tâm|sở thích|mô tả|là ai|tóm tắt)\b", re.IGNORECASE)),
    ("favorite_drink", re.compile(r"\b(đồ uống|uống)\b", re.IGNORECASE)),
    ("favorite_food", re.compile(r"\b(món ăn|ăn)\b", re.IGNORECASE)),
    ("pet", re.compile(r"\b(thú cưng|nuôi|con gì|corgi|chó|mèo)\b", re.IGNORECASE)),
)


def _detect_requested_fields(message: str) -> list[str]:
    fields: list[str] = []
    for field_name, pattern in _FIELD_QUERY_PATTERNS:
        if pattern.search(message):
            fields.append(field_name)
    return fields


def _merge_session_facts(messages: list[dict[str, str]]) -> dict[str, str]:
    facts: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") != "user":
            continue
        updates = extract_profile_updates(msg.get("content", ""))
        for key, value in updates.items():
            if key == "interests" and key in facts and value.casefold() not in facts[key].casefold():
                facts[key] = f"{facts[key]}, {value}"
            else:
                facts[key] = value
    return facts


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        del user_id  # Baseline does not maintain cross-thread per-user profile memory.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Full uncompressed history of this thread + current user message once.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        reply_text = self._generate_in_session_reply(session.messages, message)
        session.messages.append({"role": "assistant", "content": reply_text})

        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        session.token_usage += turn_tokens
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _generate_in_session_reply(self, messages: list[dict[str, str]], message: str) -> str:
        if not _RECALL_TRIGGER_RE.search(message):
            return "Đã ghi nhận thông tin trong phiên hội thoại hiện tại."

        requested = _detect_requested_fields(message)
        session_facts = _merge_session_facts(messages[:-1])

        if not requested:
            if not session_facts:
                return "Mình chưa có thông tin trước đó trong phiên hội thoại hiện tại."
            parts = [f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in session_facts.items()]
            return "Trong phiên hiện tại, mình ghi nhận: " + "; ".join(parts) + "."

        found: list[str] = []
        missing: list[str] = []
        for field_name in requested:
            if field_name in session_facts:
                found.append(f"{PROFILE_FIELDS.get(field_name, field_name)}: {session_facts[field_name]}")
            else:
                missing.append(PROFILE_FIELDS.get(field_name, field_name).lower())

        if found and not missing:
            return "Theo phiên hiện tại: " + "; ".join(found) + "."
        if found and missing:
            return (
                "Theo phiên hiện tại: "
                + "; ".join(found)
                + f". Mình chưa có thông tin về {', '.join(missing)} trong phiên này."
            )
        return f"Mình chưa có thông tin về {', '.join(missing)} trong phiên hội thoại hiện tại."

    def _maybe_build_langchain_agent(self):
        """Optional live mode placeholder (unused in offline core)."""
        return build_chat_model(self.config.model)
