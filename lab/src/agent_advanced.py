from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    MemoryDecayTracker,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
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


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with 3 memory layers:
    1. within-session recent messages
    2. persistent `User.md` per user
    3. compact summary memory for long threads
    """

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_max_age_steps: int | None = None,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_memory_keys: dict[str, set[str]] = {}

        # Optional Bonus B2: deterministic step-based decay when explicitly enabled.
        self._user_steps: dict[str, int] = {}
        self.decay_tracker: MemoryDecayTracker | None = (
            MemoryDecayTracker(max_age_steps=decay_max_age_steps)
            if decay_max_age_steps is not None
            else None
        )

        self.langchain_agent = None

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}::{thread_id}"
        self._thread_memory_keys.setdefault(thread_id, set()).add(key)
        return key

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_memory_keys.get(thread_id)
        if not keys:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(k) for k in keys)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1. Extract stable profile facts respecting confidence threshold (Bonus B1).
        updates = extract_profile_updates(
            message,
            min_confidence=self.config.confidence_threshold,
        )

        # 2. Persist extracted facts into per-user `User.md`.
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # Optional Bonus B2: record reinforcement and prune stale non-pinned facts.
        if self.decay_tracker is not None:
            step = self._user_steps.get(user_id, 0) + 1
            self._user_steps[user_id] = step
            if updates:
                self.decay_tracker.record_updates(user_id, list(updates.keys()), step)
            self.decay_tracker.prune_store(self.profile_store, user_id, step)

        # 3. Append user message into per-(user, thread) compact memory.
        mem_key = self._memory_key(user_id, thread_id)
        self.compact_memory.append(mem_key, "user", message)

        # 4. Estimate prompt-context load from User.md + summary + recent messages.
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate deterministic offline response using persisted memory.
        reply_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update token counters.
        self.compact_memory.append(mem_key, "assistant", reply_text)
        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        mem_key = self._memory_key(user_id, thread_id)
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(mem_key)
        summary = str(ctx.get("summary", ""))
        messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        total = estimate_tokens(profile_text) + estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        # Always read persistent facts from disk so restarted instances recall properly.
        facts = self.profile_store.read_facts(user_id)

        # Fallback: fill missing fields from current thread's summary/recent messages if any.
        mem_key = self._memory_key(user_id, thread_id)
        ctx = self.compact_memory.context(mem_key)
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        for msg in recent_messages[:-1]:
            if msg.get("role") == "user":
                for k, v in extract_profile_updates(
                    str(msg.get("content", "")),
                    min_confidence=self.config.confidence_threshold,
                ).items():
                    facts.setdefault(k, v)

        if not _RECALL_TRIGGER_RE.search(message):
            updates = extract_profile_updates(
                message,
                min_confidence=self.config.confidence_threshold,
            )
            if updates:
                labels = ", ".join(PROFILE_FIELDS.get(k, k) for k in updates)
                return f"Đã cập nhật hồ sơ bền vững ({labels})."
            return "Đã ghi nhận thông tin trong phiên hội thoại."

        requested = _detect_requested_fields(message)
        if not requested:
            if not facts:
                return "Mình chưa có thông tin trong hồ sơ của bạn."
            items = [f"- {PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()]
            return "Thông tin hiện có trong hồ sơ:\n" + "\n".join(items)

        found: list[str] = []
        missing: list[str] = []
        for field_name in requested:
            if field_name in facts:
                found.append(f"{PROFILE_FIELDS.get(field_name, field_name)}: {facts[field_name]}")
            else:
                missing.append(PROFILE_FIELDS.get(field_name, field_name).lower())

        if found and not missing:
            style = facts.get("response_style", "").casefold()
            if "bullet" in style and len(found) >= 2:
                bullets = "\n".join(f"- {item}" for item in found)
                return f"Theo hồ sơ đã lưu:\n{bullets}"
            return "Theo hồ sơ đã lưu: " + "; ".join(found) + "."

        if found and missing:
            return (
                "Theo hồ sơ đã lưu: "
                + "; ".join(found)
                + f". Chưa có thông tin về {', '.join(missing)}."
            )
        return f"Mình chưa có thông tin về {', '.join(missing)} trong hồ sơ hiện tại."

    def _maybe_build_langchain_agent(self):
        """Optional live mode placeholder (unused in offline core)."""
        return build_chat_model(self.config.model)
