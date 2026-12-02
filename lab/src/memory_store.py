from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
import unicodedata

from config import DEFAULT_CONFIDENCE_THRESHOLD
from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_SAFE_USER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_FACT_LINE_RE = re.compile(r"^- \*\*[^*]+\*\* \(`([a-z_]+)`\):\s*(.+?)\s*$")
_SUMMARY_FACT_LINE_RE = re.compile(r"^\[Facts\]\s*(.+)$")

_QUESTION_PATTERNS = (
    re.compile(r"\?\s*$"),
    re.compile(
        r"\b(phải không|tên gì|ở đâu|làm nghề gì|là gì|nuôi con gì|"
        r"như thế nào|đâu mới là|bạn có biết\b|bạn có thể nhắc|"
        r"bạn thử nhớ lại|nhắc lại giúp|mình có sống ở|mình còn ở)\b",
        re.IGNORECASE,
    ),
)

_HEDGING_PATTERNS = (
    re.compile(
        r"\b(có thể|có lẽ|hình như|chắc là|nghe nói|biết đâu|"
        r"đang cân nhắc|tính sẽ|dự định sẽ|không chắc)\b",
        re.IGNORECASE,
    ),
)

_NOISE_CLAUSE_PATTERNS = (
    re.compile(
        r"\b(chỉ là câu đùa|câu đùa|đùa với|nói đùa|ví dụ cũ|"
        r"đừng lấy|đừng nói|nếu ai đó nhắc|nếu sau này|"
        r"không phải nơi ở|không còn làm|không còn là|"
        r"thông tin cũ|nghề cũ|giống case)\b",
        re.IGNORECASE,
    ),
)

_LOCATION_NOISE_BEFORE = re.compile(
    r"(không còn ở|không sống ở|không ở|chứ không ở|chứ không phải ở|"
    r"lúc đầu[^,;.]*ở|trước đó có nhắc|nhắc lại[^,;.]*|từ)\s*$",
    re.IGNORECASE,
)

_LOCATION_NOISE_AFTER = re.compile(
    r"^\s*(chỉ là nơi|chỉ là chỗ|là nơi[^,;.]*họp|đi họp|ra họp|vào họp|"
    r"công tác|du lịch|như ví dụ cũ|không phải nơi ở|sang\b)",
    re.IGNORECASE,
)

_LOCATION_POSITIVE_BEFORE = re.compile(
    r"(chuyển sang\s+(?:sống\s+)?ở|chuyển về\s+(?:sống\s+)?ở|chuyển sang|"
    r"cập nhật\s+từ\s+[^,;.]+\s+sang|sang|"
    r"đang\s+sống\s+ở|sống\s+ở|đang\s+ở|hiện\s+(?:đang\s+)?ở|vẫn\s+(?:đang\s+)?ở|"
    r"đang\s+làm việc\s+ở|nơi ở hiện tại\s*(?:của\s+(?:mình|tôi)\s*)?(?:là|ở)|"
    r"(?:mình|tôi)\s+(?:hiện\s+)?ở)\s*$",
    re.IGNORECASE,
)

_LOCATION_CORRECTION_BEFORE = re.compile(
    r"(chuyển sang\s+(?:sống\s+)?ở|chuyển về\s+(?:sống\s+)?ở|chuyển sang|"
    r"cập nhật\s+từ\s+[^,;.]+\s+sang|giờ\s+(?:mình|tôi)\s+(?:đang\s+)?(?:sống\s+)?ở|"
    r"nơi ở hiện tại\s*(?:của\s+(?:mình|tôi)\s*)?(?:là|ở))\s*$",
    re.IGNORECASE,
)

_NON_PROFESSION_STARTS = {
    "việc",
    "sạch",
    "thử",
    "được",
    "sao",
    "gì",
    "bài",
    "thêm",
    "đúng",
    "sai",
    "cho",
    "khó",
    "mình",
    "tôi",
    "bạn",
    "nơi",
    "ở",
    "người",
    "cái",
    "một",
    "rõ",
    "dài",
    "nghiệp",
    "mới",
    "cũ",
    "của",
    "thì",
    "nào",
    "nhiều",
}

_NAME_STOPWORDS = {"gì", "nào", "ai", "sao", "đâu", "của", "mình", "tôi"}

_UNSEEN_LOCATION_RE = re.compile(
    r"(?:chuyển sang\s+(?:sống\s+)?ở|chuyển về\s+(?:sống\s+)?ở|"
    r"đang\s+sống\s+ở|sống\s+ở|hiện\s+(?:đang\s+)?ở|(?:mình|tôi)\s+(?:đang\s+|vẫn\s+)?ở|"
    r"nơi ở hiện tại\s*(?:của\s+(?:mình|tôi)\s*)?(?:là|ở))\s+"
    r"([A-ZÀ-ỴĐ][\wÀ-ỹ.-]*(?:\s+[A-ZÀ-ỴĐ][\wÀ-ỹ.-]*){0,3})",
)


def _norm_key(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold().strip()


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimator shared by both agents.

    Returns 0 for empty/whitespace-only text and a positive integer for any
    non-empty text using a ~4 characters per token approximation.
    """

    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


@dataclass
class UserProfileStore:
    """Persistent markdown storage for per-user `User.md` files."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = unicodedata.normalize("NFC", user_id or "").strip()
        if not raw:
            raise ValueError("user_id must not be empty")
        if (
            ".." in raw
            or "/" in raw
            or "\\" in raw
            or ":" in raw
            or "\x00" in raw
            or raw in {".", ".."}
        ):
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if _SAFE_USER_RE.match(raw):
            folder = raw
        else:
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
            folder = f"{slug[:32]}_{digest}"

        root_resolved = self.root_dir.resolve()
        candidate = (self.root_dir / folder / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Resolved profile path escapes root_dir for user_id={user_id!r}")
        return self.root_dir / folder / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured profile facts stored inside `User.md`."""

        content = self.read_text(user_id)
        facts: dict[str, str] = {}
        for line in content.splitlines():
            match = _FACT_LINE_RE.match(line.strip())
            if match:
                facts[match.group(1)] = match.group(2).strip()
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        """Persist structured updates into `User.md` while preserving other text."""

        if not updates:
            return None

        current_text = self.read_text(user_id)
        existing_facts = self.read_facts(user_id)
        merged_updates: dict[str, str] = {}

        for key, new_value in updates.items():
            clean_val = normalize_text(new_value)
            if not clean_val:
                continue
            if key == "interests" and key in existing_facts:
                clean_val = _merge_comma_items(existing_facts[key], clean_val, max_items=6)
            elif key == "response_style" and key in existing_facts:
                clean_val = _merge_response_style(existing_facts[key], clean_val)
            if existing_facts.get(key) != clean_val:
                merged_updates[key] = clean_val

        if not merged_updates:
            return self.path_for(user_id) if self.path_for(user_id).exists() else None

        if not current_text.strip():
            lines = ["# User Profile", ""]
            for key, value in merged_updates.items():
                label = PROFILE_FIELDS.get(key, key)
                lines.append(f"- **{label}** (`{key}`): {value}")
            return self.write_text(user_id, "\n".join(lines) + "\n")

        path = self.path_for(user_id)
        for key, value in merged_updates.items():
            label = PROFILE_FIELDS.get(key, key)
            new_line = f"- **{label}** (`{key}`): {value}"
            if key in existing_facts:
                old_line = _find_fact_line(self.read_text(user_id), key)
                if old_line is not None:
                    self.edit_text(user_id, old_line, new_line)
                    continue
            text = self.read_text(user_id)
            sep = "" if text.endswith("\n") else "\n"
            self.write_text(user_id, f"{text}{sep}{new_line}\n")
        return path

    def remove_facts(self, user_id: str, keys: list[str] | set[str]) -> bool:
        """Remove specific fact keys from `User.md` (used by memory decay)."""

        key_set = set(keys)
        if not key_set:
            return False
        current = self.read_text(user_id)
        if not current:
            return False
        kept_lines: list[str] = []
        changed = False
        for line in current.splitlines():
            match = _FACT_LINE_RE.match(line.strip())
            if match and match.group(1) in key_set:
                changed = True
                continue
            kept_lines.append(line)
        if not changed:
            return False
        content = "\n".join(kept_lines).rstrip("\n")
        self.write_text(user_id, (content + "\n") if content else "")
        return True


def _find_fact_line(content: str, key: str) -> str | None:
    for line in content.splitlines():
        match = _FACT_LINE_RE.match(line.strip())
        if match and match.group(1) == key:
            return line
    return None


def _merge_comma_items(old_value: str, new_value: str, max_items: int = 6) -> str:
    items: list[str] = []
    seen: set[str] = set()
    for source in (old_value, new_value):
        for raw in re.split(r"[,;]|\bvà\b", source):
            item = normalize_text(raw).strip(".,; ")
            if not item:
                continue
            key = _norm_key(item)
            if key not in seen:
                seen.add(key)
                items.append(item)
    return ", ".join(items[:max_items])


def _merge_response_style(old_value: str, new_value: str) -> str:
    old_norm = _norm_key(old_value)
    new_norm = _norm_key(new_value)
    if new_norm in old_norm:
        return old_value
    if old_norm in new_norm:
        return new_value

    parts: list[str] = []
    seen: set[str] = set()
    for chunk in (new_value, old_value):
        for piece in re.split(r"[,;]", chunk):
            clean = normalize_text(piece).strip(".,; ")
            if not clean:
                continue
            key = _norm_key(clean)
            if any(key in s or s in key for s in seen):
                continue
            seen.add(key)
            parts.append(clean)
            if len(parts) >= 3:
                break
        if len(parts) >= 3:
            break
    return ", ".join(parts)


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    return any(p.search(s) for p in _QUESTION_PATTERNS)


def _has_hedging(text: str) -> bool:
    return any(p.search(text) for p in _HEDGING_PATTERNS)


def _is_noise_clause(clause: str) -> bool:
    return any(p.search(clause) for p in _NOISE_CLAUSE_PATTERNS)


def _clean_extracted_value(value: str) -> str:
    text = normalize_text(value)
    text = text.strip(" \t\r\n.,;:!?\"'()")
    text = re.sub(r"\s+(?:nhé|nha|ạ|nhỉ|nha bạn|giúp mình|cho mình)$", "", text, flags=re.IGNORECASE)
    return text.strip(" .,;:")


def _extract_name(sentence: str) -> tuple[str, float] | None:
    patterns = (
        re.compile(
            r"(?i:mình|tôi|em|anh|chị)\s+(?i:tên)\s+(?:(?i:là)\s+)?"
            r"([A-ZÀ-ỴĐ][^\n.,;!?]*?)"
            r"(?=\s*(?:,|;|(?i:và)\b|(?i:hiện)\b|(?i:đang)\b|(?i:ở)\b|(?i:làm)\b|(?i:nghề)\b|(?i:nơi)\b|(?i:mình)\b|(?i:tôi)\b|[.!?]|$))"
        ),
        re.compile(
            r"(?i:tên)\s+(?:(?i:của)\s+)?(?i:mình|tôi)\s+(?i:là)\s+"
            r"([A-ZÀ-ỴĐ][^\n.,;!?]*?)"
            r"(?=\s*(?:,|;|(?i:và)\b|(?i:hiện)\b|(?i:đang)\b|(?i:ở)\b|(?i:làm)\b|(?i:nghề)\b|(?i:nơi)\b|[.!?]|$))"
        ),
        re.compile(
            r"(?:^|[:,;]\s*)(?i:tên)\s+(?:(?i:là)\s+)?"
            r"([A-ZÀ-ỴĐ][^\n.,;!?]*?)"
            r"(?=\s*(?:,|;|(?i:nghề)\b|(?i:nơi)\b|[.!?]|$))"
        ),
    )
    for pattern in patterns:
        match = pattern.search(sentence)
        if not match:
            continue
        candidate = _clean_extracted_value(match.group(1))
        words = candidate.split()
        if not candidate or len(words) > 5:
            continue
        if any(_norm_key(w) in _NAME_STOPWORDS for w in words):
            continue
        conf = 0.50 if _has_hedging(sentence) else 0.95
        return candidate, conf
    return None


def _extract_location(sentence: str) -> tuple[str, float] | None:
    if _is_question(sentence):
        return None

    lower_sent = _norm_key(sentence)
    if re.search(r"đừng\s+lấy\b.*nơi ở|như\s+ví dụ\s+cũ", lower_sent):
        return None

    candidates: list[tuple[str, int, float]] = []
    known_matches = find_known_locations(sentence)
    for loc, pos in known_matches:
        before = sentence[max(0, pos - 65) : pos]
        after = sentence[pos + len(loc) : min(len(sentence), pos + len(loc) + 65)]
        local_before = re.split(r"[,.;!?]", before)[-1]
        local_after = re.split(r"[,.;!?]", after)[0]

        if _LOCATION_NOISE_BEFORE.search(local_before):
            continue
        if _LOCATION_NOISE_AFTER.search(local_after):
            continue
        if re.search(r"chỉ là câu đùa|không phải nơi ở|đi họp|ra họp|công tác", local_before + " " + local_after, re.IGNORECASE):
            continue
        if _LOCATION_CORRECTION_BEFORE.search(local_before):
            conf = 0.55 if _has_hedging(local_before) else 0.96
            candidates.append((loc, pos, conf))
        elif _LOCATION_POSITIVE_BEFORE.search(local_before):
            conf = 0.50 if _has_hedging(local_before) else 0.90
            candidates.append((loc, pos, conf))

    if candidates:
        # Prefer highest confidence; tie-break by latest mention in sentence (handles corrections cleanly)
        candidates.sort(key=lambda item: (item[2], item[1]))
        best_loc, _, best_conf = candidates[-1]
        return best_loc, best_conf

    # General fallback for unseen locations not in KNOWN_LOCATIONS
    if not known_matches:
        for match in _UNSEEN_LOCATION_RE.finditer(sentence):
            loc = _clean_extracted_value(match.group(1))
            if not loc or len(loc.split()) > 4:
                continue
            start = match.start(1)
            before = re.split(r"[,.;!?]", sentence[max(0, start - 65) : start])[-1]
            after = re.split(r"[,.;!?]", sentence[match.end(1) : min(len(sentence), match.end(1) + 65)])[0]
            if _LOCATION_NOISE_BEFORE.search(before) or _LOCATION_NOISE_AFTER.search(after):
                continue
            conf = 0.50 if _has_hedging(sentence) else 0.85
            return loc, conf
    return None


def _extract_profession(sentence: str) -> tuple[str, float] | None:
    if _is_question(sentence):
        return None

    clauses = re.split(r"[,;]+|\b(?:nhưng|chứ)\b", sentence, flags=re.IGNORECASE)
    patterns = (
        (
            re.compile(
                r"(?:nghề nghiệp(?:\s+hiện tại)?|nghề(?:\s+hiện tại)?)"
                r"(?:\s+của\s+(?:mình|tôi))?\s*(?:thì\s+)?(?:vẫn\s+)?(?:hiện\s+)?(?:là|:)\s+"
                r"([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\s/+-]{1,45})",
                re.IGNORECASE,
            ),
            0.94,
        ),
        (
            re.compile(
                r"(?:^|[:,;]\s*)nghề\s+(?!nghiệp\b|cũ\b|mới\b|của\b)"
                r"([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\s/+-]{1,45})",
                re.IGNORECASE,
            ),
            0.92,
        ),
        (
            re.compile(
                r"(?:giờ\s+)?(?:mình|tôi)?\s*chuyển sang\s+(?:làm\s+)?"
                r"([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\s/+-]{1,45})",
                re.IGNORECASE,
            ),
            0.95,
        ),
        (
            re.compile(
                r"(?:mình|tôi|và)\s+(?:vẫn\s+|hiện\s+)?(?:đang\s+)?làm\s+"
                r"([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\s/+-]{1,45})",
                re.IGNORECASE,
            ),
            0.90,
        ),
    )

    best: tuple[str, float] | None = None
    for clause in clauses:
        clean_clause = normalize_text(clause)
        if not clean_clause or _is_noise_clause(clean_clause):
            continue
        if re.search(r"\bhay là\b|\bchuyển sang\s+(?:sống\s+)?ở\b", clean_clause, re.IGNORECASE):
            continue
        for pattern, base_conf in patterns:
            match = pattern.search(clean_clause)
            if not match:
                continue
            raw_role = match.group(1)
            raw_role = re.split(
                r"\b(?:cho|tại|ở|nữa|vì|để|với|không đổi|thay vì|mới|cũ|nhé|nha|vẫn)\b",
                raw_role,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            role = _clean_extracted_value(raw_role)
            words = role.split()
            if not role or len(words) > 5:
                continue
            if _norm_key(words[0]) in _NON_PROFESSION_STARTS:
                continue
            if find_known_locations(role):
                continue
            conf = 0.50 if _has_hedging(clean_clause) else base_conf
            if best is None or conf >= best[1]:
                best = (role, conf)
    return best


def _extract_response_style(sentence: str) -> tuple[str, float] | None:
    if _is_question(sentence):
        return None
    if re.search(r"\b(đừng quên|nhắc lại|nếu bạn giải thích)\b", sentence, re.IGNORECASE) and not re.search(
        r"(ngắn gọn|bullet|ví dụ thực)", sentence, re.IGNORECASE
    ):
        return None

    patterns = (
        re.compile(
            r"(?:style trả lời(?:\s+mình thích|\s+cũng\s+vẫn\s+giữ\s+nguyên)?|"
            r"câu trả lời(?:\s+theo\s+dạng)?|cách giải thích)\s*(?:là|:|theo dạng)?\s*"
            r"((?:ngắn gọn|3 bullet|bullet ngắn|ngắn)[^.!?]{0,100})",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:trả lời|giải thích)\s+"
            r"((?:ngắn gọn|thành\s+\d+\s+bullet|thành\s+bullet\s+ngắn|theo\s+\d+\s+bullet)[^.!?]{0,100})",
            re.IGNORECASE,
        ),
    )
    for pattern in patterns:
        match = pattern.search(sentence)
        if not match:
            continue
        style = _clean_extracted_value(match.group(1))
        style = re.split(r"\b(?:khi nói về|như mình từng nhắc|khi có thể)\b", style, maxsplit=1, flags=re.IGNORECASE)[0]
        style = _clean_extracted_value(style)
        if not style or len(style) < 4:
            continue
        conf = 0.50 if _has_hedging(sentence) else 0.90
        return style, conf
    return None


def _extract_favorite_drink(sentence: str) -> tuple[str, float] | None:
    if _is_question(sentence):
        return None
    patterns = (
        (
            re.compile(
                r"đồ uống yêu thích(?:\s+của\s+(?:mình|tôi))?\s*(?:là|:)\s*([^,.;!?]+)",
                re.IGNORECASE,
            ),
            0.94,
        ),
        (
            re.compile(
                r"(?:mình|tôi)\s+(?:vẫn\s+)?(?:rất\s+)?(?:thích uống|uống)\s+"
                r"((?:cà phê|trà|nước|sinh tố|matcha|latte|espresso|americano|bạc xỉu|sữa)[^,.;!?]*)",
                re.IGNORECASE,
            ),
            0.84,
        ),
    )
    for pattern, base_conf in patterns:
        match = pattern.search(sentence)
        if not match:
            continue
        drink = re.split(
            r"\b(?:như cũ|nhưng|mỗi ngày|để|rồi|vì)\b",
            match.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        drink = _clean_extracted_value(drink)
        if not drink or len(drink.split()) > 6:
            continue
        conf = 0.50 if _has_hedging(sentence) else base_conf
        return drink, conf
    return None


def _extract_favorite_food(sentence: str) -> tuple[str, float] | None:
    if _is_question(sentence):
        return None
    patterns = (
        (
            re.compile(
                r"món(?:\s+ăn)?\s+(?:yêu thích|ruột)(?:\s+của\s+(?:mình|tôi))?\s*(?:là|:)\s*([^,.;!?]+)",
                re.IGNORECASE,
            ),
            0.94,
        ),
        (
            re.compile(
                r"(?:mình|tôi)\s+(?:rất\s+)?thích ăn\s+([^,.;!?]+)",
                re.IGNORECASE,
            ),
            0.86,
        ),
    )
    for pattern, base_conf in patterns:
        match = pattern.search(sentence)
        if not match:
            continue
        food = re.split(r"\b(?:nhưng|vì|mỗi|và thấy)\b", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
        food = _clean_extracted_value(food)
        if not food or len(food.split()) > 6:
            continue
        conf = 0.50 if _has_hedging(sentence) else base_conf
        return food, conf
    return None


def _extract_pet(sentence: str) -> tuple[str, float] | None:
    if _is_question(sentence):
        return None
    patterns = (
        (
            re.compile(
                r"(?:mình|tôi)\s+(?:đang\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+|chú\s+|em\s+)?([^,.;!?]+)",
                re.IGNORECASE,
            ),
            0.92,
        ),
        (
            re.compile(
                r"thú cưng(?:\s+của\s+(?:mình|tôi))?\s*(?:là|:)\s*([^,.;!?]+)",
                re.IGNORECASE,
            ),
            0.92,
        ),
    )
    for pattern, base_conf in patterns:
        match = pattern.search(sentence)
        if not match:
            continue
        pet = re.split(r"\b(?:vì|để|nên|rất)\b", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
        pet = _clean_extracted_value(pet)
        if not pet or len(pet.split()) > 8:
            continue
        conf = 0.50 if _has_hedging(sentence) else base_conf
        return pet, conf
    return None


def _extract_interests(sentence: str) -> tuple[str, float] | None:
    if _is_question(sentence):
        return None
    if re.search(r"\bkhông thích\b", sentence, re.IGNORECASE):
        return None
    patterns = (
        re.compile(
            r"(?:mình|tôi)\s+(?:đang\s+)?(?:rất\s+)?quan tâm(?:\s+nhiều)?\s+(?:đến|tới)\s+([^.;!?]+)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:mình|tôi)\s+(?:vẫn\s+)?(?:rất\s+)?thích\s+"
            r"(?!(?:ăn|uống|cách|kiểu|tin này|câu trả lời|markdown|một|đi|ngồi)\b)([^.;!?]+)",
            re.IGNORECASE,
        ),
    )
    for pattern in patterns:
        match = pattern.search(sentence)
        if not match:
            continue
        raw = match.group(1)
        raw = re.split(r"\b(?:vì|nên|để|nhưng|khi|hơn là)\b", raw, maxsplit=1, flags=re.IGNORECASE)[0]
        # Exclude drink/food/style tail items when mixed into one sentence
        cleaned_items: list[str] = []
        for piece in re.split(r"[,;]|\bvà\b", raw):
            item = _clean_extracted_value(piece)
            if not item or len(item.split()) > 6:
                continue
            if re.search(
                r"cà phê|đồ uống|món ăn|yêu thích|cách giải thích|cách trình bày|trả lời|bullet",
                item,
                re.IGNORECASE,
            ):
                continue
            cleaned_items.append(item)
        if not cleaned_items:
            continue
        conf = 0.50 if _has_hedging(sentence) else 0.86
        return ", ".join(cleaned_items[:4]), conf
    return None


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract stable profile facts together with confidence scores in [0.0, 1.0].

    Bonus B1 support: callers can filter updates using `LabConfig.confidence_threshold`.
    """

    normalized = normalize_text(message)
    if not normalized:
        return {}

    extractors = (
        ("name", _extract_name),
        ("location", _extract_location),
        ("profession", _extract_profession),
        ("response_style", _extract_response_style),
        ("favorite_drink", _extract_favorite_drink),
        ("favorite_food", _extract_favorite_food),
        ("pet", _extract_pet),
        ("interests", _extract_interests),
    )

    results: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(normalized):
        if _is_question(sentence):
            continue
        for field_name, extractor in extractors:
            extracted = extractor(sentence)
            if extracted is None:
                continue
            value, conf = extracted
            prev = results.get(field_name)
            if field_name == "interests" and prev is not None:
                merged = _merge_comma_items(prev[0], value, max_items=6)
                results[field_name] = (merged, max(prev[1], conf))
            elif prev is None or conf >= prev[1]:
                results[field_name] = (value, conf)
    return results


def extract_profile_updates(
    message: str,
    min_confidence: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, str]:
    """Convert raw user text into stable profile facts above `min_confidence`."""

    scored = extract_profile_updates_with_confidence(message)
    return {k: v for k, (v, conf) in scored.items() if conf >= min_confidence}


def _parse_summary_facts(summary: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in (summary or "").splitlines():
        match = _SUMMARY_FACT_LINE_RE.match(line.strip())
        if not match:
            continue
        for part in match.group(1).split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                k = k.strip()
                v = v.strip()
                if k and v:
                    facts[k] = v
    return facts


def _parse_summary_notes(summary: str) -> list[str]:
    notes: list[str] = []
    for line in (summary or "").splitlines():
        s = line.strip()
        if s.startswith("- "):
            notes.append(s[2:].strip())
    return notes


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact, fact-preserving summary of older messages.

    Extracts and preserves stable user facts in a `[Facts]` header so repeated
    compactions do not lose earlier identity/preference facts, while bounding
    general conversation notes to at most `max_items` concise bullets.
    """

    if not messages:
        return ""

    facts: dict[str, str] = {}
    notes: list[str] = []
    seen_notes: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "summary":
            facts.update(_parse_summary_facts(content))
            for note in _parse_summary_notes(content):
                key = _norm_key(note)
                if key not in seen_notes:
                    seen_notes.add(key)
                    notes.append(note)
            continue

        if role == "user":
            extracted = extract_profile_updates(content)
            for k, v in extracted.items():
                if k == "interests" and k in facts:
                    facts[k] = _merge_comma_items(facts[k], v, max_items=4)
                else:
                    facts[k] = v

        snippet = content[:90].rstrip()
        if len(content) > 90:
            snippet += "..."
        entry = f"{role}: {snippet}"
        key = _norm_key(entry)
        if key not in seen_notes:
            seen_notes.add(key)
            notes.append(entry)

    lines: list[str] = []
    if facts:
        fact_pairs = "; ".join(f"{k}={v}" for k, v in facts.items())
        lines.append(f"[Facts] {fact_pairs}")

    limit = max(1, max_items)
    for note in notes[-limit:]:
        lines.append(f"- {note}")

    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads.

    Keeps the most recent `keep_messages` messages verbatim and compacts older
    history into a bounded, fact-preserving summary whenever total thread tokens
    exceed `threshold_tokens`.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _thread_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages = thread_state["messages"]
        total = estimate_tokens(summary)
        for msg in messages:  # type: ignore[union-attr]
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        keep = max(0, int(self.keep_messages))
        if self._thread_tokens(thread_state) > self.threshold_tokens and len(messages) > keep:
            if keep == 0:
                older = list(messages)
                recent: list[dict[str, str]] = []
            else:
                older = messages[:-keep]
                recent = messages[-keep:]

            prior_summary = str(thread_state["summary"])
            to_summarize: list[dict[str, str]] = []
            if prior_summary:
                to_summarize.append({"role": "summary", "content": prior_summary})
            to_summarize.extend(older)

            thread_state["summary"] = summarize_messages(to_summarize, max_items=4)
            thread_state["messages"] = recent
            thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread_state = self.state[thread_id]
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])


@dataclass
class MemoryDecayTracker:
    """Bonus B2: deterministic step-based memory decay controller.

    Tracks when each fact key was last reinforced (by turn step and frequency)
    and can prune stale unpinned facts after `max_age_steps` without reinforcement.
    """

    max_age_steps: int = 20
    pinned_fields: tuple[str, ...] = ("name", "location", "profession")
    min_mentions_to_protect: int = 3
    records: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)

    def record_updates(self, user_id: str, keys: list[str] | set[str], step: int) -> None:
        user_rec = self.records.setdefault(user_id, {})
        for key in keys:
            entry = user_rec.setdefault(key, {"last_step": step, "mentions": 0})
            entry["last_step"] = step
            entry["mentions"] += 1

    def stale_keys(self, user_id: str, current_step: int) -> list[str]:
        user_rec = self.records.get(user_id, {})
        stale: list[str] = []
        for key, meta in user_rec.items():
            if key in self.pinned_fields:
                continue
            if meta["mentions"] >= self.min_mentions_to_protect:
                continue
            if current_step - meta["last_step"] >= self.max_age_steps:
                stale.append(key)
        return stale

    def prune_store(self, store: UserProfileStore, user_id: str, current_step: int) -> list[str]:
        keys = self.stale_keys(user_id, current_step)
        if not keys:
            return []
        store.remove_facts(user_id, keys)
        user_rec = self.records.get(user_id, {})
        for key in keys:
            user_rec.pop(key, None)
        return keys
