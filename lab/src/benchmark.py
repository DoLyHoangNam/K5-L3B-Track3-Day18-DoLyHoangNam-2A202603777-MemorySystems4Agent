from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config

_NO_INFO_RE = re.compile(r"\b(chưa có thông tin|không biết|chưa rõ)\b", re.IGNORECASE)


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0 / 0.5 / 1.0 depending on how many expected facts appear.

    Both `answer` and `expected` strings are Unicode NFC normalized and casefolded.
    Empty `expected` returns 0.0.
    """

    cleaned_expected = [_norm(item) for item in expected if _norm(item)]
    if not cleaned_expected:
        return 0.0

    norm_answer = _norm(answer)
    hits = sum(1 for item in cleaned_expected if item in norm_answer)
    if hits == len(cleaned_expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Transparent offline heuristic quality score in [0.0, 5.0].

    Formula:
    - Empty answer -> 0.0
    - Coverage component: 3.5 * recall_points(answer, expected)  (0.0 / 1.75 / 3.5)
    - Completeness component: +1.0 if len(stripped) >= 15 else +0.5
    - Groundedness component: +0.5 if recall > 0 and no inability phrase
      ("chưa có thông tin" / "không biết")
    Clamped to [0.0, 5.0]. Not a substitute for real LLM semantic evaluation.
    """

    clean = (answer or "").strip()
    if not clean:
        return 0.0

    recall = recall_points(clean, expected)
    score = recall * 3.5
    score += 1.0 if len(clean) >= 15 else 0.5
    if recall > 0.0 and not _NO_INFO_RE.search(clean):
        score += 0.5
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using the unified protocol."""

    del config  # Reserved for interface compatibility; agent already holds its isolated config.

    before_memory: dict[str, int] = {}
    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx + 1:02d}"))
        if user_id not in before_memory:
            before_memory[user_id] = int(agent.memory_file_size(user_id))

        train_thread = f"train::{conv_idx}::{conv_id}"
        all_threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"recall::{conv_idx}::{conv_id}::{q_idx}"
            all_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, str(item["question"]))
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(int(agent.token_usage(t)) for t in all_threads)
    prompt_tokens_processed = sum(int(agent.prompt_token_usage(t)) for t in all_threads)
    compactions = sum(int(agent.compaction_count(t)) for t in all_threads)
    memory_growth_bytes = sum(
        max(0, int(agent.memory_file_size(uid)) - before_size)
        for uid, before_size in before_memory.items()
    )
    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored Markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.2%}",
            f"{r.response_quality:.2f} / 5.00",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(title: str, dataset_path: Path, base_config: LabConfig) -> str:
    conversations = load_conversations(dataset_path)
    total_turns = sum(len(c.get("turns", [])) for c in conversations)
    total_recall = sum(len(c.get("recall_questions", [])) for c in conversations)

    rows: list[BenchmarkRow] = []
    for agent_name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix="memory_lab_") as tmp_dir:
            suite_config = replace(base_config, state_dir=Path(tmp_dir))
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(agent_name, agent, conversations, suite_config))

    header = (
        f"## {title}\n"
        f"Dataset: `{dataset_path.name}` "
        f"({len(conversations)} conversations, {total_turns} turns, {total_recall} recall questions)\n"
    )
    return header + "\n" + format_rows(rows)


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites offline."""

    config = load_config(Path(__file__).resolve().parents[2])
    standard_path = config.data_dir / "conversations.json"
    stress_path = config.data_dir / "advanced_long_context.json"

    print(_run_suite("Standard Benchmark", standard_path, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark", stress_path, config))


if __name__ == "__main__":
    main()
