from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates_with_confidence,
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated LabConfig inside `tmp_path` with a low compact threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read, updated once via edit, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")

    # Missing user returns empty text and 0 bytes.
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    # Write creates file on disk under user's own directory.
    path_a = store.write_text("alice", "Nơi ở: Đà Nẵng\nGhi chú: Đà Nẵng rất đẹp\n")
    store.write_text("bob", "Nơi ở: Hải Phòng\n")
    assert path_a.exists() and path_a.name == "User.md"
    assert store.file_size("alice") == len(store.read_text("alice").encode("utf-8"))

    # Edit replaces only the first occurrence and returns True.
    assert store.edit_text("alice", "Đà Nẵng", "Huế") is True
    updated = store.read_text("alice")
    assert "Nơi ở: Huế" in updated
    assert "Ghi chú: Đà Nẵng rất đẹp" in updated

    # Missing search target returns False without mutating content.
    assert store.edit_text("alice", "không-tồn-tại", "X") is False
    assert store.read_text("bob") == "Nơi ở: Hải Phòng\n"

    # Path traversal is rejected or safely contained.
    with pytest.raises(ValueError):
        store.path_for("../../etc/passwd")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and early facts."""

    del tmp_path
    manager = CompactMemoryManager(threshold_tokens=90, keep_messages=2)
    manager.append("thread-long", "user", "Mình tên là Minh Thư.")
    for idx in range(10):
        manager.append(
            "thread-long",
            "user",
            f"Đoạn hội thoại kiểm tra bộ nhớ nén dài lần thứ {idx}. " * 10,
        )
    manager.append("thread-long", "user", "Tin nhắn gần nhất 1")
    manager.append("thread-long", "assistant", "Tin nhắn gần nhất 2")

    ctx = manager.context("thread-long")
    assert manager.compaction_count("thread-long") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread-long")
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip() != ""
    assert "minh thư" in _norm(ctx["summary"])
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất 1"},
        {"role": "assistant", "content": "Tin nhắn gần nhất 2"},
    ]

    # Another thread remains untouched.
    manager.append("thread-short", "user", "Xin chào")
    assert manager.compaction_count("thread-short") == 0
    assert manager.context("thread-short")["summary"] == ""


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new threads and restarts while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Hoàng Nam. Mình đang sống ở Quy Nhơn và làm data engineer."
    baseline.reply("student_1", "session_1", intro)
    advanced.reply("student_1", "session_1", intro)

    # Same thread: Baseline still remembers.
    base_same = _norm(baseline.reply("student_1", "session_1", "Mình tên gì?")["response"])
    assert "hoàng nam" in base_same

    # Fresh thread: Baseline forgets and creates no profile file.
    base_new = _norm(baseline.reply("student_1", "session_2", "Mình tên gì và ở đâu?")["response"])
    assert "hoàng nam" not in base_new and "quy nhơn" not in base_new
    assert baseline.memory_file_size("student_1") == 0

    # New AdvancedAgent instance on same state_dir recalls from persisted User.md.
    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_new = _norm(
        restarted.reply(
            "student_1",
            "session_2",
            "Mình tên gì, đang ở đâu và làm nghề gì?",
        )["response"]
    )
    assert "hoàng nam" in adv_new
    assert "quy nhơn" in adv_new
    assert "data engineer" in adv_new
    assert restarted.memory_file_size("student_1") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt tokens processed by Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(25):
        turn = (
            f"Lượt {idx}: Phân tích kiến trúc agent và trade-off giữa chi phí ngữ cảnh với độ chính xác recall. "
            * 6
        )
        baseline.reply("long_user", "stress_thread", turn)
        advanced.reply("long_user", "stress_thread", turn)

    assert advanced.compaction_count("stress_thread") > 0
    assert baseline.compaction_count("stress_thread") == 0
    assert 0 < advanced.prompt_token_usage("stress_thread") < baseline.prompt_token_usage("stress_thread")


def test_unseen_correction_noise_and_user_isolation(tmp_path: Path) -> None:
    """Extra case outside dataset: unseen user names, locations, corrections, and noise."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("u_bao", "t1", "Mình tên là Quốc Bảo. Mình đang sống ở Cần Thơ và làm QA engineer.")
    agent.reply("u_bao", "t1", "Mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Vũng Tàu.")
    agent.reply("u_bao", "t1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("u_bao", "t1", "Product designer chỉ là câu đùa, nghề của mình vẫn là QA engineer.")
    agent.reply("u_bao", "t2", "Mình có sống ở Cần Thơ không?")

    agent.reply("u_my", "t1", "Mình tên là Thảo My. Mình đang sống ở Đà Lạt.")

    ans_bao = _norm(agent.reply("u_bao", "t3", "Tên mình, nơi ở hiện tại và nghề nghiệp là gì?")["response"])
    assert "quốc bảo" in ans_bao and "vũng tàu" in ans_bao and "qa engineer" in ans_bao
    assert "cần thơ" not in ans_bao and "tokyo" not in ans_bao and "product designer" not in ans_bao
    assert "thảo my" not in ans_bao and "đà lạt" not in ans_bao


def test_bonus_b1_confidence_threshold_filtering(tmp_path: Path) -> None:
    """Bonus B1: verify confidence threshold blocks uncertain/hedged facts while keeping clear facts."""

    hedged_msg = "Có thể mình đang ở Hải Phòng và hình như mình thích uống trà đào."
    clear_msg = "Mình đang sống ở Đà Lạt. Đồ uống yêu thích là trà sen."

    scored_hedged = extract_profile_updates_with_confidence(hedged_msg)
    scored_clear = extract_profile_updates_with_confidence(clear_msg)
    assert scored_hedged["location"][1] < 0.7
    assert scored_clear["location"][1] >= 0.7

    # High threshold (0.7): hedged facts are ignored, clear facts are persisted.
    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    strict_agent.reply("u_conf", "t1", clear_msg)
    strict_agent.reply("u_conf", "t2", hedged_msg)
    strict_facts = strict_agent.profile_store.read_facts("u_conf")
    assert strict_facts["location"] == "Đà Lạt"
    assert strict_facts["favorite_drink"] == "trà sen"

    # Permissive threshold (0.4): hedged facts ARE accepted and overwrite prior values.
    loose_cfg = replace(make_config(tmp_path / "loose"), confidence_threshold=0.4)
    loose_agent = AdvancedAgent(loose_cfg, force_offline=True)
    loose_agent.reply("u_conf", "t1", clear_msg)
    loose_agent.reply("u_conf", "t2", hedged_msg)
    loose_facts = loose_agent.profile_store.read_facts("u_conf")
    assert loose_facts["location"] == "Hải Phòng"
    assert loose_facts["favorite_drink"] == "trà đào"


def test_bonus_b2_controlled_memory_decay(tmp_path: Path) -> None:
    """Bonus B2: deterministic step-based decay prunes stale unpinned facts while keeping pinned/reinforced ones."""

    # Agent without decay retains all facts.
    no_decay_cfg = make_config(tmp_path / "no_decay")
    stable_agent = AdvancedAgent(no_decay_cfg, force_offline=True)

    # Agent with decay_max_age_steps=5 prunes unpinned, non-reinforced facts after 5 turns.
    decay_cfg = make_config(tmp_path / "with_decay")
    decay_agent = AdvancedAgent(decay_cfg, force_offline=True, decay_max_age_steps=5)

    turns = [
        "Mình tên là Minh Quân. Mình đang sống ở Huế. Món ăn yêu thích là bún bò.",
        "Đồ uống yêu thích là trà xanh.",
        "Mình vẫn uống trà xanh mỗi sáng.",
        "Đồ uống yêu thích là trà xanh.",
        "Hôm nay trời mát mẻ.",
        "Mình đang ôn tập hệ thống bộ nhớ cho agent.",
        "Tiếp tục thử nghiệm thêm một lượt nữa.",
    ]
    for idx, text in enumerate(turns):
        stable_agent.reply("u_decay", f"t{idx}", text)
        decay_agent.reply("u_decay", f"t{idx}", text)

    stable_facts = stable_agent.profile_store.read_facts("u_decay")
    decayed_facts = decay_agent.profile_store.read_facts("u_decay")

    # Without decay: bún bò is still remembered.
    assert stable_facts.get("favorite_food") == "bún bò"

    # With decay: pinned fields (name, location) and frequently reinforced fact (favorite_drink >= 3)
    # survive, while single-mention unpinned favorite_food is pruned and profile shrinks.
    assert decayed_facts.get("name") == "Minh Quân"
    assert decayed_facts.get("location") == "Huế"
    assert decayed_facts.get("favorite_drink") == "trà xanh"
    assert "favorite_food" not in decayed_facts
    assert decay_agent.memory_file_size("u_decay") < stable_agent.memory_file_size("u_decay")
    assert estimate_tokens(decay_agent.profile_store.read_text("u_decay")) < estimate_tokens(
        stable_agent.profile_store.read_text("u_decay")
    )
