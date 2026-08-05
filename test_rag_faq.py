"""Тесты FAQ/RAG по vault (без сети и без GigaChat)."""

from __future__ import annotations

from pathlib import Path

from rag_faq import (
    NOT_FOUND_MSG,
    Chunk,
    answer_from_rag,
    load_vault,
    retrieve,
)

ROOT = Path(__file__).resolve().parent
VAULT = ROOT / "vault"


class FakeLLM:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def call_raw(self, system_prompt: str, user_text: str) -> str:
        self.calls.append((system_prompt, user_text))
        return self.reply


def test_load_vault_has_chunks():
    chunks = load_vault(VAULT)
    assert len(chunks) >= 4
    sources = {c.source for c in chunks}
    assert "01_features.md" in sources
    assert "03_commands.md" in sources


def test_retrieve_finds_commands():
    chunks = load_vault(VAULT)
    hits = retrieve("какие команды есть у бота", chunks)
    assert hits
    assert any("command" in h.source or "Команд" in h.title or "команд" in h.text.lower() for h in hits)


def test_retrieve_miss_returns_empty():
    chunks = load_vault(VAULT)
    hits = retrieve("квантовая хромодинамика суперсимметрия xyz123", chunks, min_score=2.0)
    assert hits == []


def test_answer_no_hits_returns_not_found():
    empty: list[Chunk] = []
    out = answer_from_rag("что угодно", FakeLLM("не должен вызваться"), chunks=empty)
    assert out == NOT_FOUND_MSG


def test_answer_uses_context_only():
    chunks = load_vault(VAULT)
    llm = FakeLLM(
        "- PDF → AI-разбор документов\n"
        "- текст → FAQ по базе знаний"
    )
    out = answer_from_rag("что умеет бот", llm, chunks=chunks)
    assert "PDF" in out or "FAQ" in out
    assert llm.calls
    system, user = llm.calls[0]
    assert "CONTEXT" in system or "базы знаний" in system.lower()
    assert "CONTEXT" in user


def test_answer_llm_says_not_found_normalized():
    chunks = load_vault(VAULT)
    llm = FakeLLM("В текущей документации этот момент не освещен.")
    out = answer_from_rag("как пользоваться", llm, chunks=chunks)
    assert out == NOT_FOUND_MSG
