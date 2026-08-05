"""
FAQ / RAG по локальному vault (Obsidian-style Markdown).

Текст-вопрос → поиск по vault → ответ строго из контекста (без выдумок).
PDF → обрабатывается отдельно в document_analysis / bot.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

log = logging.getLogger("bot.rag_faq")

DEFAULT_VAULT_DIR = Path(__file__).resolve().parent / "vault"

NOT_FOUND_MSG = (
    "К сожалению, в моей базе знаний нет точного ответа на этот вопрос. "
    "Попробуйте переформулировать или пришлите документ для анализа."
)

FAQ_SYSTEM_PROMPT = """Ты — эксперт проекта DocPulse.
Используй предоставленный CONTEXT из базы знаний для ответа о функциях, тарифах, командах и инструкции.

Правила:
1. Если CONTEXT содержит ответ — дай чёткий структурированный ответ списком (- ).
2. Не выдумывай тарифы, SLA и факты, которых нет в CONTEXT.
3. Если вопрос специфический, а в CONTEXT ничего релевантного нет — напиши ровно:
   «В текущей документации этот момент не освещен.»
4. Стиль: лаконично, по-русски, без воды. Markdown Telegram: *жирный*, списки "- ".
"""

_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9_]{2,}")
_STOP = {
    "и",
    "в",
    "во",
    "на",
    "по",
    "с",
    "со",
    "к",
    "ко",
    "о",
    "об",
    "от",
    "для",
    "это",
    "как",
    "что",
    "чем",
    "или",
    "а",
    "но",
    "же",
    "ли",
    "то",
    "не",
    "да",
    "нет",
    "мне",
    "меня",
    "мой",
    "моя",
    "моё",
    "ты",
    "вы",
    "ваш",
    "ваша",
    "the",
    "a",
    "an",
    "of",
    "to",
    "is",
    "are",
}


@dataclass(frozen=True)
class Chunk:
    source: str
    title: str
    text: str


class SupportsCallRaw(Protocol):
    def call_raw(self, system_prompt: str, user_text: str) -> str: ...


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOP]


def load_vault(vault_dir: Path | None = None) -> list[Chunk]:
    root = vault_dir or DEFAULT_VAULT_DIR
    if not root.is_dir():
        log.warning("Vault не найден: %s", root)
        return []

    chunks: list[Chunk] = []
    for path in sorted(root.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        title = path.stem
        for line in raw.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        # Делим по заголовкам ## для более точного retrieval
        parts = re.split(r"(?m)(?=^##\s+)", raw)
        for i, part in enumerate(parts):
            part = part.strip()
            if len(part) < 40:
                continue
            sub = title
            m = re.match(r"^##\s+(.+)$", part, re.MULTILINE)
            if m:
                sub = f"{title} / {m.group(1).strip()}"
            chunks.append(Chunk(source=path.name, title=sub, text=part))
        if not any(c.source == path.name for c in chunks):
            chunks.append(Chunk(source=path.name, title=title, text=raw))

    log.info("Vault: %d чанков из %s", len(chunks), root)
    return chunks


def score_chunk(query_tokens: list[str], chunk: Chunk) -> float:
    if not query_tokens:
        return 0.0
    hay = f"{chunk.title}\n{chunk.text}".lower()
    hay_tokens = set(_tokenize(hay))
    hits = sum(1 for t in query_tokens if t in hay_tokens or t in hay)
    # бонус за совпадение в заголовке
    title_l = chunk.title.lower()
    title_hits = sum(1 for t in query_tokens if t in title_l)
    return hits + title_hits * 1.5


def retrieve(
    question: str,
    chunks: list[Chunk] | None = None,
    *,
    top_k: int = 4,
    min_score: float = 1.5,
) -> list[Chunk]:
    pool = chunks if chunks is not None else load_vault()
    q_tokens = _tokenize(question)
    ranked = sorted(
        ((score_chunk(q_tokens, c), c) for c in pool),
        key=lambda x: x[0],
        reverse=True,
    )
    selected = [c for s, c in ranked if s >= min_score][:top_k]
    log.info(
        "RAG retrieve: q=%r tokens=%s hits=%d",
        question[:80],
        q_tokens[:12],
        len(selected),
    )
    return selected


def build_context(chunks: list[Chunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, 1):
        blocks.append(f"[{i}] Источник: {c.source} — {c.title}\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def _looks_like_not_found(text: str) -> bool:
    t = text.lower()
    return (
        "нет информации" in t
        or "нет точного ответа" in t
        or "не освещен" in t
        or "не найден" in t
        or NOT_FOUND_MSG[:40].lower() in t
    )


def answer_from_rag(
    question: str,
    client: SupportsCallRaw,
    *,
    vault_dir: Path | None = None,
    chunks: list[Chunk] | None = None,
) -> str:
    """Ответ строго по vault. Без релевантного контекста — NOT_FOUND_MSG."""
    q = (question or "").strip()
    if not q:
        return NOT_FOUND_MSG

    pool = chunks if chunks is not None else load_vault(vault_dir)
    hits = retrieve(q, pool)
    if not hits:
        return NOT_FOUND_MSG

    context = build_context(hits)
    user_payload = (
        f"Вопрос пользователя:\n{q}\n\n"
        f"CONTEXT (единственный разрешённый источник фактов):\n{context}\n\n"
        "Ответь по правилам системного промпта."
    )
    try:
        raw = client.call_raw(FAQ_SYSTEM_PROMPT, user_payload)
    except Exception as exc:
        log.exception("FAQ LLM error: %s", exc)
        return NOT_FOUND_MSG

    answer = (raw or "").strip()
    if not answer or _looks_like_not_found(answer):
        return NOT_FOUND_MSG
    return answer
