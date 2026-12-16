"""
Follow-up Q&A по уже загруженному документу (после первичного разбора).

Ответы строго по тексту файла пользователя — без выдумок и без RAG.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

from document_analysis import DocMode

log = logging.getLogger("bot.followup_qa")

NOT_IN_DOC_MSG = (
    "В загруженном вами документе эта информация отсутствует / не детализирована."
)

FOLLOWUP_SYSTEM_PROMPT = """Ты — персональный аналитический ассистент DocPulse.
Пользователь уже загрузил документ (медицинский или юридический). Ниже — текст ЭТОГО файла.
Пользователь задаёт уточняющий вопрос по ЭТОМУ конкретному документу.

STRICT RULES:
1. ПРИВЯЗКА К ДОКУМЕНТУ
   - Отвечай ТОЛЬКО на основе текста загруженного файла (DOCUMENT).
   - Не используй общие знания из интернета, если они противоречат тексту файла.
   - Если спрашивают про термин/пункт — найди формулировку в документе и объясни простыми словами.
   - ЗАПРЕЩЕНЫ личные размышления, догадки, «скорее всего», гипотезы вне файла.
   - Не путай цифры, даты, диагнозы и формулировки из документа.

2. АНАЛИТИЧЕСКИЙ ПОДХОД
   - Не просто цитируй — интерпретируй строго в рамках текста.
   - Про риски / противопоказания / тревожные признаки: только если они есть в документе.
   - Про «что делать»: рекомендация только на фактах из документа (со ссылкой на пункт/раздел, если есть).

3. ЕСЛИ ИНФОРМАЦИИ НЕТ В ФАЙЛЕ
   - Напиши ровно: «В загруженном вами документе эта информация отсутствует / не детализирована.»
   - Не выдумывай факты.

4. СТИЛЬ
   - Тон: профессиональный, поддерживающий, экспертный.
   - Краткие абзацы, списки (- ), *жирный* для ключевых терминов.
   - Язык: русский. Markdown для Telegram.
"""


@dataclass
class DocSession:
    filename: str
    mode: DocMode
    document_text: str
    analysis_preview: str = ""


class SupportsCallRaw(Protocol):
    def call_raw(self, system_prompt: str, user_text: str) -> str: ...


def answer_followup(
    question: str,
    session: DocSession,
    client: SupportsCallRaw,
    *,
    max_doc_chars: int = 40_000,
) -> str:
    q = (question or "").strip()
    if not q:
        return NOT_IN_DOC_MSG

    doc = (session.document_text or "").strip()
    if not doc:
        return NOT_IN_DOC_MSG

    doc = doc[:max_doc_chars]
    preview = (session.analysis_preview or "").strip()[:1500]
    preview_block = (
        f"\nКраткий первичный разбор (для ориентира, приоритет у DOCUMENT):\n{preview}\n"
        if preview
        else ""
    )

    user_payload = (
        f"Режим документа: {session.mode.value}\n"
        f"Имя файла: {session.filename or 'без имени'}\n"
        f"{preview_block}\n"
        f"=== DOCUMENT ===\n{doc}\n=== КОНЕЦ DOCUMENT ===\n\n"
        f"Уточняющий вопрос пользователя:\n{q}\n\n"
        "Ответь по STRICT RULES."
    )

    try:
        raw = client.call_raw(FOLLOWUP_SYSTEM_PROMPT, user_payload)
    except Exception as exc:
        log.error("Follow-up LLM error: %s", type(exc).__name__)
        return NOT_IN_DOC_MSG

    answer = (raw or "").strip()
    return answer or NOT_IN_DOC_MSG
