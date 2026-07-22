"""
document_analysis.py — скилл "AI-разбор документов" для Telegram-бота.

Расширяет существующего бота (python_bot_05_11_25) новой возможностью:
пользователь присылает PDF (медицинское заключение или договор) — бот
извлекает текст и возвращает структурированный разбор через LLM.

Дизайн повторяет паттерны моего бота: явное логирование, конфиг через
переменные окружения, чистое разделение "извлечение / LLM-вызов / формат
ответа" — каждый слой можно тестировать и менять независимо.

Использование в хендлере aiogram (пример):

    from document_analysis import analyze_document, DocMode

    @router.message(F.document)
    async def handle_document(message: Message):
        pdf_bytes = await bot.download(message.document)
        result = analyze_document(pdf_bytes.read(), mode=DocMode.MEDICAL)
        await message.answer(result.as_telegram_text())

Ленивый импорт LLM-клиента: модуль импортируется и тестируется без
anthropic/gigachat SDK и без сети — реальный вызов включается на неделе 2
плана (см. LLMClient.call).
"""

from __future__ import annotations

import io
import logging
import os
import re
from dataclasses import dataclass, field
from enum import Enum

log = logging.getLogger("bot.document_analysis")

MAX_CHARS = 40_000          # защита от гигантских PDF
MIN_CHARS_FOR_ANALYSIS = 50  # меньше — считаем документ пустым/нечитаемым


class DocMode(str, Enum):
    """Режим разбора: определяет системный промпт и структуру отчёта."""
    MEDICAL = "medical"
    LEGAL = "legal"


class DocumentAnalysisError(RuntimeError):
    """Базовая ошибка скилла — извлечение, пустой документ, сбой LLM."""


# ---------------------------------------------------------------------------
# 1. Извлечение текста
# ---------------------------------------------------------------------------

def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Извлекает текст из PDF (in-memory, без временных файлов на диске)."""
    from pypdf import PdfReader  # ленивый импорт, как в Life OS pdf_extractor

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        raise DocumentAnalysisError(f"Не удалось открыть PDF: {exc}") from exc

    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n".join(pages).strip()
    log.info("PDF: %d страниц, %d символов извлечено", len(pages), len(text))

    if len(text) < MIN_CHARS_FOR_ANALYSIS:
        raise DocumentAnalysisError(
            "Документ пуст или нечитаем (возможно, скан без OCR-слоя). "
            "Роадмап: добавить OCR для сканов на неделе 2."
        )
    return text[:MAX_CHARS]


# ---------------------------------------------------------------------------
# 2. Промпты по режимам
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS: dict[DocMode, str] = {
    DocMode.MEDICAL: """Ты — ассистент врача с большим клиническим опытом.
Проанализируй приложенное медицинское заключение и структурированно выдели:
1. Диагноз / заключение
2. Ключевые показатели и находки (что отклоняется от нормы)
3. Рекомендации из документа
4. Вопросы, которые стоит уточнить у лечащего врача

Пиши простым языком, понятным пациенту, но не теряя точности терминов.
ВСЕГДА добавляй дисклеймер: это вспомогательный разбор, не заменяет
консультацию врача и не является диагнозом.""",

    DocMode.LEGAL: """Ты — юридический ассистент с опытом в коммерческом праве.
Проанализируй приложенный текст договора. Выдели структурированно:
1. Стороны сделки
2. Предмет договора
3. Сумма и порядок оплаты
4. Сроки исполнения
5. Ответственность сторон

Найди "красные флаги": односторонние штрафы, передачу прав безвозмездно,
двусмысленные формулировки.

Дай итоговую рекомендацию: подписать / согласовать с юристом / вернуть
на доработку. ВСЕГДА добавляй дисклеймер: анализ предварительный, не
является юридическим заключением.""",
}


# ---------------------------------------------------------------------------
# 3. Результат
# ---------------------------------------------------------------------------

@dataclass
class AnalysisResult:
    mode: DocMode
    raw_text: str                 # ответ модели как есть
    disclaimer: str = ""
    source_chars: int = 0

    def as_telegram_text(self) -> str:
        """Форматирует результат для отправки в Telegram (Markdown)."""
        header = "🩺 Разбор медицинского документа" if self.mode == DocMode.MEDICAL \
            else "📄 Разбор договора"
        return f"*{header}*\n\n{self.raw_text}"


# ---------------------------------------------------------------------------
# 4. LLM-клиент (ленивый, подключается на неделе 2)
# ---------------------------------------------------------------------------

class LLMClient:
    """Обёртка над Claude API. В тестах подменяется мок-объектом с методом call()."""

    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 2000):
        self.model = model
        self.max_tokens = max_tokens
        self._client = None

    def call(self, system_prompt: str, user_text: str) -> str:
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise DocumentAnalysisError(
                    "Пакет anthropic не установлен: pip install anthropic"
                ) from exc
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise DocumentAnalysisError("ANTHROPIC_API_KEY не задан в .env")
            self._client = anthropic.Anthropic()

        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_text}],
        )
        return "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )


# ---------------------------------------------------------------------------
# 5. Точка входа скилла
# ---------------------------------------------------------------------------

def analyze_document(pdf_bytes: bytes, mode: DocMode,
                     client: LLMClient | None = None) -> AnalysisResult:
    """Извлекает текст из PDF и возвращает структурированный разбор.

    Никогда не бросает исключение наружу из-за сбоя LLM — оборачивает
    в DocumentAnalysisError с понятным сообщением (правило проекта: ошибки
    логируются, а не роняют бота).
    """
    log.info("=== Анализ документа, режим: %s ===", mode.value)
    text = extract_pdf_text(pdf_bytes)

    client = client or LLMClient()
    system_prompt = SYSTEM_PROMPTS[mode]
    try:
        raw = client.call(system_prompt, text)
    except DocumentAnalysisError:
        raise
    except Exception as exc:
        log.error("LLM-вызов не удался: %s", exc)
        raise DocumentAnalysisError(f"Сбой при анализе документа: {exc}") from exc

    log.info("Анализ готов, %d символов ответа", len(raw))
    return AnalysisResult(mode=mode, raw_text=raw, source_chars=len(text))
