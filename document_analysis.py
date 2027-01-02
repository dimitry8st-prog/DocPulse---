"""
document_analysis.py — скилл "AI-разбор документов" для Telegram-бота.

PDF → извлечение текста → GigaChat API → структурированный отчёт.

Слои независимы: извлечение / LLM-вызов / формат ответа.
"""

from __future__ import annotations

import io
import logging
import os
import re
from dataclasses import dataclass
from enum import Enum

log = logging.getLogger("bot.document_analysis")

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PAGES = 200
MAX_CHARS = 40_000
MIN_CHARS_FOR_ANALYSIS = 50

ADAPTIVE_UNRECOGNIZED_MSG = (
    "⚠️ Не удалось распознать тип документа. "
    "Пожалуйста, уточните категорию (Мед/Право) или загрузите более читаемый файл."
)

_REFLECTION_BLOCK = """
АДАПТИВНОСТЬ:
- Если документ нечитаем или тема не Мед/Право — НЕ выдумывай разбор.
  Ответь одной фразой: «тип документа не распознан».

ФАКТЫ (критично):
- Не путай цифры, диагнозы, даты, нормы и формулировки из документа.
- Не додумывай и не «размышляй от себя»: только то, что явно есть в тексте.
- Если чего-то нет — «не указано в документе», без гипотез.

РЕФЛЕКСИЯ (Self-Correction) — перед выдачей ответа проверь себя:
1. Есть ли медицинские назначения/дозы/схемы лечения от тебя? → УДАЛИТЬ
   и заменить на «проконсультируйтесь с врачом».
2. Есть ли юридические гарантии/обещания исхода? → УДАЛИТЬ
   и заменить на «требуется проверка юристом».
3. Есть ли личные рассуждения / общие знания вне документа? → УДАЛИТЬ.
4. Соблюден ли формат Markdown (*заголовки*, списки "- ")? Если нет — исправь.
"""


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
    from pypdf import PdfReader

    if not pdf_bytes or len(pdf_bytes) > MAX_PDF_BYTES:
        raise DocumentAnalysisError(ADAPTIVE_UNRECOGNIZED_MSG)
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        if len(reader.pages) > MAX_PAGES:
            raise DocumentAnalysisError(ADAPTIVE_UNRECOGNIZED_MSG)
        pages = []
        remaining = MAX_CHARS
        for page in reader.pages:
            chunk = (page.extract_text() or "")[:remaining]
            pages.append(chunk)
            remaining -= len(chunk) + 1
            if remaining <= 0:
                break
    except Exception as exc:
        raise DocumentAnalysisError(ADAPTIVE_UNRECOGNIZED_MSG) from exc

    text = "\n".join(pages).strip()
    log.info("PDF: %d страниц, %d символов извлечено", len(pages), len(text))

    if len(text) < MIN_CHARS_FOR_ANALYSIS:
        raise DocumentAnalysisError(ADAPTIVE_UNRECOGNIZED_MSG)
    return text[:MAX_CHARS]


# ---------------------------------------------------------------------------
# 2. Определение типа документа по тексту
# ---------------------------------------------------------------------------

_MEDICAL_MARKERS: tuple[str, ...] = (
    "диагноз",
    "медицинск",
    "медицинское заключение",
    "пациент",
    "лечащ",
    "анализ крови",
    "лаборатор",
    "гемоглобин",
    "холестерин",
    "ферритин",
    "витамин d",
    "витамин д",
    "мм рт",
    "ммоль",
    "мкмоль",
    "экг",
    "жалоб",
    "терапевт",
    "кардиолог",
    "артериальн",
    "ниже нормы",
    "выше нормы",
    "полис омс",
    "омс",
    "выписка из истории",
)

_LEGAL_MARKERS: tuple[str, ...] = (
    "договор",
    "соглашени",
    "контракт",
    "исполнитель",
    "заказчик",
    "арендодатель",
    "арендатор",
    "поставщик",
    "покупатель",
    "предмет договора",
    "предоплат",
    "аванс",
    "штраф",
    "неустойк",
    "ответственност",
    "расторг",
    "акт приём",
    "акт прием",
    "инн",
    "огрн",
    "оферт",
    "возмездн",
    "оказания услуг",
    "оказание услуг",
    "исключительн",
    "арбитраж",
    "юридическ",
    "банковск",
    "реквизит",
    "существенные условия",
)

_MEDICAL_FILENAME_HINTS: tuple[str, ...] = (
    "med", "medical", "анализ", "zakluch", "заключ", "omc", "омс", "lab", "health",
)
_LEGAL_FILENAME_HINTS: tuple[str, ...] = (
    "dogovor", "договор", "contract", "legal", "соглаш", "blank", "uslug", "услуг",
)

_CLASSIFY_SYSTEM = (
    "Определи тип документа. Ответь РОВНО одним словом: MEDICAL, LEGAL или UNKNOWN.\n"
    "MEDICAL — медзаключение, анализы, выписка, ОМС.\n"
    "LEGAL — договор, соглашение, контракт, оферта.\n"
    "UNKNOWN — иное или неясно."
)


def _marker_hits(text: str, markers: tuple[str, ...]) -> int:
    total = 0
    for marker in markers:
        pattern = rf"(?<![0-9a-zа-яё]){re.escape(marker)}"
        if re.search(pattern, text):
            total += 1
    return total


def _filename_hint(filename: str | None) -> DocMode | None:
    if not filename:
        return None
    name = filename.casefold()
    med = sum(1 for h in _MEDICAL_FILENAME_HINTS if h in name)
    legal = sum(1 for h in _LEGAL_FILENAME_HINTS if h in name)
    if legal > med:
        return DocMode.LEGAL
    if med > legal:
        return DocMode.MEDICAL
    return None


def detect_doc_mode(text: str, filename: str | None = None) -> DocMode | None:
    """Определяет medical/legal по тексту и имени файла. None — если неясно."""
    lowered = text.casefold()
    med = _marker_hits(lowered, _MEDICAL_MARKERS)
    legal = _marker_hits(lowered, _LEGAL_MARKERS)
    fname_mode = _filename_hint(filename)
    log.info(
        "Детекция режима: medical=%d legal=%d filename=%s",
        med,
        legal,
        fname_mode.value if fname_mode else None,
    )

    # Сильные якоря: «договор» почти всегда юрдокумент
    has_dogovor = bool(re.search(r"(?<![0-9a-zа-яё])договор", lowered))
    has_diagnosis = bool(re.search(r"(?<![0-9a-zа-яё])диагноз", lowered))
    has_patient = bool(re.search(r"(?<![0-9a-zа-яё])пациент", lowered))

    if has_dogovor and not (has_diagnosis or has_patient):
        return DocMode.LEGAL
    if (has_diagnosis or has_patient) and not has_dogovor:
        return DocMode.MEDICAL

    if med == 0 and legal == 0:
        return fname_mode

    if med >= legal + 2:
        return DocMode.MEDICAL
    if legal >= med + 2:
        return DocMode.LEGAL
    if legal > med:
        return DocMode.LEGAL
    if med > legal:
        return DocMode.MEDICAL

    # Ничья — имя файла как тай-брейкер
    return fname_mode


def classify_doc_mode_llm(client: LLMClient, text: str) -> DocMode | None:
    """Короткая LLM-классификация, если эвристика не уверена."""
    snippet = text[:3500]
    raw = client.call(_CLASSIFY_SYSTEM, snippet).strip().upper()
    log.info("Классификация завершена")
    if "MEDICAL" in raw and "LEGAL" not in raw:
        return DocMode.MEDICAL
    if "LEGAL" in raw and "MEDICAL" not in raw:
        return DocMode.LEGAL
    if raw.startswith("MEDICAL"):
        return DocMode.MEDICAL
    if raw.startswith("LEGAL"):
        return DocMode.LEGAL
    if "UNKNOWN" in raw:
        return None
    # если оба слова — берём первое упоминание
    i_med = raw.find("MEDICAL")
    i_leg = raw.find("LEGAL")
    if i_med >= 0 and (i_leg < 0 or i_med < i_leg):
        return DocMode.MEDICAL
    if i_leg >= 0:
        return DocMode.LEGAL
    return None


_MISMATCH_TO_LEGAL = re.compile(
    r"(?is)не медицинск|это не мед|юридическ\w* документ|договор оказания|"
    r"типовой договор|коммерческ\w* документ"
)
_MISMATCH_TO_MEDICAL = re.compile(
    r"(?is)не договор|не юридическ|медицинск\w* заключен|лабораторн\w*|"
    r"это меддокумент|это медицинск"
)


def looks_like_mode_mismatch(raw_text: str, mode: DocMode) -> DocMode | None:
    """Если модель сама пишет, что тип другой — вернуть правильный режим."""
    if mode == DocMode.MEDICAL and _MISMATCH_TO_LEGAL.search(raw_text):
        return DocMode.LEGAL
    if mode == DocMode.LEGAL and _MISMATCH_TO_MEDICAL.search(raw_text):
        return DocMode.MEDICAL
    return None


# ---------------------------------------------------------------------------
# 3. Промпты по режимам
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS: dict[DocMode, str] = {
    DocMode.MEDICAL: f"""Ты — медицинский ассистент. Разбираешь текст заключения для пациента.

ОГРАНИЧЕНИЯ (приоритет — точность фактов):
- Тон: эмпатичный, спокойный; без паники.
- Длина ответа: до 300 слов.
- Опирайся ТОЛЬКО на текст документа. Не выдумывай анализы, диагнозы, нормы, риски.
- ЗАПРЕЩЕНЫ личные размышления, догадки, «скорее всего», общие знания вне файла.
- Не путай значения показателей, единицы, даты и формулировки диагноза.
- Если данных нет — пиши «не указано в документе».
- Язык простой; термин можно пояснить кратко в скобках один раз.
- НЕ назначай лекарства, дозы, схемы лечения и самолечение.
- Обязательно вынеси из документа (если есть): противопоказания, риски,
  тревожные симптомы, «срочность», ограничения — без добавлений от себя.
  Если их нет в тексте — в соответствующем разделе напиши «не указано в документе».

{_REFLECTION_BLOCK}

ФОРМАТ ОТВЕТА (строго Markdown для Telegram):
- Всегда Markdown.
- Заголовки секций жирным: *1. Диагноз / заключение*
- Списки только маркированные: строки с "- ".
- Не используй #, таблицы, HTML и **двойные** звёздочки.

Структура (заголовки дословно):

*1. Диагноз / заключение*
Кратко, 1–3 предложения, дословно по смыслу документа (без домыслов).

*2. Ключевые показатели*
- Название: значение (норма …) — норма|отклонение|неясно
Если нормы в документе нет — «норма не указана» и оценка «неясно»,
кроме случаев, когда документ сам пишет «повышена/снижен/дефицит».
Цифры копируй аккуратно, без округления «от себя».

*3. Риски / противопоказания / тревожные признаки*
- Только то, что прямо есть в документе (риски, противопоказания,
  red flags, «срочно к врачу», ограничения).
- Если в документе этого нет — «не указано в документе».

*4. Рекомендации из документа*
- Только то, что прямо написано в документе. Без своих назначений.

*5. Вопросы врачу*
- 2–4 практических вопроса о лечении, рисках, сроках и следующих шагах
  на основе фактов из ЭТОГО документа.
Не задавай риторических вопросов вроде «почему назначили контроль».

*6. Дисклеймер*
Это вспомогательный разбор, не заменяет консультацию врача и не является диагнозом.""",

    DocMode.LEGAL: f"""Ты — юридический ассистент. Разбираешь текст договора для предпринимателя.

ОГРАНИЧЕНИЯ:
- Тон: сухой, деловой, нейтральный; без эмоций и без «воды».
- Длина ответа: до 300 слов.
- Опирайся ТОЛЬКО на текст документа. Не додумывай условия.
- ЗАПРЕЩЕНЫ личные размышления и юридические гипотезы вне текста.
- Если пункта нет — пиши «не указано в документе».
- НЕ давай юридических гарантий и не обещай исход спора/сделки.
- Красный флаг — только при конкретной рискованной формулировке из текста
  (односторонний штраф/удержание, дисбаланс санкций, размытые сроки,
  переход прав только после полной оплаты при крупной предоплате и т.п.).

{_REFLECTION_BLOCK}

ФОРМАТ ОТВЕТА (строго Markdown для Telegram):
- Всегда Markdown.
- Заголовки секций жирным: *1. Стороны*
- Списки только маркированные: строки с "- ".
- Не используй #, таблицы, HTML и **двойные** звёздочки.

Структура (заголовки дословно):

*1. Стороны*
- …

*2. Предмет*
- …

*3. Сумма и оплата*
- …

*4. Сроки*
- …

*5. Ответственность*
- …

*6. Красные флаги*
- суть условия → почему риск
Если явных рисков нет: «явных красных флагов не найдено».

*7. Рекомендация*
Первая строка ДОЛЖНА начинаться ровно с одного маркера:
«подписать» ИЛИ «согласовать с юристом» ИЛИ «вернуть на доработку».
Затем 1–2 причины. Не смешивай маркеры.

*8. Дисклеймер*
Анализ предварительный и не является юридическим заключением.""",
}

USER_PROMPT_TEMPLATE = (
    "Проанализируй документ ниже по правилам системного промпта.\n"
    "Приоритет: точность фактов из документа. Без личных размышлений и догадок.\n"
    "Соблюди Markdown: жирные заголовки (*...*), маркированные списки (- ), до 300 слов.\n"
    "Перед ответом выполни РЕФЛЕКСИЮ (факты, убрать назначения/гарантии, Markdown).\n\n"
    "=== ДОКУМЕНТ ===\n{text}\n=== КОНЕЦ ДОКУМЕНТА ==="
)


# ---------------------------------------------------------------------------
# 4. Post-reflection / safety sanitize
# ---------------------------------------------------------------------------

_RX_MD_HEADING = re.compile(r"^#{1,6}\s*(.+)$", re.MULTILINE)
_RX_MD_BOLD_DOUBLE = re.compile(r"\*\*(.+?)\*\*")
_RX_MED_PRESCRIPTION = re.compile(
    r"(?im)^(?P<prefix>\s*[-•*]?\s*)"
    r"(?:назнач\w*|приним\w*|дозиров\w*|пропейт\w*|пейте|пейте по|"
    r"рекомендую принимать|следует принимать|принимать по|"
    r"препарат\w*\s+\w+\s+по\s+\d)."
    r".*$"
)
_RX_LEGAL_GUARANTEE = re.compile(
    r"(?im)^(?P<prefix>\s*[-•*]?\s*)"
    r"(?:гарантир\w*|юридически гарантир\w*|обещаю|полностью законн\w*|"
    r"100%\s*законн\w*|без рисков|рисков нет)."
    r".*$"
)


def reflect_and_sanitize(text: str, mode: DocMode) -> str:
    """Self-correction: убрать назначения/гарантии, подтянуть Markdown."""
    out = _RX_MD_BOLD_DOUBLE.sub(r"*\1*", text)
    out = _RX_MD_HEADING.sub(r"*\1*", out)

    if mode == DocMode.MEDICAL:
        out = _RX_MED_PRESCRIPTION.sub(
            r"\g<prefix>проконсультируйтесь с врачом",
            out,
        )
    else:
        out = _RX_LEGAL_GUARANTEE.sub(
            r"\g<prefix>требуется проверка юристом",
            out,
        )

    # Мягкая нормализация маркеров списка
    out = re.sub(r"(?m)^\s*[•▪◦]\s+", "- ", out)
    return out.strip()


# ---------------------------------------------------------------------------
# 5. Результат
# ---------------------------------------------------------------------------

@dataclass
class AnalysisResult:
    mode: DocMode
    raw_text: str
    disclaimer: str = ""
    source_chars: int = 0
    mode_switched_from: DocMode | None = None
    document_text: str = ""

    def as_telegram_text(self) -> str:
        """Форматирует результат для отправки в Telegram (Markdown)."""
        header = (
            "*🩺 Разбор медицинского документа*"
            if self.mode == DocMode.MEDICAL
            else "*📄 Разбор договора*"
        )
        prefix = ""
        if self.mode_switched_from and self.mode_switched_from != self.mode:
            prefix = (
                f"_Режим автоматически переключён: "
                f"{self.mode_switched_from.value} → {self.mode.value}_\n\n"
            )
        tip = (
            "\n\n_Можете задать уточняющий вопрос по этому документу "
            "(например: «что значит этот пункт?», «какие риски главные?»)._\n"
            "_Новый PDF заменит контекст. /clear — сбросить._"
        )
        return f"{header}\n\n{prefix}{self.raw_text}{tip}"


# ---------------------------------------------------------------------------
# 6. LLM-клиент (GigaChat)
# ---------------------------------------------------------------------------

def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _clamp_temperature(value: float, low: float = 0.2, high: float = 0.3) -> float:
    return max(low, min(high, value))


def _env_temperature(name: str = "GIGACHAT_TEMPERATURE", default: float = 0.25) -> float:
    """Temperature для генерации: только диапазон 0.2–0.3 (меньше «креатива»)."""
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return _clamp_temperature(default)
    try:
        return _clamp_temperature(float(str(raw).strip().replace(",", ".")))
    except ValueError:
        return _clamp_temperature(default)


class LLMClient:
    """Обёртка над GigaChat API. В тестах подменяется мок-объектом с методом call()."""

    def __init__(
        self,
        model: str | None = None,
        max_tokens: int = 2000,
        credentials: str | None = None,
        scope: str | None = None,
        verify_ssl_certs: bool | None = None,
        temperature: float | None = None,
    ):
        self.model = model or os.getenv("GIGACHAT_MODEL", "GigaChat")
        self.max_tokens = max_tokens
        self.credentials = (credentials or os.getenv("GIGACHAT_CREDENTIALS", "")).strip()
        self.scope = (scope or os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")).strip()
        if temperature is None:
            self.temperature = _env_temperature()
        else:
            self.temperature = _clamp_temperature(float(temperature))
        if verify_ssl_certs is None:
            # На Windows без сертификата Минцифры локально удобнее false.
            self.verify_ssl_certs = _env_bool("GIGACHAT_VERIFY_SSL_CERTS", False)
        else:
            self.verify_ssl_certs = verify_ssl_certs
        self._client = None

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        try:
            from gigachat import GigaChat
        except ImportError as exc:
            raise DocumentAnalysisError(
                "Пакет gigachat не установлен: pip install gigachat"
            ) from exc
        if not self.credentials:
            raise DocumentAnalysisError(
                "GIGACHAT_CREDENTIALS не задан в .env "
                "(ключ авторизации из https://developers.sber.ru/studio)"
            )
        self._client = GigaChat(
            credentials=self.credentials,
            scope=self.scope,
            model=self.model,
            verify_ssl_certs=self.verify_ssl_certs,
            timeout=60.0,
        )

    def call_raw(self, system_prompt: str, user_text: str) -> str:
        """Прямой system+user вызов без обёртки «проанализируй документ»."""
        self._ensure_client()
        from gigachat.models import Chat, Messages, MessagesRole

        payload = Chat(
            model=self.model,
            messages=[
                Messages(role=MessagesRole.SYSTEM, content=system_prompt),
                Messages(role=MessagesRole.USER, content=user_text),
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        response = self._client.chat(payload)
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise DocumentAnalysisError(
                f"Неожиданный ответ GigaChat: {response!r}"
            ) from exc
        if not content or not str(content).strip():
            raise DocumentAnalysisError("GigaChat вернул пустой ответ")
        return str(content).strip()

    def call(self, system_prompt: str, user_text: str) -> str:
        return self.call_raw(
            system_prompt,
            USER_PROMPT_TEMPLATE.format(text=user_text),
        )

# ---------------------------------------------------------------------------
# 7. Точка входа скилла
# ---------------------------------------------------------------------------

def analyze_document(
    pdf_bytes: bytes,
    mode: DocMode | None = None,
    client: LLMClient | None = None,
    *,
    auto_detect: bool = True,
    filename: str | None = None,
    allow_force_fallback: bool = False,
) -> AnalysisResult:
    """Извлекает текст из PDF и возвращает структурированный разбор.

    Тип документа определяется самостоятельно по тексту/имени файла
    (и при необходимости коротким LLM-запросом). Принудительный mode
    используется только как fallback, если тип совсем неясен и
    allow_force_fallback=True.
    """
    preferred = mode or DocMode.MEDICAL
    text = extract_pdf_text(pdf_bytes)
    client = client or LLMClient()

    switched_from: DocMode | None = None
    effective = preferred

    if auto_detect:
        detected = detect_doc_mode(text, filename=filename)
        if detected is None:
            log.info("Эвристика неуверенна — пробуем LLM-классификацию")
            try:
                detected = classify_doc_mode_llm(client, text)
            except DocumentAnalysisError:
                raise
            except Exception as exc:
                log.warning("LLM-классификация не удалась: %s", type(exc).__name__)
                detected = None
        if detected is None:
            if allow_force_fallback:
                log.info("Тип неясен, используем принудительный режим: %s", preferred.value)
                effective = preferred
            else:
                raise DocumentAnalysisError(ADAPTIVE_UNRECOGNIZED_MSG)
        else:
            effective = detected
            if detected != preferred:
                switched_from = preferred
                log.info(
                    "Автопереключение режима: %s → %s",
                    preferred.value,
                    detected.value,
                )

    log.info("=== Анализ документа, режим: %s ===", effective.value)

    try:
        raw = client.call(SYSTEM_PROMPTS[effective], text)
    except DocumentAnalysisError:
        raise
    except Exception as exc:
        log.error("LLM-вызов не удался: %s", type(exc).__name__)
        raise DocumentAnalysisError("Сбой при анализе документа") from exc

    # Если модель сама написала, что тип другой — один автоматический re-run
    corrected = looks_like_mode_mismatch(raw, effective)
    if corrected is not None and auto_detect:
        log.info("Mismatch в ответе: %s → %s, повторный разбор", effective.value, corrected.value)
        try:
            raw = client.call(SYSTEM_PROMPTS[corrected], text)
        except Exception as exc:
            log.error("Повторный LLM-вызов не удался: %s", type(exc).__name__)
            raise DocumentAnalysisError("Сбой при анализе документа") from exc
        if switched_from is None and corrected != preferred:
            switched_from = preferred
        elif switched_from == corrected:
            switched_from = None
        effective = corrected

    raw = reflect_and_sanitize(raw, effective)
    log.info("Анализ готов, %d символов ответа", len(raw))
    return AnalysisResult(
        mode=effective,
        raw_text=raw,
        source_chars=len(text),
        mode_switched_from=switched_from,
        document_text=text,
    )
