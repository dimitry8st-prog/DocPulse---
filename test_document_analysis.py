"""Тесты document_analysis.py — без сети и без GigaChat SDK (мок-клиент)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from document_analysis import (
    AnalysisResult, DocMode, DocumentAnalysisError, LLMClient,
    analyze_document, detect_doc_mode, extract_pdf_text,
)


class FakeLLM:
    """Мок LLMClient: возвращает заданный ответ или бросает ошибку."""

    def __init__(self, reply: str | None = None, fail: bool = False):
        self.reply = reply or "Разбор готов."
        self.fail = fail
        self.calls = 0

    def call(self, system_prompt, user_text):
        self.calls += 1
        if self.fail:
            raise RuntimeError("LLM API упал")
        return self.reply


def make_pdf_bytes(text: str) -> bytes:
    """Генерирует минимальный валидный PDF с заданным текстом (без сети)."""
    from pypdf import PdfWriter
    import io as _io

    # pypdf не пишет текст напрямую без reportlab — используем чистый PDF
    # с текстовым потоком вручную для теста извлечения.
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = _io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


# --- extract_pdf_text ---

def test_extract_pdf_text_empty_page_raises():
    from document_analysis import ADAPTIVE_UNRECOGNIZED_MSG
    pdf_bytes = make_pdf_bytes("")
    with pytest.raises(DocumentAnalysisError, match="Не удалось распознать"):
        extract_pdf_text(pdf_bytes)


def test_extract_pdf_text_invalid_bytes_raises():
    with pytest.raises(DocumentAnalysisError, match="Не удалось распознать"):
        extract_pdf_text(b"not a pdf at all")


def test_extract_pdf_text_truncates_long_text(monkeypatch):
    long_text = "а" * 100_000

    class FakePage:
        def extract_text(self):
            return long_text

    class FakeReader:
        def __init__(self, *_a, **_kw):
            self.pages = [FakePage()]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    text = extract_pdf_text(b"irrelevant")
    assert len(text) == 40_000  # MAX_CHARS


# --- analyze_document: happy path ---

def test_analyze_document_medical_mode(monkeypatch):
    class FakePage:
        def extract_text(self):
            return "Пациент: Иван. Диагноз: норма. Лабораторные показатели в норме." * 3

    class FakeReader:
        def __init__(self, *_a, **_kw):
            self.pages = [FakePage()]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    fake_llm = FakeLLM(reply="*1. Диагноз / заключение*\n- норма")
    result = analyze_document(b"pdf", DocMode.MEDICAL, client=fake_llm)

    assert isinstance(result, AnalysisResult)
    assert result.mode == DocMode.MEDICAL
    assert fake_llm.calls == 1
    assert "Диагноз" in result.raw_text
    assert "🩺" in result.as_telegram_text()


def test_analyze_document_legal_mode(monkeypatch):
    class FakePage:
        def extract_text(self):
            return "Договор между исполнителем и заказчиком о поставке товара." * 3

    class FakeReader:
        def __init__(self, *_a, **_kw):
            self.pages = [FakePage()]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    fake_llm = FakeLLM(reply="*1. Стороны*\n- А, Б\n*6. Красные флаги*\n- нет")
    result = analyze_document(b"pdf", DocMode.LEGAL, client=fake_llm)

    assert result.mode == DocMode.LEGAL
    assert "📄" in result.as_telegram_text()


def test_analyze_document_auto_switches_medical_to_legal(monkeypatch):
    class FakePage:
        def extract_text(self):
            return (
                "Договор возмездного оказания услуг. Исполнитель и заказчик. "
                "Предоплата, штраф, ответственность сторон, акт приёмки."
            ) * 2

    class FakeReader:
        def __init__(self, *_a, **_kw):
            self.pages = [FakePage()]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    fake_llm = FakeLLM(reply="1. Стороны: А, Б\n7. Рекомендация\nсогласовать с юристом")
    result = analyze_document(b"pdf", DocMode.MEDICAL, client=fake_llm)

    assert result.mode == DocMode.LEGAL
    assert result.mode_switched_from == DocMode.MEDICAL
    assert "переключён" in result.as_telegram_text()
    assert "📄" in result.as_telegram_text()


def test_analyze_document_ambiguous_raises_adaptive(monkeypatch):
    from document_analysis import ADAPTIVE_UNRECOGNIZED_MSG

    class FakePage:
        def extract_text(self):
            return "Просто длинный нейтральный текст без маркеров типа документа. " * 5

    class FakeReader:
        def __init__(self, *_a, **_kw):
            self.pages = [FakePage()]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    fake_llm = FakeLLM(reply="ok")
    with pytest.raises(DocumentAnalysisError, match="Не удалось распознать"):
        analyze_document(b"pdf", DocMode.LEGAL, client=fake_llm, auto_detect=True)
    # 1 вызов — короткая LLM-классификация, затем отказ без полного разбора
    assert fake_llm.calls == 1
    assert "Мед/Право" in ADAPTIVE_UNRECOGNIZED_MSG


def test_analyze_document_force_mode_skips_detect(monkeypatch):
    class FakePage:
        def extract_text(self):
            return "Просто длинный нейтральный текст без маркеров типа документа. " * 5

    class FakeReader:
        def __init__(self, *_a, **_kw):
            self.pages = [FakePage()]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    fake_llm = FakeLLM(reply="*1. Стороны*\n- А и Б")
    result = analyze_document(
        b"pdf",
        DocMode.LEGAL,
        client=fake_llm,
        auto_detect=True,
        allow_force_fallback=True,
    )
    # эвристика None → LLM classify; FakeLLM вернёт не MEDICAL/LEGAL → fallback на LEGAL
    assert result.mode == DocMode.LEGAL
    assert fake_llm.calls >= 1


def test_detect_dogovor_not_confused_with_zaklyuchenie():
    # раньше «заключение договора» ложно давало medical из‑за маркера «заключени»
    text = (
        "Договор оказания услуг. По заключении договора исполнитель и заказчик "
        "подписывают акт. Предоплата, штраф, ответственность сторон."
    )
    assert detect_doc_mode(text) == DocMode.LEGAL
    assert detect_doc_mode(text, filename="Dogovor_okazaniya_uslug-Blank.pdf") == DocMode.LEGAL


def test_detect_by_filename_when_text_weak():
    assert detect_doc_mode("стр. 1 содержание отсутствует полностью здесь", filename="omc.pdf") == DocMode.MEDICAL
    assert detect_doc_mode(
        "стр. 1 содержание отсутствует полностью здесь",
        filename="Dogovor_okazaniya_uslug-Blank.pdf",
    ) == DocMode.LEGAL


def test_detect_doc_mode_samples():
    med = Path("samples/med_zakluchenie.pdf")
    legal = Path("samples/dogovor_uslugi.pdf")
    if med.is_file():
        assert detect_doc_mode(extract_pdf_text(med.read_bytes())) == DocMode.MEDICAL
    if legal.is_file():
        assert detect_doc_mode(extract_pdf_text(legal.read_bytes())) == DocMode.LEGAL


def test_mismatch_retries_as_legal(monkeypatch):
    class FakePage:
        def extract_text(self):
            return "Пациент тест. Диагноз отсутствует в форме." * 2

    class FakeReader:
        def __init__(self, *_a, **_kw):
            self.pages = [FakePage()]

    class SwitchingLLM:
        def __init__(self):
            self.calls = 0

        def call(self, system_prompt, user_text):
            self.calls += 1
            if self.calls == 1:
                return "⚠️ Это не медицинский документ. Вы прислали типовой договор оказания услуг."
            return "*1. Стороны*\n- Исполнитель и Заказчик\n*7. Рекомендация*\nсогласовать с юристом"

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    llm = SwitchingLLM()
    result = analyze_document(b"pdf", DocMode.MEDICAL, client=llm, auto_detect=True)
    assert result.mode == DocMode.LEGAL
    assert llm.calls == 2
    assert "📄" in result.as_telegram_text()


def test_reflect_and_sanitize_medical_and_legal():
    from document_analysis import reflect_and_sanitize

    med = reflect_and_sanitize(
        "## Диагноз\n- Назначьте препарат X по 1 таблетке\n**Важно**",
        DocMode.MEDICAL,
    )
    assert "*Диагноз*" in med
    assert "проконсультируйтесь с врачом" in med.casefold()
    assert "**" not in med

    legal = reflect_and_sanitize(
        "- Гарантирую полную законность сделки\n## Итог",
        DocMode.LEGAL,
    )
    assert "требуется проверка юристом" in legal.casefold()
    assert "*Итог*" in legal


# --- ошибки не роняют процесс, а оборачиваются ---

def test_analyze_document_llm_failure_wrapped(monkeypatch):
    class FakePage:
        def extract_text(self):
            return "Пациент: тест. Диагноз: наблюдение. Лабораторные данные в пределах." * 3

    class FakeReader:
        def __init__(self, *_a, **_kw):
            self.pages = [FakePage()]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    fake_llm = FakeLLM(fail=True)
    with pytest.raises(DocumentAnalysisError):
        analyze_document(b"pdf", DocMode.MEDICAL, client=fake_llm)


def test_analyze_document_empty_pdf_raises_before_llm_call(monkeypatch):
    class FakePage:
        def extract_text(self):
            return ""

    class FakeReader:
        def __init__(self, *_a, **_kw):
            self.pages = [FakePage()]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    fake_llm = FakeLLM()
    with pytest.raises(DocumentAnalysisError):
        analyze_document(b"pdf", DocMode.MEDICAL, client=fake_llm)
    assert fake_llm.calls == 0  # до LLM дело не дошло — деньги/токены не потрачены


# --- LLMClient без ключа/пакета ---

def test_llm_client_without_env_key_raises(monkeypatch):
    monkeypatch.delenv("GIGACHAT_CREDENTIALS", raising=False)
    client = LLMClient(credentials="")
    with pytest.raises(DocumentAnalysisError):
        client.call("system", "user text")


# --- режимы промптов существуют для обоих enum-значений ---

def test_both_modes_have_prompts():
    from document_analysis import SYSTEM_PROMPTS
    assert DocMode.MEDICAL in SYSTEM_PROMPTS
    assert DocMode.LEGAL in SYSTEM_PROMPTS
    med = SYSTEM_PROMPTS[DocMode.MEDICAL].lower()
    legal = SYSTEM_PROMPTS[DocMode.LEGAL].lower()
    assert "дисклеймер" in med
    assert "дисклеймер" in legal
    assert "только на текст" in med
    assert "личные размышлен" in med
    assert "противопоказан" in med
    assert "красные флаги" in legal
    assert "эмпатич" in med
    assert "сухой" in legal or "деловой" in legal
    assert "300 слов" in med
    assert "300 слов" in legal
    assert "markdown" in med
    assert "markdown" in legal
    assert "рефлекси" in med
    assert "рефлекси" in legal
    assert "проконсультируйтесь с врачом" in med
    assert "требуется проверка юристом" in legal


def test_temperature_clamped_to_02_03():
    from document_analysis import LLMClient, _clamp_temperature, _env_temperature

    assert _clamp_temperature(0.0) == 0.2
    assert _clamp_temperature(1.0) == 0.3
    assert 0.2 <= _env_temperature() <= 0.3
    client = LLMClient(credentials="dummy", temperature=0.9)
    assert client.temperature == 0.3
    client2 = LLMClient(credentials="dummy", temperature=0.1)
    assert client2.temperature == 0.2


def test_prompts_require_fixed_section_headers():
    from document_analysis import SYSTEM_PROMPTS
    med = SYSTEM_PROMPTS[DocMode.MEDICAL]
    legal = SYSTEM_PROMPTS[DocMode.LEGAL]
    for header in (
        "*1. Диагноз / заключение*",
        "*2. Ключевые показатели*",
        "*3. Риски / противопоказания / тревожные признаки*",
        "*6. Дисклеймер*",
    ):
        assert header in med
    for header in (
        "*1. Стороны*",
        "*6. Красные флаги*",
        "*7. Рекомендация*",
        "*8. Дисклеймер*",
    ):
        assert header in legal


def test_synthetic_pdf_round_trip():
    from io import BytesIO
    from reportlab.pdfgen.canvas import Canvas
    buf = BytesIO()
    canvas = Canvas(buf)
    text = "Synthetic document for a local extraction test with known content."
    canvas.drawString(20, 750, text)
    canvas.save()
    assert extract_pdf_text(buf.getvalue()) == text


def test_reject_oversized_pdf_before_parser(monkeypatch):
    monkeypatch.setattr("document_analysis.MAX_PDF_BYTES", 3)
    monkeypatch.setattr("pypdf.PdfReader", lambda *_: pytest.fail("unexpected parse"))
    with pytest.raises(DocumentAnalysisError):
        extract_pdf_text(b"1234")
