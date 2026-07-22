"""Тесты document_analysis.py — без сети и без anthropic SDK (мок-клиент)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from document_analysis import (
    AnalysisResult, DocMode, DocumentAnalysisError, LLMClient,
    analyze_document, extract_pdf_text,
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
    pdf_bytes = make_pdf_bytes("")
    with pytest.raises(DocumentAnalysisError):
        extract_pdf_text(pdf_bytes)


def test_extract_pdf_text_invalid_bytes_raises():
    with pytest.raises(DocumentAnalysisError):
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
            return "Заключение: норма. Рекомендации: наблюдение." * 3

    class FakeReader:
        def __init__(self, *_a, **_kw):
            self.pages = [FakePage()]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    fake_llm = FakeLLM(reply="1. Диагноз: норма\n2. Показатели: в пределах нормы")
    result = analyze_document(b"pdf", DocMode.MEDICAL, client=fake_llm)

    assert isinstance(result, AnalysisResult)
    assert result.mode == DocMode.MEDICAL
    assert fake_llm.calls == 1
    assert "Диагноз" in result.raw_text
    assert "🩺" in result.as_telegram_text()


def test_analyze_document_legal_mode(monkeypatch):
    class FakePage:
        def extract_text(self):
            return "Договор между сторонами А и Б о поставке товара." * 3

    class FakeReader:
        def __init__(self, *_a, **_kw):
            self.pages = [FakePage()]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    fake_llm = FakeLLM(reply="1. Стороны: А, Б\n2. Красные флаги: нет")
    result = analyze_document(b"pdf", DocMode.LEGAL, client=fake_llm)

    assert result.mode == DocMode.LEGAL
    assert "📄" in result.as_telegram_text()


# --- ошибки не роняют процесс, а оборачиваются ---

def test_analyze_document_llm_failure_wrapped(monkeypatch):
    class FakePage:
        def extract_text(self):
            return "Достаточно длинный текст документа для анализа." * 3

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
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = LLMClient()
    with pytest.raises(DocumentAnalysisError):
        client.call("system", "user text")


# --- режимы промптов существуют для обоих enum-значений ---

def test_both_modes_have_prompts():
    from document_analysis import SYSTEM_PROMPTS
    assert DocMode.MEDICAL in SYSTEM_PROMPTS
    assert DocMode.LEGAL in SYSTEM_PROMPTS
    assert "дисклеймер" in SYSTEM_PROMPTS[DocMode.MEDICAL].lower()
    assert "дисклеймер" in SYSTEM_PROMPTS[DocMode.LEGAL].lower()
