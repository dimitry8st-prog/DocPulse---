"""Тесты follow-up Q&A по документу (без сети)."""

from document_analysis import DocMode
from followup_qa import NOT_IN_DOC_MSG, DocSession, answer_followup


class FakeLLM:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def call_raw(self, system_prompt: str, user_text: str) -> str:
        self.calls.append((system_prompt, user_text))
        return self.reply


def test_followup_uses_document_text():
    session = DocSession(
        filename="dogovor.pdf",
        mode=DocMode.LEGAL,
        document_text="Раздел 8. Форс-мажор: только стихийные бедствия и военные действия.",
        analysis_preview="Краткий разбор",
    )
    llm = FakeLLM(
        "В разделе 8 под *форс-мажором* указаны только стихийные бедствия и военные действия."
    )
    out = answer_followup("что значит форс-мажор?", session, llm)
    assert "форс-мажор" in out.lower() or "Форс" in out
    assert llm.calls
    system, user = llm.calls[0]
    assert session.filename not in user + system
    assert "DOCUMENT" in user
    assert "стихийные" in user
    assert "STRICT" in system or "документу" in system.lower()


def test_followup_empty_doc():
    session = DocSession(filename="x.pdf", mode=DocMode.MEDICAL, document_text="")
    out = answer_followup("что это?", session, FakeLLM("не должен"))
    assert out == NOT_IN_DOC_MSG
