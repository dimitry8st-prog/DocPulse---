"""Тесты живого общения (без RAG)."""

from meta_chat import is_live_chat


def test_greetings():
    assert is_live_chat("привет")
    assert is_live_chat("Привет!")
    assert is_live_chat("hello")


def test_who_are_you_variants():
    assert is_live_chat("кто ты")
    assert is_live_chat("ты кто")
    assert is_live_chat("Что ты умеешь?")


def test_not_live_for_specific_faq():
    assert not is_live_chat("какие тарифы у DocPulse")
    assert not is_live_chat("какие ограничения MVP")
