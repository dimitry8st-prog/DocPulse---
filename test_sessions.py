import asyncio
from types import SimpleNamespace

import bot


def test_private_chat_filter():
    async def check():
        for kind, uid, allowed in [("private", 7, True), ("group", 7, False), ("private", 8, False)]:
            chat = SimpleNamespace(type=kind, id=7)
            message = SimpleNamespace(chat=chat, from_user=SimpleNamespace(id=uid))
            ok, _ = await bot.router.message.check_root_filters(message)
            assert bool(ok) is allowed
            callback = SimpleNamespace(message=message, from_user=message.from_user)
            ok, _ = await bot.router.callback_query.check_root_filters(callback)
            assert bool(ok) is allowed
    asyncio.run(check())


def test_clear_cancels_pending_and_expiry(monkeypatch):
    async def check():
        monkeypatch.setattr(bot, "DOCUMENT_TTL_SECONDS", 0)
        bot._pending[7] = object()
        await bot._clear_doc(7)
        assert 7 not in bot._pending
        bot.remember_document(7, SimpleNamespace(filename="test.pdf"))
        assert 7 in bot._user_doc
        await asyncio.sleep(0.02)
        assert 7 not in bot._user_doc and 7 not in bot._expiry
    asyncio.run(check())


def test_safe_answer_only_retries_confirmed_markdown_rejection(caplog):
    from unittest.mock import AsyncMock
    from aiogram.exceptions import TelegramBadRequest
    from aiogram.methods import SendMessage

    async def check():
        method = SendMessage(chat_id=7, text="synthetic")
        rejected = TelegramBadRequest(method=method, message="Bad Request: can't parse entities")
        for failure in (TimeoutError("private-marker"), TelegramBadRequest(method=method, message="chat not found")):
            msg = SimpleNamespace(answer=AsyncMock(side_effect=failure))
            assert not await bot.safe_answer(msg, "private-marker", with_menu=False)
            msg.answer.assert_awaited_once()
        msg = SimpleNamespace(answer=AsyncMock(side_effect=[rejected, None]))
        assert await bot.safe_answer(msg, "a_b", with_menu=False)
        assert msg.answer.await_count == 2
        assert msg.answer.await_args.args == ("a_b",)
        assert msg.answer.await_args.kwargs["parse_mode"] is None
        assert "private-marker" not in caplog.text
    asyncio.run(check())


def test_progress_failure_cleans_ticket_without_retry():
    from unittest.mock import AsyncMock

    async def check():
        doc = SimpleNamespace(file_name="sample.pdf", mime_type="application/pdf", file_size=20)
        msg = SimpleNamespace(from_user=SimpleNamespace(id=71), document=doc,
                              answer=AsyncMock(side_effect=TimeoutError()))
        transport = AsyncMock()
        await bot.handle_document(msg, transport)
        assert 71 not in bot._pending
        msg.answer.assert_awaited_once()
        transport.get_file.assert_not_awaited()
    asyncio.run(check())


def test_reset_does_not_repeat_document_name():
    async def check():
        bot.remember_document(18, SimpleNamespace(filename="private-marker.pdf"))
        reply = await bot._clear_doc(18)
        assert "private-marker" not in reply
        assert 18 not in bot._user_doc and 18 not in bot._expiry
    asyncio.run(check())
