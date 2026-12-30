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
