"""
Telegram-бот: PDF → AI-разбор (мед / юр).

Запуск:
    1. copy .env.example .env
    2. Заполни BOT_TOKEN и ANTHROPIC_API_KEY
    3. py -m pip install -r requirements.txt
    4. py bot.py

Без токена бот не стартует — для проверки LLM без Telegram используй:
    py run_local.py samples/example.pdf --mode medical
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from document_analysis import DocMode, DocumentAnalysisError, LLMClient, analyze_document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("bot")

router = Router()

# user_id -> режим разбора
_user_mode: dict[int, DocMode] = {}


def get_mode(user_id: int) -> DocMode:
    return _user_mode.get(user_id, DocMode.MEDICAL)


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    mode = get_mode(message.from_user.id)
    await message.answer(
        "Привет. Пришли PDF — разберу документ через LLM.\n\n"
        f"Сейчас режим: *{mode.value}*\n\n"
        "Команды:\n"
        "/medical — медицинское заключение\n"
        "/legal — договор\n"
        "/mode — текущий режим",
        parse_mode="Markdown",
    )


@router.message(Command("medical"))
async def cmd_medical(message: Message) -> None:
    _user_mode[message.from_user.id] = DocMode.MEDICAL
    await message.answer("Режим: медицинский. Пришли PDF заключения.")


@router.message(Command("legal"))
async def cmd_legal(message: Message) -> None:
    _user_mode[message.from_user.id] = DocMode.LEGAL
    await message.answer("Режим: юридический. Пришли PDF договора.")


@router.message(Command("mode"))
async def cmd_mode(message: Message) -> None:
    mode = get_mode(message.from_user.id)
    await message.answer(f"Текущий режим: *{mode.value}*", parse_mode="Markdown")


@router.message(F.document)
async def handle_document(message: Message, bot: Bot) -> None:
    doc = message.document
    if not doc:
        return

    name = (doc.file_name or "").lower()
    mime = (doc.mime_type or "").lower()
    if not (name.endswith(".pdf") or "pdf" in mime):
        await message.answer("Нужен файл PDF. Другие форматы пока не поддерживаются.")
        return

    mode = get_mode(message.from_user.id)
    wait = await message.answer(f"Читаю PDF (режим *{mode.value}*)…", parse_mode="Markdown")

    try:
        file = await bot.get_file(doc.file_id)
        buf = await bot.download_file(file.file_path)
        pdf_bytes = buf.read()

        model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        result = await asyncio.to_thread(
            analyze_document, pdf_bytes, mode, LLMClient(model=model)
        )
        text = result.as_telegram_text()
        # Telegram лимит ~4096 символов
        if len(text) > 4000:
            text = text[:3900] + "\n\n…(обрезано)"
        await message.answer(text, parse_mode="Markdown")
    except DocumentAnalysisError as exc:
        log.warning("Ошибка анализа: %s", exc)
        await message.answer(f"Не удалось разобрать документ:\n{exc}")
    except Exception as exc:
        log.exception("Неожиданная ошибка")
        await message.answer(f"Сбой при обработке: {exc}")
    finally:
        try:
            await wait.delete()
        except Exception:
            pass


@router.message(F.text)
async def handle_text(message: Message) -> None:
    await message.answer("Пришли PDF-файл или выбери режим: /medical /legal")


async def main() -> None:
    token = os.getenv("BOT_TOKEN", "").strip()
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()

    if not token:
        raise SystemExit(
            "BOT_TOKEN не задан.\n"
            "1) Создай бота у @BotFather → получи токен\n"
            "2) Скопируй .env.example в .env и вставь BOT_TOKEN=...\n"
            "Пока без токена можно проверить LLM так:\n"
            "  py run_local.py путь\\к\\файлу.pdf --mode medical"
        )
    if not api_key:
        raise SystemExit(
            "ANTHROPIC_API_KEY не задан в .env.\n"
            "Ключ: https://console.anthropic.com/"
        )

    bot = Bot(token=token)
    dp = Dispatcher()
    dp.include_router(router)
    log.info("Бот запущен (polling)")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
