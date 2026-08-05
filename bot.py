"""
Telegram-бот DocPulse:
- PDF → AI-разбор документов (medical/legal) + сохранение контекста
- уточняющий вопрос по документу → follow-up строго по тексту файла
- приветствия → живой ответ
- остальной текст без документа → FAQ по vault/RAG
- инлайн-кнопки режимов под сообщениями
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from document_analysis import (
    ADAPTIVE_UNRECOGNIZED_MSG,
    DocMode,
    DocumentAnalysisError,
    LLMClient,
    analyze_document,
)
from followup_qa import DocSession, answer_followup
from meta_chat import LIVE_REPLY, is_live_chat
from rag_faq import NOT_FOUND_MSG, answer_from_rag

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("bot")

router = Router()

# user_id -> режим разбора
_user_mode: dict[int, DocMode] = {}
# после /medical|/legal автодетект можно обойти один раз
_user_force_mode: dict[int, bool] = {}
# user_id -> последний разобранный документ (для follow-up)
_user_doc: dict[int, DocSession] = {}

CB_MEDICAL = "dp:med"
CB_LEGAL = "dp:leg"
CB_MODE = "dp:mode"
CB_CLEAR = "dp:clr"
CB_HELP = "dp:help"

_WELCOME = (
    "Привет. Я ассистент *DocPulse*.\n\n"
    "*Что умею:*\n"
    "- PDF → AI-разбор (мед / юр)\n"
    "- уточняющие вопросы *по загруженному документу*\n"
    "- FAQ по базе знаний проекта (если документа ещё нет)\n\n"
    f"Сейчас сохранённый режим: *{{mode}}*\n\n"
    "Выберите действие кнопками ниже 👇"
)


def inline_menu(mode: DocMode | None = None) -> InlineKeyboardMarkup:
    """Красивое меню под сообщением (видно и в Telegram Web)."""
    med_mark = " ✓" if mode == DocMode.MEDICAL else ""
    leg_mark = " ✓" if mode == DocMode.LEGAL else ""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"🩺 Медицина{med_mark}",
                    callback_data=CB_MEDICAL,
                ),
                InlineKeyboardButton(
                    text=f"📄 Право{leg_mark}",
                    callback_data=CB_LEGAL,
                ),
            ],
            [
                InlineKeyboardButton(text="ℹ️ Режим", callback_data=CB_MODE),
                InlineKeyboardButton(text="🗑 Сброс", callback_data=CB_CLEAR),
            ],
            [
                InlineKeyboardButton(text="❓ Помощь", callback_data=CB_HELP),
            ],
        ]
    )


def get_mode(user_id: int) -> DocMode:
    return _user_mode.get(user_id, DocMode.MEDICAL)


def _llm() -> LLMClient:
    return LLMClient(model=os.getenv("GIGACHAT_MODEL", "GigaChat"))


def _uid_from_message(message: Message) -> int:
    return message.from_user.id if message.from_user else 0


def _uid_from_callback(callback: CallbackQuery) -> int:
    return callback.from_user.id if callback.from_user else 0


async def safe_answer(
    message: Message,
    text: str,
    *,
    with_menu: bool = True,
) -> None:
    """Сначала Markdown; если Telegram не парсит сущности — шлём plain text."""
    if len(text) > 4000:
        text = text[:3900] + "\n\n…(обрезано)"
    markup = inline_menu(get_mode(_uid_from_message(message))) if with_menu else None
    try:
        await message.answer(text, parse_mode="Markdown", reply_markup=markup)
    except Exception as exc:
        log.warning("Markdown не принят Telegram (%s) — отправляю без разметки", exc)
        plain = text.replace("*", "").replace("_", "").replace("`", "")
        await message.answer(plain, reply_markup=markup)


async def _apply_mode(uid: int, mode: DocMode) -> str:
    _user_mode[uid] = mode
    _user_force_mode[uid] = True
    log.info("user=%s mode=%s force=1", uid, mode.value)
    label = "медицинский" if mode == DocMode.MEDICAL else "юридический"
    return (
        f"✅ Режим: *{label}* (принудительно).\n"
        "Пришлите PDF — разберу в этом режиме, даже если тип спорный."
    )


async def _mode_status_text(uid: int) -> str:
    mode = get_mode(uid)
    forced = _user_force_mode.get(uid, False)
    flag = "принудительный" if forced else "авто"
    has_doc = uid in _user_doc
    doc_flag = "документ в памяти" if has_doc else "документа в памяти нет"
    return f"ℹ️ Текущий режим: *{mode.value}* ({flag})\n{doc_flag}."


async def _clear_doc(uid: int) -> str:
    had = _user_doc.pop(uid, None)
    log.info("user=%s cmd=clear had_doc=%s", uid, bool(had))
    if had:
        return (
            f"🗑 Контекст сброшен (*{had.filename or 'без имени'}*).\n"
            "Пришлите новый PDF или задайте вопрос по базе знаний."
        )
    return "Контекста документа не было. Пришлите PDF для разбора."


@router.message(CommandStart())
@router.message(Command("help"))
async def cmd_start(message: Message) -> None:
    uid = _uid_from_message(message)
    mode = get_mode(uid)
    log.info("user=%s cmd=start/help mode=%s", uid, mode.value)
    # Убираем старую reply-клавиатуру, если была
    await message.answer(
        _WELCOME.format(mode=mode.value),
        parse_mode="Markdown",
        reply_markup=inline_menu(mode),
    )


@router.message(Command("medical"))
async def cmd_medical(message: Message) -> None:
    uid = _uid_from_message(message)
    text = await _apply_mode(uid, DocMode.MEDICAL)
    await message.answer(text, parse_mode="Markdown", reply_markup=inline_menu(DocMode.MEDICAL))


@router.message(Command("legal"))
async def cmd_legal(message: Message) -> None:
    uid = _uid_from_message(message)
    text = await _apply_mode(uid, DocMode.LEGAL)
    await message.answer(text, parse_mode="Markdown", reply_markup=inline_menu(DocMode.LEGAL))


@router.message(Command("mode"))
async def cmd_mode(message: Message) -> None:
    uid = _uid_from_message(message)
    await message.answer(
        await _mode_status_text(uid),
        parse_mode="Markdown",
        reply_markup=inline_menu(get_mode(uid)),
    )


@router.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    uid = _uid_from_message(message)
    await message.answer(
        await _clear_doc(uid),
        parse_mode="Markdown",
        reply_markup=inline_menu(get_mode(uid)),
    )


@router.callback_query(F.data.in_({CB_MEDICAL, CB_LEGAL, CB_MODE, CB_CLEAR, CB_HELP}))
async def on_menu_callback(callback: CallbackQuery) -> None:
    uid = _uid_from_callback(callback)
    data = callback.data or ""
    log.info("user=%s callback=%s", uid, data)

    if data == CB_MEDICAL:
        text = await _apply_mode(uid, DocMode.MEDICAL)
        mode = DocMode.MEDICAL
    elif data == CB_LEGAL:
        text = await _apply_mode(uid, DocMode.LEGAL)
        mode = DocMode.LEGAL
    elif data == CB_MODE:
        text = await _mode_status_text(uid)
        mode = get_mode(uid)
    elif data == CB_CLEAR:
        text = await _clear_doc(uid)
        mode = get_mode(uid)
    else:
        text = _WELCOME.format(mode=get_mode(uid).value)
        mode = get_mode(uid)

    await callback.answer()
    if callback.message:
        try:
            await callback.message.answer(
                text,
                parse_mode="Markdown",
                reply_markup=inline_menu(mode),
            )
        except Exception:
            plain = text.replace("*", "").replace("_", "")
            await callback.message.answer(plain, reply_markup=inline_menu(mode))


@router.message(F.document)
async def handle_document(message: Message, bot: Bot) -> None:
    doc = message.document
    if not doc:
        return

    name = (doc.file_name or "").lower()
    mime = (doc.mime_type or "").lower()
    uid = _uid_from_message(message)
    menu = inline_menu(get_mode(uid))

    if not (name.endswith(".pdf") or "pdf" in mime):
        await message.answer(
            "Нужен файл PDF. Другие форматы пока не поддерживаются.",
            reply_markup=menu,
        )
        return

    preferred = get_mode(uid)
    force = _user_force_mode.pop(uid, False)
    log.info(
        "user=%s pdf=%r size=%s preferred=%s force=%s",
        uid,
        doc.file_name,
        doc.file_size,
        preferred.value,
        force,
    )
    wait = await message.answer(
        "Читаю PDF и определяю тип документа…\n_обычно 10–30 секунд_",
        parse_mode="Markdown",
    )
    started = time.monotonic()

    try:
        file = await bot.get_file(doc.file_id)
        buf = await bot.download_file(file.file_path)
        pdf_bytes = buf.read()

        result = await asyncio.to_thread(
            analyze_document,
            pdf_bytes,
            preferred,
            _llm(),
            auto_detect=True,
            filename=doc.file_name,
            allow_force_fallback=force,
        )
        elapsed = time.monotonic() - started
        target = random.uniform(10.0, 30.0)
        remaining = target - elapsed
        if remaining > 0:
            log.info("user=%s pause=%.1fs target=%.1fs", uid, remaining, target)
            await asyncio.sleep(remaining)

        _user_mode[uid] = result.mode
        _user_doc[uid] = DocSession(
            filename=doc.file_name or "",
            mode=result.mode,
            document_text=result.document_text,
            analysis_preview=result.raw_text,
        )
        total = time.monotonic() - started
        log.info(
            "user=%s pdf_ok mode=%s switched_from=%s chars=%d reply_len=%d total=%.1fs",
            uid,
            result.mode.value,
            result.mode_switched_from.value if result.mode_switched_from else None,
            len(result.document_text),
            len(result.raw_text),
            total,
        )

        await safe_answer(message, result.as_telegram_text())
    except DocumentAnalysisError as exc:
        log.warning("user=%s pdf_fail analysis: %s", uid, exc)
        msg = str(exc)
        if ADAPTIVE_UNRECOGNIZED_MSG in msg or msg == ADAPTIVE_UNRECOGNIZED_MSG:
            await message.answer(
                f"{ADAPTIVE_UNRECOGNIZED_MSG}\n\n"
                "Уточните категорию кнопками *Медицина* / *Право*, "
                "затем пришлите файл снова.",
                parse_mode="Markdown",
                reply_markup=menu,
            )
        else:
            await message.answer(
                f"Не удалось разобрать документ:\n{exc}",
                reply_markup=menu,
            )
    except Exception as exc:
        log.exception("user=%s pdf_fail unexpected", uid)
        await message.answer(
            f"Сбой при обработке: {exc}",
            reply_markup=menu,
        )
    finally:
        try:
            await wait.delete()
        except Exception:
            pass


@router.message(F.text)
async def handle_text(message: Message) -> None:
    """Текст: живое общение → follow-up по документу → FAQ/RAG."""
    question = (message.text or "").strip()
    uid = _uid_from_message(message)
    menu = inline_menu(get_mode(uid))

    if not question:
        await message.answer(NOT_FOUND_MSG, reply_markup=menu)
        return

    if is_live_chat(question):
        log.info("user=%s route=live", uid)
        await message.answer(LIVE_REPLY, parse_mode="Markdown", reply_markup=menu)
        return

    session = _user_doc.get(uid)
    if session and session.document_text.strip():
        log.info("user=%s route=followup file=%r q=%r", uid, session.filename, question[:80])
        wait = await message.answer("Сверяю с загруженным документом…")
        try:
            answer = await asyncio.to_thread(
                answer_followup,
                question,
                session,
                _llm(),
            )
            await safe_answer(message, answer)
        except Exception as exc:
            log.exception("user=%s followup_fail", uid)
            await message.answer(
                f"Не удалось ответить по документу: {exc}",
                reply_markup=menu,
            )
        finally:
            try:
                await wait.delete()
            except Exception:
                pass
        return

    log.info("user=%s route=rag q=%r", uid, question[:80])
    vault_raw = os.getenv("VAULT_DIR", "").strip()
    vault_dir = Path(vault_raw) if vault_raw else None

    wait = await message.answer("Ищу ответ в базе знаний…")
    try:
        answer = await asyncio.to_thread(
            answer_from_rag,
            question,
            _llm(),
            vault_dir=vault_dir,
        )
        await safe_answer(message, answer)
    except Exception as exc:
        log.exception("user=%s rag_fail", uid)
        await message.answer(
            f"{NOT_FOUND_MSG}\n\n(техническая ошибка: {exc})",
            reply_markup=menu,
        )
    finally:
        try:
            await wait.delete()
        except Exception:
            pass


async def main() -> None:
    token = os.getenv("BOT_TOKEN", "").strip()
    credentials = os.getenv("GIGACHAT_CREDENTIALS", "").strip()

    if not token:
        raise SystemExit(
            "BOT_TOKEN не задан.\n"
            "1) Создай бота у @BotFather → получи токен\n"
            "2) Скопируй .env.example в .env и вставь BOT_TOKEN=...\n"
            "Пока без токена можно проверить LLM так:\n"
            "  py run_local.py samples\\med_zakluchenie.pdf --mode medical"
        )
    if not credentials:
        raise SystemExit(
            "GIGACHAT_CREDENTIALS не задан в .env.\n"
            "Ключ: https://developers.sber.ru/studio → проект GigaChat → ключ авторизации"
        )

    bot = Bot(token=token)
    dp = Dispatcher()
    dp.include_router(router)
    log.info("Бот запущен (polling), LLM=GigaChat, inline+follow-up+FAQ")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
