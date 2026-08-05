"""
Локальный прогон PDF через GigaChat — без Telegram.

  py run_local.py samples/med_zakluchenie.pdf --mode medical
  py run_local.py samples/dogovor_uslugi.pdf --mode legal
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from document_analysis import DocMode, DocumentAnalysisError, LLMClient, analyze_document


def main() -> int:
    parser = argparse.ArgumentParser(description="AI-разбор PDF локально (GigaChat)")
    parser.add_argument("pdf", type=Path, help="Путь к PDF")
    parser.add_argument(
        "--mode",
        choices=["medical", "legal"],
        default="medical",
        help="Режим разбора (по умолчанию medical)",
    )
    args = parser.parse_args()

    if not args.pdf.is_file():
        print(f"Файл не найден: {args.pdf}", file=sys.stderr)
        return 1

    if not os.getenv("GIGACHAT_CREDENTIALS", "").strip():
        print(
            "GIGACHAT_CREDENTIALS не задан.\n"
            "Скопируй .env.example → .env и вставь ключ авторизации GigaChat.\n"
            "Кабинет: https://developers.sber.ru/studio",
            file=sys.stderr,
        )
        return 1

    mode = DocMode.MEDICAL if args.mode == "medical" else DocMode.LEGAL
    model = os.getenv("GIGACHAT_MODEL", "GigaChat")

    print(f"Анализ: {args.pdf.name} | предпочитаемый режим: {mode.value} | модель: {model}")
    try:
        result = analyze_document(
            args.pdf.read_bytes(),
            mode,
            client=LLMClient(model=model),
            auto_detect=True,
        )
    except DocumentAnalysisError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    if result.mode_switched_from:
        print(f"Автопереключение: {result.mode_switched_from.value} → {result.mode.value}")
    print(f"Фактический режим: {result.mode.value}")
    print()
    print(result.as_telegram_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
