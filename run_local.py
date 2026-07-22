"""
Локальный прогон PDF через LLM — без Telegram.

  py run_local.py samples/example.pdf --mode medical
  py run_local.py samples/dogovor.pdf --mode legal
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
    parser = argparse.ArgumentParser(description="AI-разбор PDF локально")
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

    if not os.getenv("ANTHROPIC_API_KEY", "").strip():
        print(
            "ANTHROPIC_API_KEY не задан.\n"
            "Скопируй .env.example → .env и вставь ключ Claude.",
            file=sys.stderr,
        )
        return 1

    mode = DocMode.MEDICAL if args.mode == "medical" else DocMode.LEGAL
    model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

    print(f"Анализ: {args.pdf.name} | режим: {mode.value} | модель: {model}")
    try:
        result = analyze_document(
            args.pdf.read_bytes(),
            mode,
            client=LLMClient(model=model),
        )
    except DocumentAnalysisError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    print()
    print(result.as_telegram_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
