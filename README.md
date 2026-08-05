# DocPulse

Telegram-бот для **AI-разбора документов**: медицинские заключения и юридические договоры → структурированный отчёт за 10–30 секунд.

Репозиторий: [dimitry8st-prog/DocPulse---](https://github.com/dimitry8st-prog/DocPulse---)

---

## Зачем это

DocPulse — MVP проекта на 30 дней (вектор: фриланс). Цель — не «ещё один бот», а **демо, которое можно показать клиенту** на Kwork/FL и в прямых сообщениях врачам и юристам.

Один движок, два режима (разный системный промпт):

| Режим | Команда | Что получает пользователь |
|--------|---------|---------------------------|
| Медицина | `/medical` | Диагноз/заключение, отклонения, рекомендации, вопросы врачу + дисклеймер |
| Право | `/legal` | Стороны, предмет, оплата, сроки, ответственность, красные флаги, рекомендация + дисклеймер |

---

## Как это работает

```
PDF → извлечение текста (pypdf) → GigaChat API → структурированный разбор → ответ в Telegram
```

Слои независимы (можно тестировать и менять по отдельности):

1. **Извлечение** — `extract_pdf_text()` в `document_analysis.py`
2. **LLM** — `LLMClient` (GigaChat)
3. **Формат ответа** — `AnalysisResult.as_telegram_text()`
4. **Транспорт** — `bot.py` (aiogram 3.x)

---

## Быстрый старт

### 1. Клонировать и поставить зависимости

```bash
git clone https://github.com/dimitry8st-prog/DocPulse---.git
cd DocPulse---
py -m pip install -r requirements.txt
```

### 2. Ключи в `.env`

```bash
copy .env.example .env
```

Заполнить:

```env
BOT_TOKEN=...                 # от @BotFather
GIGACHAT_CREDENTIALS=...      # https://developers.sber.ru/studio
# GIGACHAT_SCOPE=GIGACHAT_API_PERS
# GIGACHAT_MODEL=GigaChat
# GIGACHAT_VERIFY_SSL_CERTS=false
```

### 3. Запустить бота

```bash
py bot.py
```

В Telegram: `/start` → выбрать режим → прислать PDF.

### 4. Локально без Telegram (только LLM)

```bash
py run_local.py samples/med_zakluchenie.pdf --mode medical
py run_local.py samples/med_analizy.pdf --mode medical
py run_local.py samples/dogovor_uslugi.pdf --mode legal
```

### 5. Тесты (без сети и без ключей — моки)

```bash
py -m pytest test_document_analysis.py -v
```

---

## Структура проекта

```
DocPulse---/
├── bot.py                    # Telegram-бот (polling)
├── document_analysis.py      # Скилл: PDF → LLM → отчёт
├── run_local.py              # CLI-прогон без Telegram
├── test_document_analysis.py # 9 тестов на моках
├── requirements.txt
├── .env.example              # Шаблон секретов (не коммитить .env)
├── samples/                  # Сюда класть тестовые PDF
├── plan.html                 # План развития на 30 дней (визуально)
└── План_30_дней.md           # Тот же план в Markdown
```

---

## Команды бота

| Команда | Действие |
|---------|----------|
| `/start` | Приветствие и подсказка |
| `/medical` | Режим медицинского заключения |
| `/legal` | Режим договора |
| `/mode` | Показать текущий режим |
| *(PDF)* | Запуск разбора в текущем режиме |

---

## План на 30 дней (кратко)

**Вектор:** фриланс. **Проект месяца:** MVP DocPulse.

| Неделя | Фокус | Критерий |
|--------|--------|----------|
| 1 | Скелет → LLM → бот end-to-end | Бот отвечает разбором на реальный PDF |
| 2 | Промпты, граничные случаи, демо-видео, README | Есть демо, можно показывать |
| 3 | Kwork/FL + 10–15 контактов | ≥5 содержательных диалогов |
| 4 | Первая сделка + бриф/КП | Оплаченный заказ или ≥3 переговоров |

Подробности: [`plan.html`](./plan.html) · [`План_30_дней.md`](./План_30_дней.md)

**Статус на момент публикации:** бот работает end-to-end (Telegram + Claude), тесты скилла зелёные.

---

## Ограничения MVP

- Только **PDF** с текстовым слоем (сканы без OCR — в роадмапе недели 2)
- Нужны `BOT_TOKEN` и `ANTHROPIC_API_KEY`
- Разбор **вспомогательный**, не замена врача или юриста (дисклеймеры в промптах)

---

## Стек

- Python 3.12+
- [aiogram](https://docs.aiogram.dev/) 3.x
- [pypdf](https://pypdf.readthedocs.io/)
- [Anthropic Claude](https://docs.anthropic.com/) API
- pytest + python-dotenv

---

## Автор

**Дмитрий Степанов** — нейрохирургия/неврология + юридическое и экономическое образование; автоматизация и агентные системы под фриланс-заказы.

---

## Лицензия

Учебный / портфолио-проект. Перед коммерческим использованием уточните условия API Anthropic и требования к обработке персональных данных (мед- и юр-документы).
