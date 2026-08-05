# Инструкция: как пользоваться

## Быстрый старт

1. Написать боту `/start`.
2. Прислать PDF-документ.
3. Дождаться разбора (обычно 10–30 секунд).

## Если тип документа не распознан

1. Отправить `/medical` или `/legal`.
2. Прислать тот же PDF снова.

## Вопросы текстом

Можно спросить о функционале, командах, ограничениях, инструкции.
Ответ строится **только** из базы знаний. Если данных нет — бот так и сообщит.

## Локальный запуск (для разработчика)

1. Скопировать `.env.example` в `.env`.
2. Заполнить `BOT_TOKEN` и `GIGACHAT_CREDENTIALS`.
3. Установить зависимости: `py -m pip install -r requirements.txt`.
4. Запустить: `py bot.py`.

Проверка LLM без Telegram:

```
py run_local.py samples/med_zakluchenie.pdf --mode medical
py run_local.py samples/dogovor_uslugi.pdf --mode legal
```

Тесты:

```
py -m pytest test_document_analysis.py test_rag_faq.py -v
```
