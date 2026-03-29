# Smart Assistant

Интерактивный CLI-ассистент на LangChain с классификацией запросов, роутингом, памятью диалога и переключаемым стилем общения.


## Что реализовано

- классификация запросов на `question`, `task`, `small_talk`, `complaint`, `unknown`
- роутинг на разные обработчики в зависимости от типа запроса
- структурированный вывод через Pydantic-модели
- несколько характеров ассистента: `friendly`, `professional`, `sarcastic`, `pirate`
- память диалога:
  - `buffer` - хранение последних сообщений
  - `summary` - сжатие старой истории в summary
- entity memory для хранения фактов о пользователе (имя, город, любимый язык)
- потоковый вывод ответа (при указании команды)
- fallback на запасную модель
- кэширование запросов
- метрики токенов и времени ответа
- CLI-команды:
  - `/help`
  - `/status`
  - `/clear`
  - `/character <name>`
  - `/memory <strategy>`
  - `/quit`

## Требования

- Python 3.10+
- установленный `uv`
- локально доступные модели Ollama (например, `llama3.1:8b`, `qwen2.5:7b`, `llama3.2:3b`)

## Установка

### 1. Создать виртуальное окружение

```bash
python -m venv .venv
```


### 2. Активировать окружение

**Linux / macOS**
```bash
source .venv/bin/activate
```


### 3. Установить зависимости


```bash
uv pip install -r pyproject.toml
```


## Запуск

```bash
python main.py
```

## Параметры запуска

Поддерживаются аргументы CLI:

```bash
python main.py --model llama3.1:8b
python main.py --fallback-model qwen2.5:7b
python main.py --character sarcastic
python main.py --memory summary
python main.py --stream
```

### Основные параметры

- `--model` — основная модель
- `--fallback-model` — запасная модель
- `--character` — характер ассистента:
  - `friendly`
  - `professional`
  - `sarcastic`
  - `pirate`
- `--memory` — стратегия памяти:
  - `buffer`
  - `summary`
- `--stream` — включить потоковый вывод ответа

## Команды в CLI

После запуска доступны команды:

```text
/help
/status
/clear
/character <friendly|professional|sarcastic|pirate>
/memory <buffer|summary>
/quit
```

## Пример запуска

```bash
python main.py --model llama3.1:8b --fallback-model qwen2.5:7b --character friendly --memory summary --stream
```

## Тесты

Запуск всех тестов:

```bash
pytest
```
