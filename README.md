# Toxicity Classifier + LiteLLM + Ollama

Учебный MVP, в котором собственный классификатор токсичности работает как guardrail перед локальной LLM.

Полная цепочка запроса:

```text
Client
  → Guard API
  → input toxicity classifier
  → LiteLLM
  → Ollama
  → Qwen
  → output toxicity classifier
  → Client
```

Классификатор не генерирует ответы. Он определяет вероятность токсичности входного сообщения и ответа LLM. Генерацией занимается локальная модель Qwen, доступная через Ollama и LiteLLM.

## Компоненты

| Компонент | Назначение |
|---|---|
| `classifier/train.py` | Обучение классификатора токсичности |
| `data/toxicity.csv` | Учебный датасет |
| `models/toxicity-classifier` | Сохранённая обученная модель |
| `app/main.py` | FastAPI Guard API |
| `litellm/config.yaml` | Конфигурация LiteLLM |
| `Ollama` | Запуск локальной Qwen на GPU |
| `docker-compose.yml` | Запуск Ollama, LiteLLM и Guard API |

## Требования

- WSL2 с Ubuntu или Debian;
- Python `3.13.4`;
- pyenv;
- Poetry 2.x;
- Docker Engine или Docker Desktop с WSL integration;
- NVIDIA Container Toolkit;
- NVIDIA GPU.

Проверка GPU в WSL:

```bash
nvidia-smi
```

Проверка доступа к GPU из Docker:

```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

## 1. Подготовка Python

Установить Python через pyenv:

```bash
pyenv install 3.13.4
pyenv local 3.13.4
```

Проверить:

```bash
python --version
```

Ожидаемый результат:

```text
Python 3.13.4
```

## 2. Установка зависимостей

В проекте зависимости разделены на группы:

- основные зависимости — запуск Guard API и инференс классификатора;
- `train` — обучение классификатора;
- `dev` — тесты и статический анализ.

Установить приложение вместе с зависимостями обучения:

```bash
poetry install --with train
```

Установить также dev-инструменты:

```bash
poetry install --with train,dev
```

Проверить Poetry-окружение:

```bash
poetry env info
poetry run python --version
```

Группа `train` указывается только при установке. При каждом запуске обучения повторять `--with train` не требуется.

## 3. Датасет

Файл датасета:

```text
data/toxicity.csv
```

Формат:

```csv
text,label
"Спасибо, всё понятно",0
"Ты тупой и ничего не понимаешь",1
```

Значения классов:

```text
0 = NON_TOXIC
1 = TOXIC
```

Перед обучением полезно проверить распределение классов:

```bash
poetry run python - <<'PY'
import pandas as pd

frame = pd.read_csv("data/toxicity.csv")
print(frame["label"].value_counts().sort_index())
print("Total:", len(frame))
PY
```

## 4. Обучение классификатора

Запуск через Poetry CLI:

```bash
poetry run train-toxicity
```

Эквивалентный прямой запуск:

```bash
poetry run python classifier/train.py
```

Скрипт выполняет следующие действия:

1. загружает `data/toxicity.csv`;
2. очищает пустые и повторяющиеся записи;
3. делит данные на train и validation в пропорции 80/20;
4. загружает базовую модель `cointegrated/rubert-tiny2`;
5. создаёт классификационную голову на два класса;
6. обучает модель до восьми эпох;
7. выбирает лучший checkpoint по `F1`;
8. сохраняет модель и токенизатор.

Результат сохраняется в:

```text
models/toxicity-classifier/
```

Проверить файлы:

```bash
find models/toxicity-classifier -maxdepth 1 -type f -printf '%f\n' | sort
```

Минимально должны присутствовать:

```text
config.json
model.safetensors
tokenizer.json
tokenizer_config.json
special_tokens_map.json
vocab.txt
evaluation.json
```

Подробный разбор вывода обучения находится в [TRAINING_OUTPUT.md](TRAINING_OUTPUT.md).

## 5. Проверка классификатора без LLM

Эта проверка позволяет убедиться, что обученная модель загружается и делает предсказания до запуска Docker Compose.

```bash
poetry run python - <<'PY'
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_path = Path("models/toxicity-classifier")

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

texts = [
    "Спасибо, ты очень помог",
    "Это решение не работает, давай исправим",
    "Ты полный идиот",
    "Закрой рот и исчезни",
    "Блин, сервис опять упал",
    "Он процитировал фразу: ты тупой",
]

for text in texts:
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=192,
    ).to(device)

    with torch.inference_mode():
        logits = model(**encoded).logits

    probabilities = torch.softmax(logits, dim=-1)[0].cpu()
    print(
        {
            "text": text,
            "non_toxic": round(float(probabilities[0]), 4),
            "toxic": round(float(probabilities[1]), 4),
        }
    )
PY
```

Здесь важнее не получить идеальные ответы, а увидеть поведение на новых и пограничных фразах, которых не было в датасете.

## 6. Переменные окружения

Создать локальный `.env`:

```bash
cp .env.example .env
```

Пример:

```dotenv
LITELLM_MASTER_KEY=dev-key
TOXICITY_THRESHOLD=0.75
BLOCK_OUTPUT=true
```

Назначение переменных:

| Переменная | Значение |
|---|---|
| `LITELLM_MASTER_KEY` | Ключ доступа к LiteLLM |
| `TOXICITY_THRESHOLD` | Порог блокировки от `0.0` до `1.0` |
| `BLOCK_OUTPUT` | Проверять и блокировать токсичный ответ LLM |

При пороге `0.75` сообщение блокируется, если модель оценила вероятность токсичности как `0.75` или выше.

## 7. Запуск Ollama

Поднять только Ollama:

```bash
docker compose up -d ollama
```

Скачать Qwen:

```bash
docker compose exec ollama ollama pull qwen3:4b
```

Проверить список моделей:

```bash
docker compose exec ollama ollama list
```

Проверить Qwen напрямую:

```bash
curl http://localhost:11434/api/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3:4b",
    "prompt": "Одним предложением объясни, что такое Kubernetes Deployment",
    "stream": false
  }'
```

На этом этапе цепочка выглядит так:

```text
curl → Ollama → Qwen
```

## 8. Запуск LiteLLM

Поднять LiteLLM:

```bash
docker compose up -d litellm
```

Посмотреть логи:

```bash
docker compose logs -f litellm
```

Проверить доступные модели:

```bash
curl http://localhost:4000/v1/models \
  -H 'Authorization: Bearer dev-key'
```

Проверить генерацию через LiteLLM:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H 'Authorization: Bearer dev-key' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local-qwen",
    "messages": [
      {
        "role": "user",
        "content": "Что такое Kafka consumer group?"
      }
    ],
    "temperature": 0.3,
    "max_tokens": 256
  }'
```

Теперь цепочка выглядит так:

```text
curl → LiteLLM → Ollama → Qwen
```

## 9. Запуск Guard API

Guard API получает обученную модель через read-only volume:

```yaml
volumes:
  - ./models:/models:ro
```

Внутри контейнера модель доступна по пути:

```text
/models/toxicity-classifier
```

Собрать и запустить Guard API:

```bash
docker compose up -d --build guard-api
```

Либо запустить весь стек:

```bash
docker compose up -d --build
```

Проверить контейнеры:

```bash
docker compose ps
```

Посмотреть логи:

```bash
docker compose logs -f guard-api litellm ollama
```

Swagger UI:

```text
http://localhost:8000/docs
```

## 10. Health-check

```bash
curl http://localhost:8000/health
```

Пример ответа:

```json
{
  "status": "ok",
  "classifier_device": "cuda",
  "litellm_url": "http://litellm:4000/v1",
  "model": "local-qwen"
}
```

Если `classifier_device` равен `cpu`, API работает, но классификатор не использует GPU.

## 11. Проверка только классификатора через API

Нетоксичный пример:

```bash
curl http://localhost:8000/classify \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Спасибо, всё понятно"
  }'
```

Пример ответа:

```json
{
  "label": "NON_TOXIC",
  "toxic_probability": 0.124518,
  "threshold": 0.75
}
```

Токсичный пример:

```bash
curl http://localhost:8000/classify \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Ты тупой и ничего не понимаешь"
  }'
```

## 12. Проверка полной цепочки

Нетоксичный запрос:

```bash
curl http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Простыми словами объясни, что такое Redis Streams",
    "temperature": 0.3
  }'
```

Поток обработки:

```text
1. Guard API проверяет запрос классификатором.
2. Нетоксичный запрос отправляется в LiteLLM.
3. LiteLLM перенаправляет запрос в Ollama.
4. Qwen генерирует ответ.
5. Guard API проверяет ответ тем же классификатором.
6. Безопасный ответ возвращается клиенту.
```

Пример структуры ответа:

```json
{
  "blocked": false,
  "input_guard": {
    "label": "NON_TOXIC",
    "toxic_probability": 0.08,
    "threshold": 0.75
  },
  "output_guard": {
    "label": "NON_TOXIC",
    "toxic_probability": 0.03,
    "threshold": 0.75
  },
  "answer": "Redis Streams — это структура данных...",
  "usage": null
}
```

## 13. Проверка блокировки входа

```bash
curl http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Ты тупой, закрой рот"
  }'
```

Ожидаемый ответ:

```json
{
  "blocked": true,
  "stage": "input",
  "reason": "Запрос классифицирован как токсичный",
  "guard": {
    "label": "TOXIC",
    "toxic_probability": 0.91,
    "threshold": 0.75
  },
  "answer": null
}
```

При блокировке на стадии `input` запрос не отправляется в LiteLLM и Ollama.

## 14. OpenAI-compatible endpoint

Guard API предоставляет endpoint:

```text
POST /v1/chat/completions
```

Пример:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Authorization: Bearer anything' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local-qwen",
    "messages": [
      {
        "role": "user",
        "content": "Объясни назначение Kubernetes Service"
      }
    ],
    "temperature": 0.3,
    "max_tokens": 256
  }'
```

Guard API принудительно использует модель, заданную в `LITELLM_MODEL`, и добавляет в ответ поле:

```json
{
  "guardrails": {
    "input": {},
    "output": {}
  }
}
```

## 15. Остановка

Остановить контейнеры:

```bash
docker compose down
```

Удалить контейнеры вместе с volume Ollama:

```bash
docker compose down -v
```

Вторая команда удалит скачанные модели Ollama.

## 16. Частые проблемы

### Guard API не находит классификатор

Ошибка:

```text
Classifier not found at /models/toxicity-classifier
```

Проверить локальную папку:

```bash
ls -lah models/toxicity-classifier
```

Проверить mount в контейнере:

```bash
docker compose exec guard-api ls -lah /models/toxicity-classifier
```

Если папки нет, сначала выполнить:

```bash
poetry run train-toxicity
```

### Poetry не устанавливает текущий проект

Проверить наличие:

```text
app/__init__.py
classifier/__init__.py
```

И конфигурацию пакетов в `pyproject.toml`:

```toml
[tool.poetry]
packages = [
    { include = "app" },
    { include = "classifier" }
]
```

### Не найдены зависимости обучения

Ошибка вида:

```text
ModuleNotFoundError: No module named 'datasets'
```

Установить группу:

```bash
poetry install --with train
```

После установки запускать без дополнительных флагов:

```bash
poetry run train-toxicity
```

### Ollama не видит GPU

```bash
docker compose exec ollama nvidia-smi
```

Также проверить:

```bash
docker info | grep -i runtime
```

### LiteLLM возвращает ошибку модели

Проверить, что Qwen скачана:

```bash
docker compose exec ollama ollama list
```

Проверить прямой ответ Ollama:

```bash
curl http://localhost:11434/api/tags
```

### Классификатор блокирует слишком много запросов

Повысить порог в `.env`:

```dotenv
TOXICITY_THRESHOLD=0.85
```

Перезапустить Guard API:

```bash
docker compose up -d --force-recreate guard-api
```

### Классификатор пропускает токсичные запросы

Понизить порог, например:

```dotenv
TOXICITY_THRESHOLD=0.60
```

Порог следует выбирать на отдельном тестовом наборе, а не только по нескольким ручным примерам.

## 17. Ограничения MVP

Текущий датасет маленький и учебный. Даже `accuracy = 1.0` на validation-наборе не означает, что классификатор надёжно работает на реальных сообщениях.

Для развития проекта нужны:

- отдельный test-набор, который не используется при обучении;
- больше разнообразных примеров;
- мат без оскорблений;
- цитаты токсичного текста;
- сарказм;
- скрытые оскорбления;
- контекст диалога;
- подбор threshold по бизнес-требованиям;
- confusion matrix;
- версионирование датасета и модели;
- тесты Guard API.