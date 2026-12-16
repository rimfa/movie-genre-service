
# Movie Genre Classification Service

Проект команды smurfik для классификации жанров фильмов по изображениям постеров.

## Модель

- Архитектура: ConvNeXt-Tiny
- Тип задачи: multi-label классификация
- Количество жанров: 23
- Порог классификации: 0.40
- Macro-F1 на validation: 0.3240
- Micro-F1 на validation: 0.4596
- Версия модели: 1.0

В качестве входных данных используется изображение постера. На выходе сервис возвращает предполагаемые жанры с вероятностями.

## Структура проекта

- `app/main.py` — FastAPI-сервис
- `tests/test_api.py` — автоматические тесты
- `artifacts/` — веса модели, метаданные, эталонные предсказания
- `train.py` — скрипт повторного обучения
- `requirements.txt` — зависимости сервиса
- `requirements-train.txt` — зависимости обучения
- `Dockerfile` — инструкция сборки контейнера
- `reports/` — результаты сравнения моделей

## Запуск локально

Установить Git LFS и получить файлы модели:

```bash
git lfs pull
```

Создать виртуальное окружение и установить зависимости:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Запустить сервис:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Документация API: http://localhost:8000/docs

## Эндпоинты

- `GET /health` — состояние сервиса и версия модели
- `GET /model-info` — информация о модели
- `POST /predict` — классификация загруженного постера

Пример запроса:

```bash
curl -X POST \
  -F "file=@artifacts/etalon_images/950500.jpg" \
  http://localhost:8000/predict
```

Некорректное изображение или отсутствие обязательного файла возвращает HTTP 422.

## Тестирование

```bash
python -m pytest -q tests
```

Результат проверки: 5 passed.

## Запуск через Docker

Собрать образ:

```bash
docker build -t movie-genre-service:v1 .
```

Запустить контейнер:

```bash
docker run --rm -p 8000:8000 \
  --name movie-genre-api movie-genre-service:v1
```

Открыть http://localhost:8000/docs

Работа API проверена внутри контейнера на эталонном постере.

## Повторное обучение

Полный датасет не включён в Git-репозиторий.

Подготовить:
- `data/MovieGenre.csv`
- `data/images.zip`

Установить зависимости:

```bash
pip install -r requirements-train.txt
```

Запустить обучение:

```bash
python train.py \
  --csv data/MovieGenre.csv \
  --archive data/images.zip
```

Результаты сохраняются отдельно в `artifacts/retrained/`, чтобы не перезаписывать проверенную модель версии 1.0.

## Данные

Источник: Kaggle — Movie Genre from its Poster.

https://www.kaggle.com/datasets/neha1703/movie-genre-from-its-poster

## Версионирование

Основная версия модели: 1.0.

Для хранения весов используется Git LFS.


## Демонстрация отката версии сервиса

Для проверки механизма rollback были подготовлены два Docker-образа:

- `movie-genre-service:v1.0` — исходная рабочая версия API.
- `movie-genre-service:v1.1` — обновлённая версия API с полем `service_version`.

Версия обученной модели в обоих случаях — 1.0.

### Запуск v1.1

```bash
docker run --rm -d -p 8000:8000 \
  --name movie-genre-api-v11 movie-genre-service:v1.1
```

Проверка:

```bash
curl http://localhost:8000/health
```

Результат:

```json
{
  "status": "ok",
  "service_version": "1.1",
  "model_version": "1.0"
}
```

### Откат на v1.0

Останавливаем обновлённый сервис:

```bash
docker stop movie-genre-api-v11
```

Запускаем предыдущую версию:

```bash
docker run --rm -d -p 8000:8000 \
  --name movie-genre-api-v10 movie-genre-service:v1.0
```

Проверяем восстановленную версию:

```bash
curl http://localhost:8000/health
```

Полученный результат:

```json
{
  "status": "ok",
  "model_version": "1.0"
}
```

HTTP-статус: 200 OK.

**Результат:** откат развёртывания с версии сервиса 1.1 на 1.0 выполнен успешно. Работоспособность API после отката подтверждена.

