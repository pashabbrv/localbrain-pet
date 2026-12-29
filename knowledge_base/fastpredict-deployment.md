# FastPredict

Микросервис для классификации ирисов. Загружает модель при старте, возвращает предсказание и вероятность класса, собирает метрики и позволяет сравнить два режима обработки запросов под нагрузкой.

**Стек** — Python 3.11, FastAPI, Uvicorn, Pydantic, Scikit-learn 1.7.2, NumPy, Joblib, Locust, Docker, Poetry. Для проверок используются pytest, Ruff, mypy и Bandit.

## Запуск

Для запуска через Docker необходимы Docker и Make. Устанавливать Python и библиотеки на хосте не нужно.

```bash
make docker-build
make docker-run
```

- API — http://localhost:8000
- Swagger — http://localhost:8000/docs
- Проверка доступности — http://localhost:8000/health
- Метрики — http://localhost:8000/metrics

Просмотр логов и остановка приложения.

```bash
docker logs fastpredict-8000
make docker-stop
```

Для локального запуска нужны Python 3.11, Poetry 2.5.1 и Make.

```bash
poetry install
poetry run pre-commit install
make run
```

Готовая модель находится в `artifacts/model.pkl`.

## Параметры запуска

| Параметр | Назначение | По умолчанию |
| --- | --- | --- |
| `INFERENCE_MODE` | Режим приложения (`direct` или `threadpool`) | `threadpool` |
| `MODE` | Режим для Makefile. Имеет приоритет над `INFERENCE_MODE` | Значение `INFERENCE_MODE` или `threadpool` |
| `PORT` | Порт на хосте | `8000` |
| `CONTAINER_NAME` | Имя Docker-контейнера | `fastpredict-<PORT>` |

При запуске контейнера внутренний порт остаётся 8000. Обязательных переменных окружения нет, файл `.env` не требуется.

Запуск на другом порту без тредпула.

```bash
make docker-run MODE=direct PORT=8001
make docker-stop PORT=8001
```

Для локального запуска используются параметры `MODE` и `PORT` команды `make run`. Если `MODE` не задан, Make учитывает переменную окружения `INFERENCE_MODE`. Разные порты дают разные имена контейнеров, поэтому оба режима можно запустить одновременно. Если имя переопределено через `CONTAINER_NAME`, при остановке нужно передать то же имя.

В Docker и при `make run` используется один worker Uvicorn, отключены access logs и задано по одному потоку для OMP, OpenBLAS и MKL. При остановке Docker сначала отправляет SIGTERM и ждёт до 15 секунд, Uvicorn получает до 10 секунд на завершение активных запросов.
