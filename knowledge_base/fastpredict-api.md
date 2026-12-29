# FastPredict — API

## API

Методы работают без авторизации. Ответы и ошибки возвращаются в JSON.

### 1. Предсказание

`POST /predict`

Принимает четыре обязательных признака (длину и ширину чашелистика и лепестка в сантиметрах). Значения должны быть положительными конечными числами JSON и не превышать `MAX_FEATURE = 3.4028234663852886e38` (максимальное конечное значение float32). Это техническая граница числового диапазона.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

Тот же запрос в Windows PowerShell.

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

Пример ответа (`200 OK`).

```json
{"prediction": "setosa", "confidence": 0.9808127381969137}
```

Возможные классы — `setosa`, `versicolor`, `virginica`. Поле `confidence` содержит вероятность предсказанного класса от 0 до 1. При некорректных данных возвращается `422`. Если сервис уже запущен, но модели в памяти нет, возвращается `503`. Отсутствующий, повреждённый или несовместимый `model.pkl` приводит к ошибке запуска до обработки HTTP-запросов.

### 2. Проверка доступности

`GET /health`

```bash
curl http://localhost:8000/health
```

Успешный ответ будет таким.

```json
{"status": "ok", "model_loaded": true}
```

### 3. Метрики

`GET /metrics`

```bash
curl http://localhost:8000/metrics
```

Возвращает общую статистику и те же показатели отдельно для POST `/predict` (в объекте `predictions`).

| Поле | Назначение |
| --- | --- |
| `total_requests` | Число завершённых запросов |
| `failed_requests` | Число ответов с кодом от 400 |
| `average_response_time_ms` | Среднее время обработки, мс |
| `status_codes` | Распределение по HTTP-кодам |
| `inference_mode` | Режим приложения (на верхнем уровне ответа) |

Статистика хранится отдельно в каждом worker и обнуляется при перезапуске. Запросы к `/health` и `/metrics` входят в общую статистику.
