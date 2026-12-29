import sys

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings


class GenerateResponse(BaseModel):
    response: str = Field(min_length=1)


def generate(settings: Settings, prompt: str) -> str:
    url = f"{str(settings.ollama_base_url).rstrip('/')}/api/generate"

    response = httpx.post(
        url,
        json={
            "model": settings.ollama_model,
            "prompt": prompt,
            "stream": False,
        },
        timeout=settings.ollama_timeout_seconds,
        trust_env=False,
    )
    response.raise_for_status()

    result = GenerateResponse.model_validate_json(response.content)
    return result.response


def main() -> int:
    try:
        settings = Settings()
    except ValidationError:
        print("Некорректная конфигурация приложения.", file=sys.stderr)
        return 1

    try:
        answer = generate(
            settings,
            "Объясни одним предложением, что такое RAG.",
        )
    except httpx.ConnectError:
        print("Ollama недоступна. Проверьте запуск сервиса.", file=sys.stderr)
        return 1
    except httpx.TimeoutException:
        print("Превышено время ожидания ответа Ollama.", file=sys.stderr)
        return 1
    except httpx.HTTPStatusError as exc:
        print(
            f"Ollama вернула HTTP {exc.response.status_code}.",
            file=sys.stderr,
        )
        return 1
    except httpx.RequestError:
        print("Ошибка соединения с Ollama.", file=sys.stderr)
        return 1
    except ValidationError:
        print("Некорректный ответ Ollama.", file=sys.stderr)
        return 1

    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
