import sys

import httpx

from app.config import Settings
from app.ollama_client import generate as generate


def main() -> int:
    try:
        settings = Settings()
        answer = generate(
            settings,
            "Что такое машинное обучение? Ответь кратко.",
        )

    except httpx.TimeoutException:
        print("Превышено время ожидания ответа Ollama.", file=sys.stderr)
        return 1

    except httpx.ConnectError:
        print("Ollama недоступна.", file=sys.stderr)
        return 1

    except httpx.HTTPStatusError as exc:
        print(f"Ошибка HTTP {exc.response.status_code}", file=sys.stderr)
        return 1

    except (httpx.RequestError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    print(answer)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
