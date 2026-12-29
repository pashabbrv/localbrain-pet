import sys

import httpx

from app.config import Settings
from app.schemas import MAX_QUESTION_LENGTH, ChatResponse

EXIT_COMMANDS = {"exit", "quit", "выход"}


def ask(client: httpx.Client, question: str) -> str:
    response = client.post(
        "/chat",
        json={"question": question},
    )
    response.raise_for_status()

    result = ChatResponse.model_validate(response.json())
    answer = result.answer.strip()

    if not answer:
        raise ValueError("API returned an empty answer")

    return answer


def run_chat(client: httpx.Client) -> int:
    print("LocalBrain")
    print("Введите вопрос. Для выхода введите exit.\n")

    try:
        while True:
            question = input("Вы: ").strip()

            if question.casefold() in EXIT_COMMANDS:
                break

            if not question:
                continue

            if len(question) > MAX_QUESTION_LENGTH:
                print(
                    f"Вопрос должен содержать не более {MAX_QUESTION_LENGTH} символов.",
                    file=sys.stderr,
                )
                continue

            try:
                answer = ask(client, question)
                print(f"LocalBrain: {answer}\n")

            except httpx.TimeoutException:
                print(
                    "Превышено время ожидания ответа.",
                    file=sys.stderr,
                )

            except httpx.HTTPStatusError as exc:
                print(
                    f"Ошибка API: HTTP {exc.response.status_code}",
                    file=sys.stderr,
                )

            except httpx.RequestError:
                print(
                    "API недоступен. Проверьте, запущен ли сервер.",
                    file=sys.stderr,
                )

            except ValueError:
                print(
                    "Получен некорректный ответ API.",
                    file=sys.stderr,
                )

    except (KeyboardInterrupt, EOFError):
        print()

    print("До свидания!")

    return 0


def main() -> int:
    try:
        settings = Settings()
    except ValueError as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        return 1

    with httpx.Client(
        base_url=f"http://127.0.0.1:{settings.api_port}",
        timeout=settings.cli_timeout_seconds,
        trust_env=False,
    ) as client:
        return run_chat(client)


if __name__ == "__main__":
    raise SystemExit(main())
