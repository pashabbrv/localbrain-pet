import json
from unittest.mock import MagicMock, Mock

import httpx
import pytest

import main as cli
from app.config import Settings


def test_ask() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/chat"
        assert json.loads(request.content) == {
            "question": "Test question",
        }

        return httpx.Response(
            200,
            json={"answer": "Test answer"},
        )

    with httpx.Client(
        base_url="http://localhost",
        transport=httpx.MockTransport(handler),
    ) as client:
        assert cli.ask(client, "Test question") == "Test answer"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"answer": ""},
        {"answer": "   "},
        {"answer": 123},
    ],
)
def test_invalid_response(payload: dict[str, object]) -> None:
    handler = Mock(
        return_value=httpx.Response(200, json=payload),
    )

    with (
        httpx.Client(
            base_url="http://localhost",
            transport=httpx.MockTransport(handler),
        ) as client,
        pytest.raises(ValueError),
    ):
        cli.ask(client, "Test question")


def test_chat_loop(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "builtins.input",
        Mock(side_effect=["   ", "Test question", "exit"]),
    )

    handler = Mock(
        return_value=httpx.Response(
            200,
            json={"answer": "Test answer"},
        ),
    )

    with httpx.Client(
        base_url="http://localhost",
        transport=httpx.MockTransport(handler),
    ) as client:
        assert cli.run_chat(client) == 0

    handler.assert_called_once()

    output = capsys.readouterr().out

    assert "LocalBrain: Test answer" in output
    assert "До свидания!" in output


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (
            httpx.ConnectError("Connection refused"),
            "API недоступен",
        ),
        (
            httpx.ReadTimeout("Timeout"),
            "Превышено время ожидания",
        ),
        (
            httpx.Response(503),
            "Ошибка API: HTTP 503",
        ),
        (
            httpx.Response(200, json={"unexpected": "value"}),
            "Получен некорректный ответ API",
        ),
    ],
)
def test_chat_continues_after_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: Exception | httpx.Response,
    message: str,
) -> None:
    monkeypatch.setattr(
        "builtins.input",
        Mock(
            side_effect=[
                "First question",
                "Second question",
                "exit",
            ]
        ),
    )

    handler = Mock(
        side_effect=[
            failure,
            httpx.Response(200, json={"answer": "Recovered answer"}),
        ]
    )

    with httpx.Client(
        base_url="http://localhost",
        transport=httpx.MockTransport(handler),
    ) as client:
        assert cli.run_chat(client) == 0

    captured = capsys.readouterr()

    assert message in captured.err
    assert "Recovered answer" in captured.out
    assert handler.call_count == 2


@pytest.mark.parametrize("command", ["exit", "quit", "выход", "EXIT"])
def test_exit_command(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    monkeypatch.setattr(
        "builtins.input",
        Mock(return_value=command),
    )

    handler = Mock()

    with httpx.Client(
        base_url="http://localhost",
        transport=httpx.MockTransport(handler),
    ) as client:
        assert cli.run_chat(client) == 0

    handler.assert_not_called()


@pytest.mark.parametrize("error", [EOFError(), KeyboardInterrupt()])
def test_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    monkeypatch.setattr(
        "builtins.input",
        Mock(side_effect=error),
    )

    handler = Mock()

    with httpx.Client(
        base_url="http://localhost",
        transport=httpx.MockTransport(handler),
    ) as client:
        assert cli.run_chat(client) == 0

    handler.assert_not_called()


def test_long_question(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "builtins.input",
        Mock(side_effect=["a" * 2001, "exit"]),
    )

    handler = Mock()

    with httpx.Client(
        base_url="http://localhost",
        transport=httpx.MockTransport(handler),
    ) as client:
        assert cli.run_chat(client) == 0

    handler.assert_not_called()

    assert "2000" in capsys.readouterr().err


def test_main_uses_settings(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = settings.model_copy(
        update={
            "api_port": 9000,
            "cli_timeout_seconds": 120.0,
        }
    )

    monkeypatch.setattr(
        cli,
        "Settings",
        Mock(return_value=config),
    )

    client = MagicMock()
    factory = Mock(return_value=client)
    monkeypatch.setattr(cli.httpx, "Client", factory)

    chat = Mock(return_value=0)
    monkeypatch.setattr(cli, "run_chat", chat)

    assert cli.main() == 0

    factory.assert_called_once_with(
        base_url="http://127.0.0.1:9000",
        timeout=120.0,
        trust_env=False,
    )

    chat.assert_called_once_with(
        client.__enter__.return_value,
    )
