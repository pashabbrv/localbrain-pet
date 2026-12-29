from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

import test_ollama
from app.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        ollama_api_host="127.0.0.1",
        ollama_port=11434,
        ollama_model="mistral:7b",
        embedding_model="nomic-embed-text",
        ollama_timeout_seconds=180.0,
        chroma_path=tmp_path / "chroma",
        chroma_collection="test_collection",
        knowledge_base_path=tmp_path / "knowledge_base",
        api_port=8000,
    )


def test_generate(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
) -> None:
    url = "http://127.0.0.1:11434/api/generate"

    post = Mock(
        return_value=httpx.Response(
            200,
            json={"response": "Test answer"},
            request=httpx.Request("POST", url),
        )
    )
    monkeypatch.setattr(httpx, "post", post)

    result = test_ollama.generate(settings, "Test question")

    assert result == "Test answer"

    post.assert_called_once_with(
        url,
        json={
            "model": "mistral:7b",
            "prompt": "Test question",
            "stream": False,
        },
        timeout=180.0,
        trust_env=False,
    )


def test_generate_invalid_response(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
) -> None:
    response = httpx.Response(
        200,
        json={"unexpected": "value"},
        request=httpx.Request(
            "POST",
            "http://127.0.0.1:11434/api/generate",
        ),
    )
    monkeypatch.setattr(httpx, "post", Mock(return_value=response))

    with pytest.raises(ValidationError, match="response"):
        test_ollama.generate(settings, "Test question")


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (httpx.ConnectError("Connection refused"), "Ollama недоступна"),
        (httpx.ReadTimeout("Timeout"), "Превышено время ожидания"),
    ],
)
def test_main_network_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    settings: Settings,
    error: httpx.RequestError,
    message: str,
) -> None:
    monkeypatch.setattr(test_ollama, "Settings", Mock(return_value=settings))
    monkeypatch.setattr(httpx, "post", Mock(side_effect=error))

    assert test_ollama.main() == 1
    assert message in capsys.readouterr().err


def test_main_http_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    settings: Settings,
) -> None:
    response = httpx.Response(
        404,
        request=httpx.Request(
            "POST",
            "http://127.0.0.1:11434/api/generate",
        ),
    )
    monkeypatch.setattr(test_ollama, "Settings", Mock(return_value=settings))
    monkeypatch.setattr(httpx, "post", Mock(return_value=response))

    assert test_ollama.main() == 1
    assert "HTTP 404" in capsys.readouterr().err
