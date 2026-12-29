import json
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.embeddings import Embeddings

from app import bootstrap
from app.config import Settings


def test_get_missing_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/tags"

        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "bge-m3:latest"},
                ],
            },
        )

    with httpx.Client(
        base_url="http://ollama",
        transport=httpx.MockTransport(handler),
    ) as client:
        result = bootstrap.get_missing_models(
            client,
            ["bge-m3", "mistral:7b"],
        )

    assert result == ["mistral:7b"]


def test_pull_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/pull"
        assert json.loads(request.content) == {
            "model": "mistral:7b",
            "stream": True,
        }

        return httpx.Response(
            200,
            content=(b'{"status":"pulling manifest"}\n{"status":"success"}\n'),
        )

    with httpx.Client(
        base_url="http://ollama",
        transport=httpx.MockTransport(handler),
    ) as client:
        bootstrap.pull_model(client, "mistral:7b")


def test_pull_model_error() -> None:
    handler = Mock(
        return_value=httpx.Response(
            200,
            content=b'{"error":"Download failed"}\n',
        ),
    )

    with (
        httpx.Client(
            base_url="http://ollama",
            transport=httpx.MockTransport(handler),
        ) as client,
        pytest.raises(RuntimeError, match="Download failed"),
    ):
        bootstrap.pull_model(client, "mistral:7b")


def test_incomplete_download() -> None:
    handler = Mock(
        return_value=httpx.Response(
            200,
            content=b'{"status":"pulling manifest"}\n',
        ),
    )

    with (
        httpx.Client(
            base_url="http://ollama",
            transport=httpx.MockTransport(handler),
        ) as client,
        pytest.raises(RuntimeError, match="download did not complete"),
    ):
        bootstrap.pull_model(client, "mistral:7b")


def test_warm_models(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embeddings = Mock(spec=Embeddings)
    embeddings.embed_query.return_value = [1.0, 0.0]

    monkeypatch.setattr(
        bootstrap,
        "create_embeddings",
        Mock(return_value=embeddings),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"

        assert json.loads(request.content) == {
            "model": settings.ollama_model,
            "stream": False,
        }

        embeddings.embed_query.assert_not_called()

        return httpx.Response(
            200,
            json={"done": True},
        )

    with httpx.Client(
        base_url="http://ollama",
        transport=httpx.MockTransport(handler),
    ) as client:
        bootstrap.warm_models(client, settings)

    embeddings.embed_query.assert_called_once_with("LocalBrain warmup")


def test_empty_embedding_warmup(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embeddings = Mock(spec=Embeddings)
    embeddings.embed_query.return_value = []

    monkeypatch.setattr(
        bootstrap,
        "create_embeddings",
        Mock(return_value=embeddings),
    )

    handler = Mock(
        return_value=httpx.Response(
            200,
            json={"done": True},
        ),
    )

    with (
        httpx.Client(
            base_url="http://ollama",
            transport=httpx.MockTransport(handler),
        ) as client,
        pytest.raises(ValueError, match="empty vector"),
    ):
        bootstrap.warm_models(client, settings)


def test_missing_models_prevents_bootstrap(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bootstrap,
        "get_missing_models",
        Mock(return_value=[settings.ollama_model]),
    )

    warmup = Mock()
    monkeypatch.setattr(bootstrap, "warm_models", warmup)

    assert bootstrap.bootstrap(settings) == 1

    warmup.assert_not_called()
