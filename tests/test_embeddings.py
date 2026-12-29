from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.embeddings import create_embeddings


@pytest.mark.parametrize("num_gpu", [0, 2, None])
def test_embedding_gpu_configuration(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    num_gpu: int | None,
) -> None:
    configured_settings = settings.model_copy(update={"embedding_num_gpu": num_gpu})
    url = f"{settings.ollama_base_url}/api/embeddings"

    post = Mock(
        return_value=httpx.Response(
            200,
            json={"embedding": [1.0, 0.0]},
            request=httpx.Request("POST", url),
        )
    )
    monkeypatch.setattr(httpx, "post", post)

    result = create_embeddings(configured_settings)

    assert result.embed_query("Test question") == [1.0, 0.0]
    post.assert_called_once_with(
        url,
        json={
            "model": settings.embedding_model,
            "prompt": "search_query: Test question",
            "options": {} if num_gpu is None else {"num_gpu": num_gpu},
        },
        timeout=settings.ollama_timeout_seconds,
        trust_env=False,
    )


@pytest.mark.parametrize(
    ("model", "prefix"),
    [
        ("nomic-embed-text", "search_document: "),
        ("bge-m3", ""),
    ],
)
def test_document_embedding_prefix(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    prefix: str,
) -> None:
    configured_settings = settings.model_copy(update={"embedding_model": model})
    url = f"{settings.ollama_base_url}/api/embeddings"
    post = Mock(
        return_value=httpx.Response(
            200,
            json={"embedding": [1.0, 0.0]},
            request=httpx.Request("POST", url),
        )
    )
    monkeypatch.setattr(httpx, "post", post)

    result = create_embeddings(configured_settings)

    assert result.embed_documents(["First", "Second"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert [call.kwargs["json"]["prompt"] for call in post.call_args_list] == [
        f"{prefix}First",
        f"{prefix}Second",
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"embedding": []},
        {"embedding": ["1.0"]},
        {"embedding": [True]},
    ],
)
def test_invalid_embedding_response(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, object],
) -> None:
    url = f"{settings.ollama_base_url}/api/embeddings"
    post = Mock(
        return_value=httpx.Response(
            200,
            json=payload,
            request=httpx.Request("POST", url),
        )
    )
    monkeypatch.setattr(httpx, "post", post)

    with pytest.raises(ValidationError, match="embedding"):
        create_embeddings(settings).embed_query("Test question")


def test_non_finite_embedding_response(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = f"{settings.ollama_base_url}/api/embeddings"
    post = Mock(
        return_value=httpx.Response(
            200,
            content=b'{"embedding":[1e999]}',
            request=httpx.Request("POST", url),
        )
    )
    monkeypatch.setattr(httpx, "post", post)

    with pytest.raises(ValidationError, match="finite"):
        create_embeddings(settings).embed_query("Test question")


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("Connection refused"),
        httpx.ReadTimeout("Request timed out"),
    ],
)
def test_embedding_network_error(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    error: httpx.RequestError,
) -> None:
    monkeypatch.setattr(httpx, "post", Mock(side_effect=error))

    with pytest.raises(type(error)):
        create_embeddings(settings).embed_query("Test question")
