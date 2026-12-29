from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from app import main as main_module
from app import rag
from app.config import Settings
from app.main import MAX_UPLOAD_BYTES, create_app


@pytest.fixture
def embeddings_mock() -> Mock:
    embeddings = Mock(spec=Embeddings)

    embeddings.embed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    embeddings.embed_query.return_value = [1.0, 0.0]

    return embeddings


@pytest.fixture
def generator(monkeypatch: pytest.MonkeyPatch) -> Mock:
    generator = Mock(return_value="Test answer")
    monkeypatch.setattr(rag, "generate", generator)

    return generator


@pytest.fixture
def api_client(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    embeddings_mock: Mock,
    generator: Mock,
) -> Iterator[TestClient]:
    monkeypatch.setattr(
        main_module,
        "create_embeddings",
        Mock(return_value=embeddings_mock),
    )

    with TestClient(create_app(settings)) as client:
        yield client


def test_health(api_client: TestClient) -> None:
    response = api_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_empty_database(
    api_client: TestClient,
    generator: Mock,
    embeddings_mock: Mock,
) -> None:
    response = api_client.post(
        "/chat",
        json={"question": "Test question"},
    )

    assert response.status_code == 200
    assert response.json() == {"answer": "Я пока ничего не знаю"}

    generator.assert_not_called()
    embeddings_mock.embed_query.assert_not_called()


def test_ingest_and_chat(
    api_client: TestClient,
    generator: Mock,
) -> None:
    ingestion = api_client.post(
        "/ingest",
        files={
            "file": ("document.txt", b"Relevant information", "text/plain"),
        },
    )

    assert ingestion.status_code == 200
    assert ingestion.json() == {
        "source": "document.txt",
        "added": 1,
        "removed": 0,
        "total": 1,
    }

    response = api_client.post(
        "/chat",
        json={"question": "Test question"},
    )

    assert response.status_code == 200
    assert response.json() == {"answer": "Test answer"}

    generator.assert_called_once()

    prompt = generator.call_args.args[1]

    assert "Relevant information" in prompt
    assert "Test question" in prompt


def test_duplicate_ingestion(
    api_client: TestClient,
    embeddings_mock: Mock,
) -> None:
    files = {
        "file": ("document.md", b"# Test document", "text/markdown"),
    }

    first = api_client.post("/ingest", files=files)
    second = api_client.post("/ingest", files=files)

    assert first.status_code == 200
    assert first.json()["added"] == 1

    assert second.status_code == 200
    assert second.json() == {
        "source": "document.md",
        "added": 0,
        "removed": 0,
        "total": 1,
    }

    embeddings_mock.embed_documents.assert_called_once()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": 123},
        {"question": "a" * 2001},
        {"question": "Valid question", "unexpected": True},
    ],
)
def test_invalid_question(
    api_client: TestClient,
    generator: Mock,
    payload: dict[str, object],
) -> None:
    response = api_client.post("/chat", json=payload)

    assert response.status_code == 422

    generator.assert_not_called()


@pytest.mark.parametrize(
    ("filename", "content", "expected_status"),
    [
        ("document.pdf", b"Some text", 422),
        ("../document.txt", b"Some text", 422),
        ("empty.txt", b"", 422),
        ("blank.txt", b"   ", 422),
        ("invalid.txt", b"\xff", 422),
        ("binary.txt", b"data\x00", 422),
        ("large.txt", b"a" * (MAX_UPLOAD_BYTES + 1), 413),
    ],
)
def test_invalid_document(
    api_client: TestClient,
    embeddings_mock: Mock,
    filename: str,
    content: bytes,
    expected_status: int,
) -> None:
    response = api_client.post(
        "/ingest",
        files={"file": (filename, content, "text/plain")},
    )

    assert response.status_code == expected_status

    embeddings_mock.embed_documents.assert_not_called()


def test_missing_file(api_client: TestClient) -> None:
    response = api_client.post("/ingest")

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (httpx.ConnectError("Connection refused"), 503),
        (httpx.ReadTimeout("Request timed out"), 504),
        (ValueError("Invalid response"), 502),
    ],
)
def test_generation_error(
    api_client: TestClient,
    generator: Mock,
    error: Exception,
    expected_status: int,
) -> None:
    ingestion = api_client.post(
        "/ingest",
        files={"file": ("test.txt", b"Test context", "text/plain")},
    )

    assert ingestion.status_code == 200

    generator.side_effect = error

    response = api_client.post(
        "/chat",
        json={"question": "Test question"},
    )

    assert response.status_code == expected_status


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (httpx.ConnectError("Connection refused"), 503),
        (httpx.ReadTimeout("Request timed out"), 504),
        (ValueError("Invalid response"), 502),
    ],
)
def test_embedding_error(
    api_client: TestClient,
    embeddings_mock: Mock,
    generator: Mock,
    error: Exception,
    expected_status: int,
) -> None:
    ingestion = api_client.post(
        "/ingest",
        files={"file": ("test.txt", b"Test context", "text/plain")},
    )
    assert ingestion.status_code == 200

    embeddings_mock.embed_documents.side_effect = error
    embeddings_mock.embed_query.side_effect = error

    response = api_client.post(
        "/ingest",
        files={"file": ("another.txt", b"New context", "text/plain")},
    )
    assert response.status_code == expected_status

    response = api_client.post(
        "/chat",
        json={"question": "Test question"},
    )
    assert response.status_code == expected_status

    generator.assert_not_called()


def test_health_during_generation(
    api_client: TestClient,
    generator: Mock,
) -> None:
    ingestion = api_client.post(
        "/ingest",
        files={"file": ("test.txt", b"Test context", "text/plain")},
    )

    assert ingestion.status_code == 200

    started = Event()
    release = Event()

    def slow_generate(*_args: object, **_kwargs: object) -> str:
        started.set()

        if not release.wait(timeout=10):
            raise TimeoutError("Generation was not released")

        return "Test answer"

    generator.side_effect = slow_generate

    with ThreadPoolExecutor(max_workers=2) as executor:
        chat_future = executor.submit(
            api_client.post,
            "/chat",
            json={"question": "Test question"},
        )

        try:
            assert started.wait(timeout=5)

            health_future = executor.submit(
                api_client.get,
                "/health",
            )

            assert health_future.result(timeout=3).status_code == 200
            assert not chat_future.done()

        finally:
            release.set()

        assert chat_future.result(timeout=5).status_code == 200
