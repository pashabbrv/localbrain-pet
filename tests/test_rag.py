from collections.abc import Sequence
from unittest.mock import Mock

import httpx
import pytest
from chromadb.api.models.Collection import Collection
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from app import rag
from app.config import Settings
from app.ollama_client import generate
from app.vector_store import create_client, get_collection


def test_retrieves_three_chunks(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collection = get_collection(create_client(settings), settings)

    vectors: list[Sequence[float] | Sequence[int]] = [
        [1.0, 0.0],
        [2.0, 0.0],
        [3.0, 0.0],
        [10.0, 0.0],
    ]

    collection.add(
        ids=["1", "2", "3", "4"],
        documents=[
            "First relevant document",
            "Second relevant document",
            "Third relevant document",
            "Unrelated document",
        ],
        embeddings=vectors,
    )

    embeddings = Mock(spec=Embeddings)
    embeddings.embed_query.return_value = [0.0, 0.0]

    monkeypatch.setattr(
        rag,
        "create_embeddings",
        Mock(return_value=embeddings),
    )

    generator = Mock(return_value="Test answer")
    monkeypatch.setattr(rag, "generate", generator)

    bot = rag.create_rag_bot(settings)
    answer = bot.ask("Test question")

    assert answer == "Test answer"

    embeddings.embed_query.assert_called_once_with("Test question")
    generator.assert_called_once()

    args, kwargs = generator.call_args
    prompt = args[1]

    assert args[0] == settings
    assert kwargs["temperature"] == 0.2
    assert rag.UNKNOWN_ANSWER in kwargs["system_prompt"]

    assert "First relevant document" in prompt
    assert "Second relevant document" in prompt
    assert "Third relevant document" in prompt
    assert "Unrelated document" not in prompt
    assert "Test question" in prompt


def test_empty_collection(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collection = Mock(spec=Collection)
    collection.count.return_value = 0

    retriever = Mock(spec=BaseRetriever)
    generator = Mock()

    monkeypatch.setattr(rag, "generate", generator)

    bot = rag.RAGBot(settings, collection, retriever)

    assert bot.ask("Test question") == "Я пока ничего не знаю"

    retriever.invoke.assert_not_called()
    generator.assert_not_called()


@pytest.mark.parametrize("documents", [[], [Document(page_content="   ")]])
def test_empty_context(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    documents: list[Document],
) -> None:
    collection = Mock(spec=Collection)
    collection.count.return_value = 1

    retriever = Mock(spec=BaseRetriever)
    retriever.invoke.return_value = documents

    generator = Mock()
    monkeypatch.setattr(rag, "generate", generator)

    bot = rag.RAGBot(settings, collection, retriever)

    assert bot.ask("Test question") == "Я пока ничего не знаю"

    generator.assert_not_called()


@pytest.mark.parametrize("question", ["", " ", "\n\t"])
def test_empty_question(
    settings: Settings,
    question: str,
) -> None:
    collection = Mock(spec=Collection)
    retriever = Mock(spec=BaseRetriever)

    bot = rag.RAGBot(settings, collection, retriever)

    with pytest.raises(ValueError, match="Question must not be empty"):
        bot.ask(question)

    collection.count.assert_not_called()
    retriever.invoke.assert_not_called()


def test_generation_error(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collection = Mock(spec=Collection)
    collection.count.return_value = 1

    retriever = Mock(spec=BaseRetriever)
    retriever.invoke.return_value = [
        Document(page_content="Relevant context"),
    ]

    monkeypatch.setattr(
        rag,
        "generate",
        Mock(side_effect=httpx.ConnectError("Connection refused")),
    )

    bot = rag.RAGBot(settings, collection, retriever)

    with pytest.raises(httpx.ConnectError, match="Connection refused"):
        bot.ask("Test question")


def test_generate_with_temperature(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = f"{settings.ollama_base_url}/api/generate"

    post = Mock(
        return_value=httpx.Response(
            200,
            json={"response": "Test answer"},
            request=httpx.Request("POST", url),
        )
    )
    monkeypatch.setattr(httpx, "post", post)

    result = generate(
        settings,
        "Test prompt",
        temperature=0.2,
    )

    assert result == "Test answer"

    post.assert_called_once_with(
        url,
        json={
            "model": settings.ollama_model,
            "prompt": "Test prompt",
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=settings.ollama_timeout_seconds,
        trust_env=False,
    )


@pytest.mark.parametrize("answer", ["", "   "])
def test_empty_generation_response(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
) -> None:
    url = f"{settings.ollama_base_url}/api/generate"

    response = httpx.Response(
        200,
        json={"response": answer},
        request=httpx.Request("POST", url),
    )
    monkeypatch.setattr(httpx, "post", Mock(return_value=response))

    with pytest.raises(ValueError, match="Ollama returned an empty response"):
        generate(settings, "Test prompt")
