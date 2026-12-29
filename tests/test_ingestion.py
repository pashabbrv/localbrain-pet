import pytest
from chromadb.api.models.Collection import Collection
from langchain_core.embeddings import Embeddings
from pydantic import ValidationError

from app.config import Settings
from app.ingestion import ingest_document, list_documents, split_text
from app.vector_store import create_client, get_collection


class FakeEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.fail = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise ValueError("Embedding failed")

        self.calls.append(texts.copy())
        return [[float(len(text)), 1.0, 0.5] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0, 0.5]


@pytest.fixture
def collection(settings: Settings) -> Collection:
    return get_collection(create_client(settings), settings)


@pytest.fixture
def embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


def test_split_text(settings: Settings) -> None:
    text = "".join(f"{index:04d}" for index in range(300))

    chunks = split_text(text, settings)

    assert len(chunks) == 3
    assert chunks[0] == text[:500]
    assert chunks[1] == text[450:950]
    assert chunks[2] == text[900:]


def test_empty_document(settings: Settings) -> None:
    with pytest.raises(ValueError, match="Document is empty"):
        split_text("   ", settings)


def test_invalid_chunk_overlap(settings: Settings) -> None:
    values = settings.model_dump()
    values["chunk_overlap"] = values["chunk_size"]

    with pytest.raises(
        ValidationError,
        match="Chunk overlap must be smaller than chunk size",
    ):
        Settings.model_validate(values)


def test_list_documents(settings: Settings) -> None:
    directory = settings.knowledge_base_path
    directory.mkdir()

    (directory / "first.txt").write_text("Text", encoding="utf-8")
    (directory / "second.md").write_text("Markdown", encoding="utf-8")
    (directory / "ignored.pdf").touch()

    files = list_documents(directory)

    assert [path.name for path in files] == [
        "first.txt",
        "second.md",
    ]


def test_ingest_document(
    settings: Settings,
    collection: Collection,
    embeddings: FakeEmbeddings,
) -> None:
    result = ingest_document(
        "document.txt",
        "Example document",
        settings,
        collection,
        embeddings,
    )

    assert result.added == 1
    assert result.removed == 0
    assert result.total == 1

    records = collection.get(
        include=["documents", "metadatas", "embeddings"],
    )

    assert records["documents"] == ["Example document"]
    assert records["metadatas"] == [{"source": "document.txt", "chunk_index": 0}]
    assert records["embeddings"] is not None
    assert len(records["embeddings"]) == 1
    assert embeddings.calls == [["Example document"]]


def test_repeated_ingestion(
    settings: Settings,
    collection: Collection,
    embeddings: FakeEmbeddings,
) -> None:
    for _ in range(2):
        result = ingest_document(
            "document.txt",
            "Same document",
            settings,
            collection,
            embeddings,
        )

    assert collection.count() == 1
    assert result.added == 0
    assert result.removed == 0
    assert embeddings.calls == [["Same document"]]


def test_updated_document(
    settings: Settings,
    collection: Collection,
    embeddings: FakeEmbeddings,
) -> None:
    ingest_document(
        "document.txt",
        "Old content",
        settings,
        collection,
        embeddings,
    )

    result = ingest_document(
        "document.txt",
        "New content",
        settings,
        collection,
        embeddings,
    )

    assert result.added == 1
    assert result.removed == 1
    assert collection.count() == 1
    assert collection.get()["documents"] == ["New content"]


def test_failed_update_preserves_existing_document(
    settings: Settings,
    collection: Collection,
    embeddings: FakeEmbeddings,
) -> None:
    ingest_document(
        "document.txt",
        "Old content",
        settings,
        collection,
        embeddings,
    )

    embeddings.fail = True

    with pytest.raises(ValueError, match="Embedding failed"):
        ingest_document(
            "document.txt",
            "New content",
            settings,
            collection,
            embeddings,
        )

    assert collection.count() == 1
    assert collection.get()["documents"] == ["Old content"]


def test_unsupported_extension(
    settings: Settings,
    collection: Collection,
    embeddings: FakeEmbeddings,
) -> None:
    with pytest.raises(
        ValueError,
        match="Only .txt and .md files are supported",
    ):
        ingest_document(
            "document.pdf",
            "Example",
            settings,
            collection,
            embeddings,
        )

    assert collection.count() == 0
    assert embeddings.calls == []


def test_collection_embedding_model_mismatch(
    settings: Settings,
    collection: Collection,
) -> None:
    changed_settings = settings.model_copy(
        update={"embedding_model": "different-model"},
    )

    with pytest.raises(
        ValueError,
        match="Collection uses a different embedding configuration",
    ):
        get_collection(
            create_client(changed_settings),
            changed_settings,
        )

    assert collection.count() == 0
