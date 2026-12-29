from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path

from chromadb.api.models.Collection import Collection
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings

SUPPORTED_EXTENSIONS = {".txt", ".md"}


@dataclass(frozen=True)
class IngestResult:
    added: int
    removed: int
    total: int


def list_documents(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def split_text(text: str, settings: Settings) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    chunks = splitter.split_text(text)

    if not chunks:
        raise ValueError("Document is empty")

    return chunks


def make_chunk_id(source: str, index: int, text: str) -> str:
    content = f"{source}\0{index}\0{text}"
    return sha256(content.encode("utf-8")).hexdigest()


def ingest_document(
    source: str,
    text: str,
    settings: Settings,
    collection: Collection,
    embeddings: Embeddings,
) -> IngestResult:
    if Path(source).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("Only .txt and .md files are supported")

    chunks = split_text(text, settings)
    ids = [make_chunk_id(source, index, chunk) for index, chunk in enumerate(chunks)]

    existing = collection.get(
        where={"source": source},
        include=[],
    )
    existing_ids = set(existing["ids"])

    missing = [index for index, chunk_id in enumerate(ids) if chunk_id not in existing_ids]

    if missing:
        new_chunks = [chunks[index] for index in missing]
        vectors = embeddings.embed_documents(new_chunks)

        if (
            len(vectors) != len(new_chunks)
            or any(not vector for vector in vectors)
            or any(not isfinite(value) for vector in vectors for value in vector)
            or len({len(vector) for vector in vectors}) != 1
        ):
            raise ValueError("Invalid embeddings returned by the model")

        vectors_for_db: list[Sequence[float] | Sequence[int]] = list(vectors)

        collection.add(
            ids=[ids[index] for index in missing],
            embeddings=vectors_for_db,
            documents=new_chunks,
            metadatas=[
                {
                    "source": source,
                    "chunk_index": index,
                }
                for index in missing
            ],
        )

    stale_ids = sorted(existing_ids - set(ids))

    if stale_ids:
        collection.delete(ids=stale_ids)

    return IngestResult(
        added=len(missing),
        removed=len(stale_ids),
        total=len(chunks),
    )
