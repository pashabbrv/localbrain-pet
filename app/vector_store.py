import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings

from app.config import Settings


def create_client(settings: Settings) -> ClientAPI:
    return chromadb.PersistentClient(
        path=str(settings.chroma_path),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_collection(client: ClientAPI, settings: Settings) -> Collection:
    metadata = {
        "embedding_model": settings.embedding_model,
        "document_prefix": settings.embedding_document_prefix,
        "query_prefix": settings.embedding_query_prefix,
    }

    collection = client.get_or_create_collection(
        name=settings.chroma_collection,
        embedding_function=None,
        metadata=metadata,
    )

    stored_metadata = collection.metadata or {}

    if any(stored_metadata.get(key) != value for key, value in metadata.items()):
        raise ValueError(
            "Collection uses a different embedding configuration. "
            "Choose a new Chroma collection and reindex the documents."
        )

    return collection
