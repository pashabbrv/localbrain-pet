from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.embeddings import Embeddings

from app.config import Settings


def create_embeddings(settings: Settings) -> Embeddings:
    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
        embed_instruction=settings.embedding_document_prefix,
        query_instruction=settings.embedding_query_prefix,
    )
