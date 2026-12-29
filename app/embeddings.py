from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.embeddings import Embeddings

from app.config import Settings


def get_embedding_prefixes(model: str) -> tuple[str, str]:
    model_name = model.split(":", 1)[0]

    if model_name in {"nomic-embed-text", "nomic-embed-text-v2-moe"}:
        return "search_document: ", "search_query: "

    return "", ""


def create_embeddings(settings: Settings) -> Embeddings:
    document_prefix, query_prefix = get_embedding_prefixes(settings.embedding_model)

    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
        embed_instruction=document_prefix,
        query_instruction=query_prefix,
        num_gpu=settings.embedding_num_gpu,
    )
