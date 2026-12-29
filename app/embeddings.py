from typing import Annotated

import httpx
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, Field

from app.config import Settings


class EmbeddingResponse(BaseModel):
    embedding: list[Annotated[float, Field(strict=True, allow_inf_nan=False)]] = Field(min_length=1)


class LocalOllamaEmbeddings(OllamaEmbeddings):
    timeout_seconds: float = Field(gt=0)

    def _process_emb_response(self, input: str) -> list[float]:
        options = {} if self.num_gpu is None else {"num_gpu": self.num_gpu}

        response = httpx.post(
            f"{self.base_url}/api/embeddings",
            json={
                "model": self.model,
                "prompt": input,
                "options": options,
            },
            timeout=self.timeout_seconds,
            trust_env=False,
        )
        response.raise_for_status()

        return EmbeddingResponse.model_validate(response.json()).embedding


def get_embedding_prefixes(model: str) -> tuple[str, str]:
    model_name = model.split(":", 1)[0]

    if model_name in {"nomic-embed-text", "nomic-embed-text-v2-moe"}:
        return "search_document: ", "search_query: "

    return "", ""


def create_embeddings(settings: Settings) -> Embeddings:
    document_prefix, query_prefix = get_embedding_prefixes(settings.embedding_model)

    return LocalOllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
        embed_instruction=document_prefix,
        query_instruction=query_prefix,
        num_gpu=settings.embedding_num_gpu,
        timeout_seconds=settings.ollama_timeout_seconds,
    )
