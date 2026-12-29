from pathlib import Path
from typing import Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_api_host: str = Field(min_length=1)
    ollama_port: int = Field(ge=1, le=65535)
    ollama_model: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    ollama_timeout_seconds: float = Field(gt=0)

    embedding_document_prefix: str
    embedding_query_prefix: str

    chroma_path: Path
    chroma_collection: str = Field(min_length=1)
    knowledge_base_path: Path

    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)

    api_port: int = Field(ge=1, le=65535)

    @property
    def ollama_base_url(self) -> str:
        return f"http://{self.ollama_api_host}:{self.ollama_port}"

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size")
        return self
