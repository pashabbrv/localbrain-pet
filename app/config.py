from pathlib import Path

from pydantic import Field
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

    chroma_path: Path
    chroma_collection: str = Field(min_length=1)
    knowledge_base_path: Path

    api_port: int = Field(ge=1, le=65535)

    @property
    def ollama_base_url(self) -> str:
        return f"http://{self.ollama_api_host}:{self.ollama_port}"
