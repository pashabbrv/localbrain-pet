from pathlib import Path

import pytest

from app.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        ollama_api_host="127.0.0.1",
        ollama_port=11434,
        ollama_model="mistral:7b",
        embedding_model="nomic-embed-text",
        ollama_timeout_seconds=180.0,
        embedding_document_prefix="search_document: ",
        embedding_query_prefix="search_query: ",
        chroma_path=tmp_path / "chroma",
        chroma_collection="test_collection",
        knowledge_base_path=tmp_path / "knowledge_base",
        chunk_size=500,
        chunk_overlap=50,
        api_port=8000,
    )
