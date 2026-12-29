import argparse
import sys
from collections.abc import Sequence

import httpx
from chromadb.errors import ChromaError
from pydantic import BaseModel

import ingest
from app.config import Settings
from app.embeddings import create_embeddings
from app.ingestion import list_documents


class ModelInfo(BaseModel):
    name: str


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


class PullProgress(BaseModel):
    status: str | None = None
    error: str | None = None


def normalize_model_name(name: str) -> str:
    if ":" not in name.rsplit("/", 1)[-1]:
        return f"{name}:latest"

    return name


def get_missing_models(
    client: httpx.Client,
    models: Sequence[str],
) -> list[str]:
    response = client.get("/api/tags")
    response.raise_for_status()

    result = ModelsResponse.model_validate(response.json())

    installed = {normalize_model_name(model.name) for model in result.models}

    return [model for model in models if normalize_model_name(model) not in installed]


def pull_model(client: httpx.Client, model: str) -> None:
    print(f"Downloading model: {model}", flush=True)

    completed = False

    with client.stream(
        "POST",
        "/api/pull",
        json={"model": model, "stream": True},
    ) as response:
        response.raise_for_status()

        for line in response.iter_lines():
            if not line:
                continue

            progress = PullProgress.model_validate_json(line)

            if progress.error:
                raise RuntimeError(progress.error)

            if progress.status == "success":
                completed = True

    if not completed:
        raise RuntimeError(f"Model download did not complete: {model}")

    print(f"Model downloaded: {model}", flush=True)


def warm_models(
    client: httpx.Client,
    settings: Settings,
) -> None:
    print(
        f"Warming up LLM: {settings.ollama_model}",
        flush=True,
    )

    response = client.post(
        "/api/generate",
        json={
            "model": settings.ollama_model,
            "stream": False,
        },
    )
    response.raise_for_status()

    if response.json().get("done") is not True:
        raise ValueError("LLM warmup did not complete")

    print(
        f"Warming up embeddings: {settings.embedding_model}",
        flush=True,
    )

    embeddings = create_embeddings(settings)
    vector = embeddings.embed_query("LocalBrain warmup")

    if not vector:
        raise ValueError("Embedding warmup returned an empty vector")

    print("Both models are ready.", flush=True)


def bootstrap(
    settings: Settings,
    *,
    download_only: bool = False,
) -> int:
    models = [
        settings.ollama_model,
        settings.embedding_model,
    ]

    with httpx.Client(
        base_url=settings.ollama_base_url,
        timeout=settings.ollama_timeout_seconds,
        trust_env=False,
    ) as client:
        missing = get_missing_models(client, models)

        if download_only:
            for model in missing:
                pull_model(client, model)

            print("Required models are installed.", flush=True)
            return 0

        if missing:
            print(
                f"Missing models: {', '.join(missing)}. Run make docker-models first.",
                file=sys.stderr,
            )
            return 1

        warm_models(client, settings)

    if not list_documents(settings.knowledge_base_path):
        print("Knowledge base is empty.", flush=True)
        return 0

    return ingest.main()


def main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--download-only",
        action="store_true",
    )

    args = parser.parse_args()

    try:
        return bootstrap(
            Settings(),
            download_only=args.download_only,
        )

    except (
        httpx.HTTPError,
        ChromaError,
        OSError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"Bootstrap failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
