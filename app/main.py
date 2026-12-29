import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
import uvicorn
from chromadb.errors import ChromaError
from fastapi import FastAPI, HTTPException, Request, UploadFile
from langchain_core.embeddings import Embeddings
from starlette.concurrency import run_in_threadpool

from app.config import Settings
from app.embeddings import create_embeddings
from app.ingestion import SUPPORTED_EXTENSIONS, ingest_document
from app.rag import RAGBot, create_rag_bot
from app.schemas import ChatRequest, ChatResponse, HealthResponse, IngestResponse

MAX_UPLOAD_BYTES = 256 * 1024


@dataclass(slots=True)
class AppResources:
    settings: Settings
    bot: RAGBot
    embeddings: Embeddings
    lock: asyncio.Lock


def get_resources(request: Request) -> AppResources:
    resources = getattr(request.app.state, "resources", None)

    if not isinstance(resources, AppResources):
        raise HTTPException(
            status_code=503,
            detail="Service is not initialized",
        )

    return resources


@asynccontextmanager
async def service_operation(resources: AppResources) -> AsyncIterator[None]:
    async with resources.lock:
        try:
            yield

        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=504,
                detail="Ollama request timed out",
            ) from exc

        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=503,
                detail="Ollama is unavailable",
            ) from exc

        except (httpx.HTTPStatusError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail="Invalid response from inference service",
            ) from exc

        except ChromaError as exc:
            raise HTTPException(
                status_code=503,
                detail="Vector database is unavailable",
            ) from exc


async def read_document(file: UploadFile) -> tuple[str, str]:
    filename = file.filename

    if (
        not filename
        or filename != filename.strip()
        or len(filename) > 255
        or any(char in filename for char in '/\\<>:"|?*\x00')
        or any(ord(char) < 32 for char in filename)
    ):
        raise HTTPException(
            status_code=422,
            detail="Invalid filename",
        )

    if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail="Only TXT and MD files are supported",
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File is too large",
        )

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail="File must be encoded in UTF-8",
        ) from exc

    if not text.strip() or "\x00" in text:
        raise HTTPException(
            status_code=422,
            detail="File must contain valid non-empty text",
        )

    return filename, text


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings if settings is not None else Settings()

        embeddings = await run_in_threadpool(create_embeddings, config)

        bot = await run_in_threadpool(
            create_rag_bot,
            config,
            embeddings=embeddings,
        )

        app.state.resources = AppResources(
            settings=config,
            bot=bot,
            embeddings=embeddings,
            lock=asyncio.Lock(),
        )

        try:
            yield
        finally:
            app.state.resources = None

    app = FastAPI(
        title="LocalBrain",
        description="Local RAG assistant powered by Ollama and ChromaDB",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        get_resources(request)

        return HealthResponse(status="ok")

    @app.post("/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        resources = get_resources(request)

        async with service_operation(resources):
            answer = await run_in_threadpool(
                resources.bot.ask,
                body.question,
            )

        return ChatResponse(answer=answer)

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(file: UploadFile, request: Request) -> IngestResponse:
        resources = get_resources(request)
        source, text = await read_document(file)

        async with service_operation(resources):
            result = await run_in_threadpool(
                ingest_document,
                source=source,
                text=text,
                settings=resources.settings,
                collection=resources.bot.collection,
                embeddings=resources.embeddings,
            )

        return IngestResponse(
            source=source,
            added=result.added,
            removed=result.removed,
            total=result.total,
        )

    return app


app = create_app()


def main() -> None:
    settings = Settings()

    uvicorn.run(
        create_app(settings),
        host="127.0.0.1",
        port=settings.api_port,
        workers=1,
    )


if __name__ == "__main__":
    main()
