import sys

import httpx
from chromadb.errors import ChromaError

from app.config import Settings
from app.embeddings import create_embeddings
from app.ingestion import ingest_document, list_documents
from app.vector_store import create_client, get_collection


def main() -> int:
    try:
        settings = Settings()
        files = list_documents(settings.knowledge_base_path)

        if not files:
            print("В базе знаний нет текстовых файлов.", file=sys.stderr)
            return 1

        client = create_client(settings)
        collection = get_collection(client, settings)
        embeddings = create_embeddings(settings)

    except (OSError, ValueError, ChromaError, httpx.HTTPError) as exc:
        print(f"Ошибка инициализации: {exc}", file=sys.stderr)
        return 1

    failed = False

    for path in files:
        try:
            text = path.read_text(encoding="utf-8-sig")

            result = ingest_document(
                source=path.name,
                text=text,
                settings=settings,
                collection=collection,
                embeddings=embeddings,
            )

            print(
                f"{path.name}: added={result.added}, removed={result.removed}, total={result.total}"
            )

        except (OSError, ValueError, ChromaError, httpx.HTTPError) as exc:
            print(f"{path.name}: {exc}", file=sys.stderr)
            failed = True

    print(f"Всего чанков в коллекции: {collection.count()}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
