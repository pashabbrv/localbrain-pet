FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN groupadd --gid 1000 localbrain \
    && useradd --uid 1000 --gid localbrain --create-home localbrain

COPY requirements.txt .

RUN python -m pip install --no-cache-dir -r requirements.txt

COPY --chown=localbrain:localbrain app ./app
COPY --chown=localbrain:localbrain main.py ingest.py ./

RUN mkdir -p /app/data/chroma /app/knowledge_base \
    && chown -R localbrain:localbrain /app

USER localbrain

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "270"]