import httpx
from pydantic import BaseModel

from app.config import Settings


class GenerateResponse(BaseModel):
    response: str


def generate(
    settings: Settings,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float | None = None,
) -> str:
    payload: dict[str, object] = {
        "model": settings.ollama_model,
        "prompt": prompt,
        "stream": False,
    }

    if system_prompt is not None:
        payload["system"] = system_prompt

    if temperature is not None:
        payload["options"] = {"temperature": temperature}

    response = httpx.post(
        f"{settings.ollama_base_url}/api/generate",
        json=payload,
        timeout=settings.ollama_timeout_seconds,
        trust_env=False,
    )
    response.raise_for_status()

    result = GenerateResponse.model_validate(response.json())
    answer = result.response.strip()

    if not answer:
        raise ValueError("Ollama returned an empty response")

    return answer
