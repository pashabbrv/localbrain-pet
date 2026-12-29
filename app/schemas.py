from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_QUESTION_LENGTH = 2000


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="Вопрос пользователя",
    )


class ChatResponse(BaseModel):
    answer: str


class IngestResponse(BaseModel):
    source: str
    added: int = Field(ge=0)
    removed: int = Field(ge=0)
    total: int = Field(ge=0)


class HealthResponse(BaseModel):
    status: Literal["ok"]
