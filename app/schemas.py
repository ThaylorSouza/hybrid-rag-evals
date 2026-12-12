from typing import List
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
    message: str


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        description="Pergunta sobre os PDFs indexados.",
    )
    top_k: int = Field(
        4,
        ge=1,
        le=10,
        description="Quantidade de trechos recuperados.",
    )


class SourceCitation(BaseModel):
    source: str
    page: int


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: List[SourceCitation]
    latency_ms: float
    total_tokens: int
