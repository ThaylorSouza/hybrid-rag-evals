import logging
import time
from collections.abc import Generator
from typing import Any

from openai import OpenAI

from app.config import settings
from app.hybrid_search import HybridSearchEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("hybrid_rag")

SYSTEM_PROMPT = (
    "Você é um analista técnico preciso. Responda à pergunta usando APENAS "
    "o contexto fornecido. Sempre cite o arquivo e a página no formato "
    "[arquivo.pdf, p. X]. Se a informação não estiver no contexto, diga "
    "claramente que não encontrou."
)


class RAGEngine:
    def __init__(self, search_engine: HybridSearchEngine) -> None:
        self.search_engine = search_engine

    def _get_client(self) -> OpenAI:
        return OpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
        )

    def _build_context(
        self,
        chunks: list[dict[str, str | int]],
    ) -> tuple[str, list[dict[str, Any]]]:
        context_parts = [
            f"[{c['source']}, p. {c['page']}] {c['text']}" for c in chunks
        ]
        seen = set()
        citations = []
        for c in chunks:
            key = (str(c["source"]), int(c["page"]))
            if key not in seen:
                seen.add(key)
                citations.append({"source": key[0], "page": key[1]})
        return "\n\n".join(context_parts), citations

    def ask(self, question: str, top_k: int = 4) -> dict[str, Any]:
        start = time.perf_counter()
        relevant = self.search_engine.search(question, top_k=top_k)

        if not relevant:
            return {
                "answer": "Nenhum documento foi indexado ainda.",
                "citations": [],
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "total_tokens": 0,
            }

        context, citations = self._build_context(relevant)
        client = self._get_client()

        completion = client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Contexto:\n{context}\n\nPergunta: {question}",
                },
            ],
            temperature=0.1,
        )

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        total_tokens = completion.usage.total_tokens if completion.usage else 0
        answer = (completion.choices[0].message.content or "").strip()

        logger.info(
            "ask | latency_ms=%.2f | tokens=%d | citations=%d",
            latency_ms,
            total_tokens,
            len(citations),
        )

        return {
            "answer": answer,
            "citations": citations,
            "latency_ms": latency_ms,
            "total_tokens": total_tokens,
        }

    def ask_stream(self, question: str, top_k: int = 4) -> Generator[str, None, None]:
        relevant = self.search_engine.search(question, top_k=top_k)
        if not relevant:
            yield "Nenhum documento foi indexado ainda."
            return

        context, _ = self._build_context(relevant)
        client = self._get_client()

        stream = client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Contexto:\n{context}\n\nPergunta: {question}",
                },
            ],
            temperature=0.1,
            stream=True,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
