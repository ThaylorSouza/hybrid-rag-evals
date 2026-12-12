import json
import re
from pathlib import Path

from openai import OpenAI

from app.config import settings
from app.hybrid_search import HybridSearchEngine
from app.rag_engine import RAGEngine


def judge_answer(client: OpenAI, question: str, expected: str, actual: str) -> dict:
    prompt = f"""Avalie a resposta gerada comparando com a resposta esperada.
Retorne APENAS um JSON válido com as chaves "faithfulness" e "relevance" (notas de 0.0 a 1.0).

Pergunta: {question}
Resposta esperada: {expected}
Resposta gerada: {actual}
"""
    res = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw = res.choices[0].message.content or "{}"
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    return (
        json.loads(match.group(0))
        if match
        else {"faithfulness": 0.0, "relevance": 0.0}
    )


def main() -> None:
    dataset_path = Path(__file__).parent / "dataset.json"
    samples = json.loads(dataset_path.read_text(encoding="utf-8"))

    search = HybridSearchEngine()
    rag = RAGEngine(search)
    client = OpenAI(api_key=settings.LLM_API_KEY, base_url=settings.LLM_BASE_URL)

    chunks = [
        {"source": f"contrato_{i}.pdf", "page": 1, "text": item["context"]}
        for i, item in enumerate(samples, start=1)
    ]
    search.add_chunks(chunks)

    results = []
    for item in samples:
        out = rag.ask(item["question"], top_k=2)
        scores = judge_answer(
            client,
            item["question"],
            item["expected_answer"],
            out["answer"],
        )
        results.append(
            {
                "question": item["question"],
                "latency_ms": out["latency_ms"],
                "faithfulness": scores.get("faithfulness", 0.0),
                "relevance": scores.get("relevance", 0.0),
            }
        )

    avg_faith = sum(r["faithfulness"] for r in results) / len(results)
    avg_rel = sum(r["relevance"] for r in results) / len(results)
    avg_lat = sum(r["latency_ms"] for r in results) / len(results)

    print("\n=== Relatório de Avaliação (LLM-as-a-Judge) ===")
    print(f"Fidelidade média : {avg_faith:.2%}")
    print(f"Relevância média : {avg_rel:.2%}")
    print(f"Latência média   : {avg_lat:.1f} ms")


if __name__ == "__main__":
    main()
