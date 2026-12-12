from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.config import settings
from app.hybrid_search import HybridSearchEngine
from app.pdf_processor import extract_chunks_from_pdf
from app.rag_engine import RAGEngine
from app.schemas import AskRequest, AskResponse, SourceCitation, UploadResponse

app = FastAPI(
    title="Hybrid RAG & Evals API",
    description=(
        "API de análise de PDFs com Busca Híbrida "
        "(Qdrant + BM25 + RRF), Streaming e Evals."
    ),
    version="1.0.0",
)

search_engine = HybridSearchEngine()
rag_engine = RAGEngine(search_engine)


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "chunks_indexed": len(search_engine.docs)}


@app.post("/documents", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:  # noqa: B008
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Envie apenas arquivos .pdf")

    raw_bytes = await file.read()
    chunks = extract_chunks_from_pdf(
        file_bytes=raw_bytes,
        filename=file.filename,
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="Não foi possível extrair texto do PDF.",
        )

    count = search_engine.add_chunks(chunks)
    return UploadResponse(
        filename=file.filename,
        chunks_indexed=count,
        message="PDF indexado com sucesso na busca híbrida.",
    )


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    try:
        result = rag_engine.ask(payload.question, top_k=payload.top_k)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao processar pergunta: {exc}",
        )

    return AskResponse(
        question=payload.question,
        answer=result["answer"],
        citations=[SourceCitation(**c) for c in result["citations"]],
        latency_ms=result["latency_ms"],
        total_tokens=result["total_tokens"],
    )


@app.post("/ask/stream")
def ask_question_stream(payload: AskRequest) -> StreamingResponse:
    return StreamingResponse(
        rag_engine.ask_stream(payload.question, top_k=payload.top_k),
        media_type="text/plain",
    )
