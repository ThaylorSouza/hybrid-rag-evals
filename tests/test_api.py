from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app, rag_engine

client = TestClient(app)


def test_health_check() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_reject_non_pdf_upload() -> None:
    files = {"file": ("nota.txt", b"conteudo qualquer", "text/plain")}
    response = client.post("/documents", files=files)
    assert response.status_code == 400


def test_ask_with_mocked_rag() -> None:
    mock_result = {
        "answer": "A multa é de 20% [contrato.pdf, p. 1].",
        "citations": [{"source": "contrato.pdf", "page": 1}],
        "latency_ms": 120.5,
        "total_tokens": 85,
    }
    with patch.object(rag_engine, "ask", return_value=mock_result):
        response = client.post("/ask", json={"question": "Qual a multa?", "top_k": 3})

    assert response.status_code == 200
    data = response.json()
    assert data["citations"] == [{"source": "contrato.pdf", "page": 1}]
    assert data["total_tokens"] == 85
