# Hybrid RAG & Evals API

> Plataforma de análise de documentos PDF com **Busca Híbrida (Qdrant + BM25 + RRF)**, **Streaming**, **Observabilidade** (latência e tokens), **Avaliação Automática (LLM-as-a-Judge)** e **CI/CD no GitHub Actions**.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)

## Diferenciais de Engenharia

- **Busca Híbrida (Semântica + Lexical):** Combina vetores no **Qdrant** (`sentence-transformers`) com **BM25** usando *Reciprocal Rank Fusion (RRF)*.
- **Citação Exata por Página:** Preserva arquivo e número da página na extração de PDFs (`pypdf`).
- **Streaming e Observabilidade:** Endpoint `/ask/stream` com respostas em tempo real e logs estruturados de latência (`ms`) e consumo de tokens.
- **Avaliação Automatizada (AI Evals):** Script `evals/run_evals.py` com **LLM-as-a-Judge** medindo Fidelidade (*Faithfulness*) e Relevância.
- **CI/CD:** GitHub Actions rodando `ruff` e `pytest` automaticamente a cada push.

## Como Executar Localmente

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Adicione sua chave de API no .env

# Rodar linter e testes
ruff check app tests evals
pytest

# Rodar avaliação LLM-as-a-Judge
python -m evals.run_evals

# Subir a API
uvicorn app.main:app --reload
```

## Executando com Docker Compose (API + Qdrant)

```bash
docker compose up --build
```
