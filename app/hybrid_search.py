import re
import uuid
from typing import Dict, List
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.config import settings


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


class HybridSearchEngine:
    COLLECTION_NAME = "documents"

    def __init__(self) -> None:
        self.embedder = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.vector_size = self.embedder.get_sentence_embedding_dimension()

        if settings.QDRANT_URL:
            self.qdrant = QdrantClient(url=settings.QDRANT_URL)
        else:
            self.qdrant = QdrantClient(":memory:")

        self._ensure_collection()
        self.docs: List[Dict[str, str | int]] = []
        self.bm25: BM25Okapi | None = None

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self.qdrant.get_collections().collections]
        if self.COLLECTION_NAME not in existing:
            self.qdrant.create_collection(
                collection_name=self.COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )

    def add_chunks(self, chunks: List[Dict[str, str | int]]) -> int:
        if not chunks:
            return 0

        texts = [str(c["text"]) for c in chunks]
        embeddings = self.embedder.encode(texts, convert_to_numpy=True).tolist()

        points = []
        for chunk, vector in zip(chunks, embeddings):
            doc_id = str(uuid.uuid4())
            payload = {
                "doc_id": doc_id,
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
            }
            points.append(PointStruct(id=doc_id, vector=vector, payload=payload))
            self.docs.append(payload)

        self.qdrant.upsert(collection_name=self.COLLECTION_NAME, points=points)

        tokenized_corpus = [_tokenize(str(d["text"])) for d in self.docs]
        self.bm25 = BM25Okapi(tokenized_corpus)

        return len(points)

    def search(
        self,
        query: str,
        top_k: int = 4,
        rrf_k: int = 60,
    ) -> List[Dict[str, str | int]]:
        if not self.docs or self.bm25 is None:
            return []

        query_vector = self.embedder.encode(query, convert_to_numpy=True).tolist()
        vec_hits = self.qdrant.query_points(
            collection_name=self.COLLECTION_NAME,
            query=query_vector,
            limit=min(top_k * 2, len(self.docs)),
        ).points
        vec_ranking = [hit.payload["doc_id"] for hit in vec_hits if hit.payload]

        bm25_scores = self.bm25.get_scores(_tokenize(query))
        bm25_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[: top_k * 2]
        bm25_ranking = [str(self.docs[i]["doc_id"]) for i in bm25_indices]

        rrf_scores: Dict[str, float] = {}
        for rank, doc_id in enumerate(vec_ranking, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        for rank, doc_id in enumerate(bm25_ranking, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        docs_by_id = {str(d["doc_id"]): d for d in self.docs}
        best_ids = sorted(
            rrf_scores,
            key=lambda did: rrf_scores[did],
            reverse=True,
        )[:top_k]

        return [docs_by_id[did] for did in best_ids if did in docs_by_id]
