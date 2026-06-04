import math
from typing import Dict, List, Optional

from .embedder import Embedder
from ingestion.loader import Document


class Retriever:
    def __init__(self, embedder: Embedder, top_k: int = 5):
        self.embedder = embedder
        self.top_k = top_k
        self.index: List[Dict[str, object]] = []

    def add_documents(self, documents: List[Document]) -> None:
        texts = [doc.text for doc in documents]
        embeddings = self.embedder.embed(texts)

        for document, embedding in zip(documents, embeddings):
            self.index.append(
                {
                    "id": document.id,
                    "text": document.text,
                    "metadata": document.metadata,
                    "embedding": embedding,
                }
            )

    def query(self, query_text: str, top_k: Optional[int] = None) -> List[Dict[str, object]]:
        if top_k is None:
            top_k = self.top_k

        query_embedding = self.embedder.embed([query_text])[0]
        scored = []

        for item in self.index:
            score = self._cosine_similarity(query_embedding, item["embedding"])
            scored.append({**item, "score": score})

        scored.sort(key=lambda entry: entry["score"], reverse=True)
        return scored[:top_k]

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        if not a or not b:
            return 0.0

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)
