from typing import List

from .loader import Document


class Chunker:
    def __init__(self, chunk_size: int = 500, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> List[str]:
        words = text.split()
        if len(words) <= self.chunk_size:
            return [text.strip()]

        chunks: List[str] = []
        start = 0
        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk = " ".join(words[start:end]).strip()
            if chunk:
                chunks.append(chunk)
            start += self.chunk_size - self.overlap
            if start < 0:
                start = 0

        return chunks

    def chunk_document(self, document: Document) -> List[Document]:
        chunks = self.chunk_text(document.text)
        return [
            Document(
                doc_id=f"{document.id}-{index}",
                text=chunk,
                metadata={**document.metadata, "chunk_index": str(index)},
            )
            for index, chunk in enumerate(chunks)
        ]
