from typing import Dict, List, Optional

from ingestion.chunker import Chunker
from ingestion.loader import Loader, Document
from retrieval.embedder import Embedder
from retrieval.retriever import Retriever


class RAGAgent:
    def __init__(
        self,
        source_dir: str = "./data",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        top_k: int = 5,
        embedding_model: str = "text-embedding-3-small",
    ):
        self.loader = Loader(source_dir)
        self.chunker = Chunker(chunk_size=chunk_size, overlap=chunk_overlap)
        self.embedder = Embedder(model=embedding_model)
        self.retriever = Retriever(self.embedder, top_k=top_k)

    def build_index(self) -> None:
        source_docs = self.loader.load()
        chunked: List[Document] = []

        for document in source_docs:
            chunked.extend(self.chunker.chunk_document(document))

        self.retriever.add_documents(chunked)

    def query(self, question: str) -> List[Dict[str, object]]:
        return self.retriever.query(question)

    def answer(self, question: str, template: Optional[str] = None) -> str:
        results = self.query(question)
        snippets = [item["text"] for item in results]
        context = "\n\n".join(snippets)

        if template:
            return template.format(question=question, context=context)

        return f"Question: {question}\n\nRetrieved context:\n{context}"
