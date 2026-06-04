from pathlib import Path
from typing import Dict, List, Optional


class Document:
    def __init__(self, doc_id: str, text: str, metadata: Optional[Dict[str, str]] = None):
        self.id = doc_id
        self.text = text
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "text": self.text,
            "metadata": self.metadata,
        }


class Loader:
    def __init__(self, source_dir: str):
        self.source_dir = Path(source_dir)

    def load(self) -> List[Document]:
        documents: List[Document] = []

        if not self.source_dir.exists():
            return documents

        for path in sorted(self.source_dir.rglob("*.txt")):
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                documents.append(
                    Document(
                        doc_id=str(path.relative_to(self.source_dir)),
                        text=text,
                        metadata={"source": str(path)},
                    )
                )

        return documents
