import os
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

try:
    import openai
except ImportError:
    openai = None  # type: ignore


class Embedder:
    def __init__(self, model: str = "text-embedding-3-small"):
        self.model = model
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.use_openai = bool(openai and self.api_key)

        if self.use_openai:
            openai.api_key = self.api_key

    def embed(self, texts: List[str]) -> List[List[float]]:
        if self.use_openai:
            response = openai.Embedding.create(input=texts, model=self.model)
            return [item["embedding"] for item in response["data"]]

        return [self._dummy_embedding(text) for text in texts]

    def _dummy_embedding(self, text: str) -> List[float]:
        values = []
        for index, char in enumerate(text[:64]):
            values.append(((ord(char) % 32) / 32.0) * (index + 1) / 64.0)
        if not values:
            values = [0.0]
        return values + [0.0] * max(0, 128 - len(values))
