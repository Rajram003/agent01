import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


def _first_sentence(text: str) -> str:
    for token in [". ", "? ", "! "]:
        if token in text:
            return text.split(token)[0].strip() + token.strip()
    return text.strip()


@dataclass
class RetrievalResult:
    text: str
    score: float


class ResponseEngine:
    def __init__(
        self,
        chunks_path: str = "chunks.npy",
        embeddings_path: str = "embeddings.npy",
    ) -> None:
        self.chunks_path = chunks_path
        self.embeddings_path = embeddings_path
        self._chunks: List[str] = []
        self._embeddings: np.ndarray | None = None
        self._load_assets()

    def _load_assets(self) -> None:
        if not os.path.exists(self.chunks_path) or not os.path.exists(
            self.embeddings_path
        ):
            raise FileNotFoundError(
                "Missing chunks.npy or embeddings.npy. Ensure the offline training "
                "artifacts are present."
            )
        self._chunks = np.load(self.chunks_path, allow_pickle=True).tolist()
        self._embeddings = np.load(self.embeddings_path)
        if len(self._chunks) != self._embeddings.shape[0]:
            raise ValueError("Chunks and embeddings size mismatch.")

    def _normalize(self, matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return matrix / norms

    def _encode_query(self, query: str) -> np.ndarray:
        model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        return model.encode([query])[0]

    def retrieve(self, query: str) -> RetrievalResult:
        if not query.strip():
            return RetrievalResult(text="", score=0.0)
        query_embedding = self._encode_query(query)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        embeddings = self._normalize(self._embeddings)
        query_embedding = self._normalize(query_embedding)
        scores = np.dot(embeddings, query_embedding.T).squeeze()
        best_index = int(np.argmax(scores))
        return RetrievalResult(text=self._chunks[best_index], score=float(scores[best_index]))

    def format_answer(self, chunk_text: str) -> str:
        if not chunk_text.strip():
            return "The document does not contain this information."
        sentence = _first_sentence(chunk_text)
        max_len = int(os.getenv("MAX_ANSWER_LENGTH", "200"))
        return sentence[:max_len].rstrip()
