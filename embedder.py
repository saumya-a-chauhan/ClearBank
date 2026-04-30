# embedder.py — Document chunking and embedding

from sentence_transformers import SentenceTransformer
from config import EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
import numpy as np


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split a text into overlapping word-level chunks.
    Overlap ensures that sentences spanning chunk boundaries are not lost.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


class Embedder:
    """Wraps all-MiniLM-L6-v2 for encoding chunks and queries."""

    def __init__(self):
        print(f"[Embedder] Loading {EMBED_MODEL} ...")
        self.model = SentenceTransformer(EMBED_MODEL)
        print("[Embedder] Ready.")

    def encode(self, texts: list[str]) -> np.ndarray:
        """Returns a (N, D) float32 numpy array of sentence embeddings."""
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)