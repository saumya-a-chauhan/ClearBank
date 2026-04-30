import numpy as np
import faiss
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


class Retriever:
    def __init__(self, embedder):
        self.embedder = embedder
        self.index = None
        self.chunks = []
        self.bm25 = None
        self.reranker = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L-2-v2")

    def index_document(self, text):
        # 🔥 Better chunking (not too tiny)
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?]) +", text)
            if len(s.strip()) > 20
        ]

        # Combine sentences into slightly larger chunks
        chunk_size = 3  # 3 sentences per chunk
        self.chunks = [
            " ".join(sentences[i:i + chunk_size])
            for i in range(0, len(sentences), chunk_size)
        ]

        if not self.chunks:
            self.chunks = [text]

        # Encode chunks
        embeddings = self.embedder.encode(self.chunks)

        # FAISS index
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings.astype("float32"))

        # BM25
        tokenized = [re.findall(r"\w+", doc.lower()) for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(self, query, k=5):

        if not self.chunks or self.index is None:
            return "", 0.0

        # Encode query
        query_embedding = self.embedder.encode([query])

        # Dense (FAISS)
        distances, indices = self.index.search(query_embedding.astype("float32"), k)
        faiss_indices = [int(i) for i in indices[0]]

        # Sparse (BM25)
        tokenized_query = re.findall(r"\w+", query.lower())
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_indices = np.argsort(bm25_scores)[-k:][::-1]

        # Combine candidates
        combined = list(set(faiss_indices) | set(bm25_indices))
        candidates = [self.chunks[i] for i in combined if i < len(self.chunks)]

        if not candidates:
            return "", 0.0

        # Cross-encoder reranking
        pairs = [[query, c] for c in candidates]
        scores = self.reranker.predict(pairs)

        # 🔥 SORT ALL candidates by score (NOT just best)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

        # 🔥 TAKE TOP MULTIPLE (THIS FIXES YOUR PROBLEM)
        top_k = 7
        top_chunks = [c for c, s in ranked[:top_k]]

        # 🔥 COMBINE INTO RICH CONTEXT
        final_context = "\n".join(top_chunks)

        avg_score = float(np.mean([s for _, s in ranked[:top_k]]))

        return final_context, avg_score