# evaluator.py — Readability and accuracy metrics (identical to baseline)

import textstat
import numpy as np
from sentence_transformers import SentenceTransformer
from config import EMBED_MODEL


class Evaluator:
    """
    Computes the two metrics used in the baseline report:
      1. Flesch-Kincaid Grade Level  (lower = more readable)
      2. Cosine Similarity           (higher = more accurate)
    """

    def __init__(self):
        print(f"[Evaluator] Loading {EMBED_MODEL} for similarity scoring ...")
        self.sim_model = SentenceTransformer(EMBED_MODEL)
        print("[Evaluator] Ready.")

    # ------------------------------------------------------------------
    # Metric 1: Readability
    # ------------------------------------------------------------------
    def flesch_kincaid_grade(self, text: str) -> float:
        """
        Returns the US grade level required to understand the text.
        Baseline scores: Vanilla LLM = 12.06 | Basic RAG = 10.41
        ClearBank target: < 10.41 (ideally 6–8)
        """
        return textstat.flesch_kincaid_grade(text)

    # ------------------------------------------------------------------
    # Metric 2: Accuracy (semantic similarity to ground truth)
    # ------------------------------------------------------------------
    def cosine_similarity(self, pred: str, ground_truth: str) -> float:
        """
        Embeds both strings and returns their cosine similarity.
        Baseline scores: Vanilla LLM = 0.7677 | Basic RAG = 0.7384
        ClearBank target: > 0.7677
        """
        vecs = self.sim_model.encode([pred, ground_truth], convert_to_numpy=True)
        a, b = vecs[0], vecs[1]
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    # ------------------------------------------------------------------
    # Batch evaluation helper
    # ------------------------------------------------------------------
    def evaluate_batch(self, predictions: list[str], ground_truths: list[str]) -> dict:
        """
        Given parallel lists of predictions and ground truths,
        returns average FK grade and average cosine similarity.
        """
        fk_scores, sim_scores = [], []

        for pred, gt in zip(predictions, ground_truths):
            fk_scores.append(self.flesch_kincaid_grade(pred))
            sim_scores.append(self.cosine_similarity(pred, gt))

        return {
            "avg_fk_grade": round(float(np.mean(fk_scores)), 4),
            "avg_similarity": round(float(np.mean(sim_scores)), 4),
            "fk_scores": fk_scores,
            "sim_scores": sim_scores,
        }