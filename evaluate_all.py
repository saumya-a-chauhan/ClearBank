# evaluate_all.py — Full evaluation: Vanilla LLM vs Basic RAG vs ClearBank

from datasets import load_dataset
from embedder import Embedder
from retriever import Retriever
from generator import Generator
from evaluator import Evaluator
from config import DATASET_NAME, NUM_EVAL_SAMPLES, MAX_INPUT_TOKENS
from transformers import set_seed
import torch

set_seed(42)

# Reported scores from your baseline report (for reference)
BASELINE_VANILLA = {"avg_fk_grade": 12.06, "avg_similarity": 0.7677}
BASELINE_RAG     = {"avg_fk_grade": 10.41, "avg_similarity": 0.7384}


def load_samples():
    print(f"[Data] Loading {NUM_EVAL_SAMPLES} samples from {DATASET_NAME} ...")
    # Using 'train' split and selecting range for consistency
    ds = load_dataset(DATASET_NAME, split="train")
    samples = ds.select(range(min(NUM_EVAL_SAMPLES, len(ds))))
    print(f"[Data] Loaded {len(samples)} samples.")
    return samples


def _truncate_context(gen: Generator, context: str, max_tokens: int) -> str:
    if gen.tokenizer:
        tokens = gen.tokenizer.encode(context)[:max_tokens]
        return gen.tokenizer.decode(tokens, skip_special_tokens=True)
    return " ".join(context.split()[:max_tokens])


def _extract_answer(full_output: str, prompt: str) -> str:
    """Pull the generated text after 'Answer:' and clean it up."""
    if "Answer:" in full_output:
        answer = full_output.split("Answer:")[-1].strip()
    else:
        answer = full_output[len(prompt):].strip()
    
    # Cleaning up artifacts from GPT-2 generation
    sentences = answer.replace("\n", " ").split(".")
    clean = [s.strip() for s in sentences if len(s.strip()) > 8]
    return ". ".join(clean[:3]) + "." if clean else answer


# ── Model 1: Vanilla LLM ─────────────────────────────────────────────────────
def run_vanilla(samples, gen: Generator, evaluator: Evaluator):
    print("\n[Vanilla LLM] Running (GPT-2, full context, no retrieval) ...")
    preds, gts = [], []
    for i, s in enumerate(samples):
        context_trunc = _truncate_context(gen, s["context"], MAX_INPUT_TOKENS)
        prompt = f"Context: {context_trunc}\n\nQuestion: {s['question']}\n\nAnswer:"
        full = gen.generate_gpt2(prompt)
        preds.append(_extract_answer(full, prompt))
        gts.append(s["answer"])
        print(f"   Sample {i+1}/{len(samples)} done", end="\r")

    metrics = evaluator.evaluate_batch(preds, gts)
    print(f"\n[Vanilla LLM] FK={metrics['avg_fk_grade']} | Sim={metrics['avg_similarity']}")
    return metrics


# ── Model 2: Basic RAG ────────────────────────────────────────────────────────
def run_basic_rag(samples, embedder: Embedder, gen: Generator, evaluator: Evaluator):
    print("\n[Basic RAG] Running (GPT-2 + Hybrid Retrieval, no simplification) ...")
    retriever = Retriever(embedder)
    preds, gts = [], []
    for i, s in enumerate(samples):
        retriever.index_document(s["context"])
        # Basic RAG uses top retrieved chunk
        retrieved = retriever.retrieve(s["question"])

        prompt = f"Context: {retrieved}\n\nQuestion: {s['question']}\n\nAnswer:"
        full = gen.generate_gpt2(prompt)
        preds.append(_extract_answer(full, prompt))
        gts.append(s["answer"])
        print(f"   Sample {i+1}/{len(samples)} done", end="\r")

    metrics = evaluator.evaluate_batch(preds, gts)
    print(f"\n[Basic RAG] FK={metrics['avg_fk_grade']} | Sim={metrics['avg_similarity']}")
    return metrics


# ── Model 3: ClearBank ────────────────────────────────────────────────────────
def run_clearbank(samples, embedder: Embedder, gen: Generator, evaluator: Evaluator):
    print("\n[ClearBank] Running (Hybrid Retrieval + Re-ranking + Simplification) ...")
    retriever = Retriever(embedder)
    preds, gts = [], []
    for i, s in enumerate(samples):
        retriever.index_document(s["context"])
        # ClearBank uses the Re-ranked best chunk
        retrieved = retriever.retrieve(s["question"])

        # extract best sentence + deterministic simplification
        answer = gen.generate(s["question"], retrieved)
        preds.append(answer)
        gts.append(s["answer"])
        print(f"   Sample {i+1}/{len(samples)} done", end="\r")

    metrics = evaluator.evaluate_batch(preds, gts)
    print(f"\n[ClearBank] FK={metrics['avg_fk_grade']} | Sim={metrics['avg_similarity']}")
    return metrics


# ── Results table ─────────────────────────────────────────────────────────────
def print_table(vanilla, rag, clearbank):
    print("\n" + "="*75)
    print(f"{'Model':<30} {'FK Grade (↓)':<20} {'Cosine Sim (↑)'}")
    print("-" * 75)
    print(f"{'Vanilla LLM (reported)':<30} {BASELINE_VANILLA['avg_fk_grade']:<20} {BASELINE_VANILLA['avg_similarity']}")
    print(f"{'Basic RAG (reported)':<30} {BASELINE_RAG['avg_fk_grade']:<20} {BASELINE_RAG['avg_similarity']}")
    print("-" * 75)
    print(f"{'Vanilla LLM (live)':<30} {vanilla['avg_fk_grade']:<20} {vanilla['avg_similarity']:.4f}")
    print(f"{'Basic RAG (live)':<30} {rag['avg_fk_grade']:<20} {rag['avg_similarity']:.4f}")
    print(f"{'ClearBank (live)':<30} {clearbank['avg_fk_grade']:<20} {clearbank['avg_similarity']:.4f}")
    print("="*75)

    best_live_fk  = min(vanilla["avg_fk_grade"], rag["avg_fk_grade"])
    best_live_sim = max(vanilla["avg_similarity"], rag["avg_similarity"])

    fk_win  = clearbank["avg_fk_grade"] < best_live_fk
    sim_win = clearbank["avg_similarity"] > best_live_sim
    
    print(f"\nReadability better than live baselines: {'✅ YES' if fk_win else '❌ NO'}")
    print(f"Accuracy better than live baselines:    {'✅ YES' if sim_win else '❌ NO'}")
    print()


if __name__ == "__main__":
    # Check for CUDA availability for faster Cross-Encoding
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[System] Running on: {device}")

    samples   = load_samples()
    embedder  = Embedder()
    gen       = Generator()
    evaluator = Evaluator()

    vanilla   = run_vanilla(samples, gen, evaluator)
    rag       = run_basic_rag(samples, embedder, gen, evaluator)
    clearbank = run_clearbank(samples, embedder, gen, evaluator)

    print_table(vanilla, rag, clearbank)