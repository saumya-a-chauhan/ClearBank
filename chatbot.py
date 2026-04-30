# chatbot.py — Interactive ClearBank chatbot (CLI)
# Usage: python chatbot.py

from embedder import Embedder
from retriever import Retriever
from generator import Generator
from evaluator import Evaluator
from calculator import try_calculate, detect_intent
from datasets import load_dataset
from config import DATASET_NAME

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║              ClearBank — Financial QA Chatbot                ║
║   RAG + Simplification + Financial Calculator                ║
║   Dataset : virattt/financial-qa-10K (10-K SEC filings)      ║
║   No API Key Required                                        ║
╚══════════════════════════════════════════════════════════════╝

Commands:
  load <N>   — load sample N
  ask <Q>    — ask question
  calc <Q>   — force calculator
  eval       — evaluate answer
  info       — show ground truth
  quit       — exit
"""

def main():
    print(BANNER)

    embedder  = Embedder()
    retriever = Retriever(embedder)
    gen       = Generator()
    evaluator = Evaluator()

    print(f"\n[Chatbot] Loading dataset {DATASET_NAME} ...")
    ds = load_dataset(DATASET_NAME, split="train")
    print(f"[Chatbot] Dataset ready ({len(ds)} samples).\n")

    current_sample = None
    last_answer = ""

    while True:
        try:
            user_input = input("ClearBank> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # ── LOAD ─────────────────────────────
        elif user_input.lower().startswith("load "):
            parts = user_input.split()

            if len(parts) < 2 or not parts[1].isdigit():
                print("Usage: load <N>")
                continue

            idx = int(parts[1])

            if idx >= len(ds):
                print(f"Index out of range (0–{len(ds)-1})")
                continue

            current_sample = ds[idx]
            retriever.index_document(current_sample["context"])

            print(f"\n📄 Sample {idx} loaded.")
            print(f"Context preview: {current_sample['context'][:250]}...\n")

            last_answer = ""

        # ── ASK ─────────────────────────────
        elif user_input.lower().startswith("ask "):
            if not current_sample:
                print("No document loaded. Use: load <N>")
                continue

            question = user_input[4:].strip()

            # ✅ SAFE retrieval handling
            result = retriever.retrieve(question)
            context = result[0] if isinstance(result, tuple) else result
            context = context if isinstance(context, str) else ""

            print(f"\n🔍 Retrieved chunk:\n{context[:300]}{'...' if len(context)>300 else ''}\n")

            intent = detect_intent(question)

            if intent and intent != "lookup":
                print("[Mode: Calculator]")
            else:
                print("[Mode: Extractive simplification]")

            last_answer = gen.generate(question, context)

            print(f"\n💬 Answer:\n{last_answer}\n")

        # ── CALC ─────────────────────────────
        elif user_input.lower().startswith("calc "):
            if not current_sample:
                print("No document loaded. Use: load <N>")
                continue

            question = user_input[5:].strip()

            result = retriever.retrieve(question)
            context = result[0] if isinstance(result, tuple) else result
            context = context if isinstance(context, str) else ""

            answer = try_calculate(question, context)

            if answer:
                last_answer = answer
                print(f"\n🧮 Result:\n{answer}\n")
            else:
                print("\nNo calculation possible.\n")

        # ── EVAL ─────────────────────────────
        elif user_input.lower() == "eval":
            if not last_answer or not current_sample:
                print("No answer to evaluate.")
                continue

            gt = current_sample["answer"]

            fk  = evaluator.flesch_kincaid_grade(last_answer)
            sim = evaluator.cosine_similarity(last_answer, gt)

            print("\n📊 Evaluation:")
            print(f"Your answer       : {last_answer}")
            print(f"Ground truth      : {gt}")
            print(f"FK Grade          : {fk:.2f}")
            print(f"Cosine Similarity : {sim:.4f}\n")

        # ── INFO ─────────────────────────────
        elif user_input.lower() == "info":
            if not current_sample:
                print("No sample loaded.")
                continue

            print(f"\nQuestion     : {current_sample['question']}")
            print(f"Ground truth : {current_sample['answer']}\n")

        # ── QUIT ─────────────────────────────
        elif user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        else:
            print("Unknown command. Try: load | ask | calc | eval | info | quit")


if __name__ == "__main__":
    main()