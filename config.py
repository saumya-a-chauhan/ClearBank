# config.py — Central configuration for ClearBank

# Dataset
DATASET_NAME = "virattt/financial-qa-10K"
NUM_EVAL_SAMPLES = 20          # keep same as baseline for fair comparison

# Embedding model (same as baseline)
EMBED_MODEL = "all-MiniLM-L6-v2"

# Language model (same as baseline — no API key needed)
LM_MODEL = "openai-community/gpt2"
MAX_NEW_TOKENS = 120           # longer than baseline to allow simplification
MAX_INPUT_TOKENS = 900         # GPT-2 context window is 1024; leave room for output

# RAG chunking
CHUNK_SIZE = 150               # words per chunk
CHUNK_OVERLAP = 30             # word overlap between chunks
TOP_K_CHUNKS = 2               # retrieve top-2 most relevant chunks

# Simplification prompt template
# The KEY upgrade over both baselines — explicit grade-6 simplification instruction
SYSTEM_PROMPT_TEMPLATE = (
    "Read the following financial text carefully.\n\n"
    "TEXT:\n{context}\n\n"
    "QUESTION: {question}\n\n"
    "Answer in simple English that a 6th-grade student can understand. "
    "Use short sentences. Avoid jargon. Only use facts from the text above.\n"
    "ANSWER:"
)