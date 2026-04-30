

```markdown
# 🏦 ClearBank: Financial QA & Simplification RAG

ClearBank is a Retrieval-Augmented Generation (RAG) framework designed to read complex financial documents (like SEC 10-K filings), extract accurate factual and numerical data, and simplify the explanation to a 6th-grade reading level. 

Unlike standard LLMs that often hallucinate financial figures, ClearBank utilizes an Agentic Math Module to perform deterministic calculations and a two-stage hybrid retrieval system to guarantee extreme accuracy.

## 📊 Evaluation & Results

To benchmark performance, the system was evaluated on the `virattt/financial-qa-10K` dataset (real-world SEC 10-K filings). We compared three configurations:
1. **Vanilla LLM:** GPT-2 with no retrieval.
2. **Basic RAG:** Retrieval without simplification or math engines.
3. **ClearBank:** Our proposed pipeline.

**Metrics:** * **Readability:** Measured using the Flesch-Kincaid Grade Level (lower is better; target is 6-8).
* **Accuracy:** Approximated via cosine similarity between predicted and ground-truth embeddings using sentence transformer representations (higher is better).

| Model Configuration | Readability (FK Grade) ⬇️ | Accuracy (Cosine Similarity) ⬆️ |
| :--- | :---: | :---: |
| **Vanilla LLM** | 10.02 | 0.6313 |
| **Basic RAG** | 10.31 | 0.6521 |
| **ClearBank (Ours)** | **9.73** | **0.6931** |

*ClearBank successfully achieves the lowest reading grade level while simultaneously providing the highest semantic accuracy.*

## 🧠 Methodology & System Architecture

The proposed ClearBank system follows a Retrieval-Augmented Generation (RAG) architecture designed specifically for financial document question answering. 

* **Document Ingestion:** The pipeline begins with document ingestion, where user-uploaded PDF or DOCX files are parsed using PyPDF and python-docx, and converted into raw text. This text is then segmented into sentence-level chunks using regular expression-based splitting, ensuring that each chunk remains semantically meaningful while avoiding overly short fragments.
* **Hybrid Retrieval:** Once chunked, the text is transformed into dense vector representations using the `all-MiniLM-L6-v2` sentence transformer model. These embeddings are indexed using FAISS with an inner-product similarity metric for efficient nearest-neighbor search. In parallel, a sparse retrieval layer is constructed using BM25 over tokenized text chunks. This hybrid retrieval design is consistent with established findings that combining lexical (BM25) and dense retrieval improves robustness and recall in open-domain question answering systems (Lewis et al., 2020; Zhan et al., 2021). At query time, the system encodes the user query → retrieves top candidates using both FAISS (dense retrieval) and BM25 (sparse retrieval) → merges these results to form a candidate pool.
* **Cross-Encoder Re-ranking:** To improve retrieval precision, the candidate chunks are passed through a cross-encoder re-ranking stage using `cross-encoder/ms-marco-TinyBERT-L-2-v2`. This model jointly evaluates each (query, chunk) pair and assigns relevance scores, allowing the system to select the single most relevant chunk. A relevance threshold is applied to filter out low-confidence matches, ensuring that only meaningful context is passed forward. This reranking approach is supported by prior work showing that cross-encoder architectures significantly improve retrieval precision after initial candidate generation (Nogueira and Cho, 2019).
* **Intent Detection & Agentic Math:** Following retrieval, the system dynamically routes the query based on intent detection. Using rule-based pattern matching, queries are classified into categories such as percentage change, ratio, difference, sum, or lookup. If a calculation intent is detected, the pipeline follows: retrieved context → numerical extraction → deterministic computation using predefined financial formulas. This eliminates reliance on language models for arithmetic reasoning and ensures fully deterministic numerical outputs.
* **Extractive Simplification:** For non-calculation queries, the system applies a deterministic extractive generation strategy rather than full generative modeling. The selected chunk undergoes lightweight text simplification, including domain-specific jargon replacement (e.g., “remuneration” → “pay”) and keyword-guided windowing. The final answer is constructed by extracting a short span (maximum ~9 words) centered around query-relevant terms, followed by punctuation normalization to improve readability.

### Overall Pipeline Summary:
> `Document` → `Chunking` → `Embedding` → `Hybrid Retrieval (FAISS + BM25)` → `Re-ranking` → `Intent Detection` → `(Calculation OR Extractive Simplification)` → `Final Answer`

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/saumya-a-chauhan/ClearBank.git](https://github.com/saumya-a-chauhan/ClearBank.git)
   cd ClearBank
   ```

2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

### 1. Web Interface (Streamlit)
To run the graphical user interface where you can upload your own financial PDFs or DOCX files:
```bash
streamlit run streamlit_app.py
```

### 2. Command Line Chatbot
To run the interactive CLI tool (which automatically loads the dataset):
```bash
python chatbot.py
```
*CLI Commands:*
* `load <N>` - Load a specific sample index from the dataset
* `ask <Question>` - Ask a question about the loaded document
* `eval` - Evaluate the last answer using Flesch-Kincaid and Cosine Similarity
* `quit` - Exit the chatbot

### 3. Run Full Evaluation
To run the automated evaluation script comparing ClearBank against Vanilla LLM and Basic RAG baselines:
```bash
python evaluate_all.py
```

## 👥 Contributors
* **Bhavya Pathak** * **Harmannat Kaur**
* **Saumya** ``` 