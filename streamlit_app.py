import streamlit as st
from pypdf import PdfReader
from docx import Document

from embedder import Embedder
from retriever import Retriever
from generator import Generator
from calculator import detect_intent, try_calculate

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="ClearBank RAG Chatbot", layout="wide")

st.title("🏦 ClearBank Financial QA System")
st.caption("RAG-based chatbot for financial documents (PDF / DOCX supported)")

# -------------------------------
# Initialize models (cached)
# -------------------------------
@st.cache_resource
def load_models():
    embedder = Embedder()
    retriever = Retriever(embedder)
    generator = Generator()
    return embedder, retriever, generator

embedder, retriever, generator = load_models()

# -------------------------------
# Session State
# -------------------------------
if "document_loaded" not in st.session_state:
    st.session_state.document_loaded = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------------
# Extract text from files
# -------------------------------
def extract_text(file):
    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text

    elif file.name.endswith(".docx"):
        doc = Document(file)
        return "\n".join([p.text for p in doc.paragraphs])

    return None

# -------------------------------
# Sidebar Upload
# -------------------------------
st.sidebar.header("📄 Upload Document")

uploaded_file = st.sidebar.file_uploader("Upload PDF or DOCX", type=["pdf", "docx"])

if uploaded_file:
    text = extract_text(uploaded_file)

    if text and len(text.strip()) > 0:
        retriever.index_document(text)
        st.session_state.document_loaded = True

        st.sidebar.success("✅ Document indexed successfully!")
        st.sidebar.write("Preview:")
        st.sidebar.write(text[:500] + "...")
    else:
        st.sidebar.error("❌ Could not extract text")

# -------------------------------
# Chat UI
# -------------------------------
st.subheader("💬 Chat with ClearBank")

if not st.session_state.document_loaded:
    st.warning("Please upload a document first.")

for role, msg in st.session_state.chat_history:
    st.chat_message(role).write(msg)

# -------------------------------
# Input
# -------------------------------
user_query = st.chat_input("Ask a financial question...")

if user_query:

    if not st.session_state.document_loaded:
        st.error("Upload a document first!")
        st.stop()

    st.chat_message("user").write(user_query)

    # -------------------------------
    # Retrieve context
    # -------------------------------
    context, score = retriever.retrieve(user_query)

    # 🔥 FIXED: Lower threshold (was too strict)
    RELEVANCE_THRESHOLD = 0.05

    # 🔍 DEBUG (optional — remove later)
    st.write(f"DEBUG → Score: {score}")

    if not context:
        answer = "❌ No answer found in the document."
    else:

        intent = detect_intent(user_query)

        if intent and intent != "lookup":
            answer = try_calculate(user_query, context)
            if not answer:
                answer = "No calculable numbers found in the document."
        else:
            answer = generator.generate(user_query, context)

        # final safety check
        if not answer or len(answer.strip()) == 0:
            answer = "❌ No answer found in the document."

    # -------------------------------
    # Output
    # -------------------------------
    st.chat_message("assistant").write(answer)

    st.session_state.chat_history.append(("user", user_query))
    st.session_state.chat_history.append(("assistant", answer))