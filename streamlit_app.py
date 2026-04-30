import streamlit as st
from pypdf import PdfReader
from docx import Document
import tempfile
import pytesseract

# 🔥 FORCE TESSERACT PATH
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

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
# Initialize models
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
# Extract text (OPTIMIZED)
# -------------------------------
def extract_text(file):
    text = ""

    try:
        # ---------------- PDF ----------------
        if file.name.endswith(".pdf"):

            file.seek(0)

            # -------- 1. PyPDF --------
            try:
                reader = PdfReader(file)
                for page in reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
            except:
                pass

            # -------- 2. pdfplumber --------
            if len(text.strip()) < 50:
                try:
                    import pdfplumber
                    file.seek(0)

                    with pdfplumber.open(file) as pdf:
                        for page in pdf.pages:
                            extracted = page.extract_text()
                            if extracted:
                                text += extracted + "\n"
                except:
                    pass

            # -------- 3. PyMuPDF --------
            if len(text.strip()) < 50:
                try:
                    import fitz
                    file.seek(0)

                    pdf = fitz.open(stream=file.read(), filetype="pdf")
                    for page in pdf:
                        text += page.get_text()
                except:
                    pass

            # -------- 4. OCR (FAST FIX) --------
            if len(text.strip()) < 50:
                try:
                    from pdf2image import convert_from_path

                    # Save temp PDF
                    file.seek(0)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(file.read())
                        tmp_path = tmp.name

                    # 🔥 OPTIMIZED OCR
                    images = convert_from_path(
                        tmp_path,
                        poppler_path=r"C:\poppler\poppler-25.12.0\Library\bin",
                        dpi=150,
                        first_page=1,
                        last_page=10,
                        fmt="png"
                    )

                    for img in images:
                        extracted = pytesseract.image_to_string(img)

                        if extracted:
                            text += extracted + "\n"

                        # 🔥 EARLY STOP
                        if len(text.strip()) > 1000:
                            break

                except Exception as e:
                    st.sidebar.error(f"OCR failed: {str(e)}")

            return text

        # ---------------- DOCX ----------------
        elif file.name.endswith(".docx"):
            doc = Document(file)
            return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

    except Exception as e:
        st.sidebar.error(f"Extraction error: {str(e)}")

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
# User Input
# -------------------------------
user_query = st.chat_input("Ask a financial question...")

if user_query:

    if not st.session_state.document_loaded:
        st.error("Upload a document first!")
        st.stop()

    st.chat_message("user").write(user_query)

    # Retrieve
    context, score = retriever.retrieve(user_query)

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

        if not answer or len(answer.strip()) == 0:
            answer = "❌ No answer found in the document."

    # Output
    st.chat_message("assistant").write(answer)

    st.session_state.chat_history.append(("user", user_query))
    st.session_state.chat_history.append(("assistant", answer))