"""
app.py
------
Streamlit frontend for the PDF Q&A chatbot.
Run locally with: streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import (
    extract_text_from_pdf,
    split_text_into_chunks,
    build_vector_store,
    build_qa_chain,
    ask_question,
)

# Load .env file for local development
load_dotenv()


def get_api_key() -> str:
    """Gets Groq API key from Streamlit secrets (cloud) or .env (local)."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


# ── PAGE CONFIG ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Q&A Chatbot",
    page_icon="📄",
    layout="centered"
)

st.title("📄 PDF Q&A Chatbot")
st.caption("Upload a PDF and ask questions. Answers come only from your document — no hallucinations.")

# ── SIDEBAR ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    manual_key = st.text_input(
        "Groq API Key (optional if set in .env)",
        type="password",
        placeholder="gsk_..."
    )
    st.markdown("---")
    st.markdown("**LLM:** llama3-8b-8192 via Groq")
    st.markdown("**Embeddings:** all-MiniLM-L6-v2")
    st.markdown("**Vector store:** FAISS")
    st.markdown("**Framework:** LangChain LCEL")

groq_api_key = manual_key or get_api_key()

# ── SESSION STATE ────────────────────────────────────────────────────
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

# ── PDF UPLOAD ───────────────────────────────────────────────────────
st.subheader("1. Upload your PDF")
uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

if uploaded_file and not st.session_state.pdf_processed:
    if not groq_api_key:
        st.error("⚠️ No Groq API key found. Add it to .env or enter it in the sidebar.")
        st.stop()

    with st.spinner("Reading and indexing your PDF... (first run downloads the embedding model, ~1 min)"):
        try:
            raw_text = extract_text_from_pdf(uploaded_file)

            if not raw_text.strip():
                st.error("Could not extract text. Your PDF may be a scanned image.")
                st.stop()

            chunks = split_text_into_chunks(raw_text)
            vector_store = build_vector_store(chunks)
            st.session_state.qa_chain = build_qa_chain(vector_store, groq_api_key)
            st.session_state.pdf_processed = True

            st.success(
                f"✅ Done! {len(raw_text):,} characters → {len(chunks)} chunks → indexed in FAISS."
            )

        except Exception as e:
            st.error(f"Error processing PDF: {e}")

if st.session_state.pdf_processed:
    if st.button("🔄 Upload a different PDF"):
        st.session_state.qa_chain = None
        st.session_state.chat_history = []
        st.session_state.pdf_processed = False
        st.rerun()

# ── CHAT INTERFACE ───────────────────────────────────────────────────
if st.session_state.pdf_processed and st.session_state.qa_chain:
    st.markdown("---")
    st.subheader("2. Ask questions about your PDF")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_question = st.chat_input("Ask anything about the document...")

    if user_question:
        with st.chat_message("user"):
            st.markdown(user_question)
        st.session_state.chat_history.append({"role": "user", "content": user_question})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = ask_question(st.session_state.qa_chain, user_question)
                    answer = result["result"]
                    st.markdown(answer)

                    with st.expander("📚 Source chunks used to answer"):
                        for i, doc in enumerate(result["source_documents"], 1):
                            st.markdown(f"**Chunk {i}:**")
                            st.text(doc.page_content[:400] + "...")
                            st.markdown("---")

                    st.session_state.chat_history.append({"role": "assistant", "content": answer})

                except Exception as e:
                    st.error(f"Error: {e}")

elif not st.session_state.pdf_processed:
    st.info("👆 Upload a PDF above to get started.")