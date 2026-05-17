"""
rag_pipeline.py
---------------
All RAG logic in one file:
  1. Extract text from PDF
  2. Split into chunks
  3. Embed chunks with HuggingFace (free, no API key)
  4. Store in FAISS vector store
  5. Build a retrieval + LLM chain using modern LCEL syntax
  6. Answer questions grounded only in document context
"""

import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# ── 1. PDF TEXT EXTRACTION ──────────────────────────────────────────
def extract_text_from_pdf(pdf_file) -> str:
    """
    Reads every page of the uploaded PDF and returns all text as one string.
    pdf_file: file-like object from st.file_uploader
    """
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


# ── 2. TEXT SPLITTING ───────────────────────────────────────────────
def split_text_into_chunks(text: str):
    """
    Splits the full document text into overlapping chunks.
    chunk_size=1000  → each chunk is ~1000 characters
    chunk_overlap=200 → consecutive chunks share 200 characters
                        so sentences are never cut off abruptly
    Returns a list of LangChain Document objects.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return splitter.create_documents([text])


# ── 3 + 4. EMBEDDING + FAISS ────────────────────────────────────────
def build_vector_store(chunks):
    """
    Converts each chunk into a vector using a free HuggingFace model,
    then stores all vectors in a FAISS index for fast similarity search.
    No API key needed — the model runs locally on your machine.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


# ── 5. BUILD QA CHAIN (modern LCEL style) ───────────────────────────
def build_qa_chain(vector_store, groq_api_key: str) -> dict:
    """
    Builds a RAG chain using LangChain Expression Language (LCEL).

    Chain flow:
      question ──► retriever (top-3 chunks from FAISS)
                ──► prompt (chunks + question filled in)
                ──► Groq LLM (llama3-8b-8192)
                ──► StrOutputParser (extracts answer text)

    Returns a dict with 'chain' and 'retriever' so app.py
    can both get the answer and show the source chunks.
    """
    prompt_template = PromptTemplate.from_template("""
You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the provided document."
Do not use any outside knowledge.

Context:
{context}

Question: {question}

Answer:""")

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="llama-3.1-8b-instant",
        temperature=0.2,
        max_tokens=1024,
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # LCEL pipe chain: | means "pass output of left into right"
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return {"chain": chain, "retriever": retriever}


# ── 6. ASK A QUESTION ───────────────────────────────────────────────
def ask_question(qa_chain: dict, question: str) -> dict:
    """
    Runs the question through the chain and also fetches source chunks.
    Returns: { "result": answer_string, "source_documents": [Document, ...] }
    """
    answer = qa_chain["chain"].invoke(question)
    source_docs = qa_chain["retriever"].invoke(question)
    return {"result": answer, "source_documents": source_docs}