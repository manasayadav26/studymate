# StudyMate - Single-file example Streamlit app
# Filename: studymate_app.py
# Description: Upload PDFs, extract text with PyMuPDF, embed with SentenceTransformers,
#              index with FAISS, query with semantic search, and generate answers using IBM watsonx Mixtral.
# NOTE: Fill in your IBM watsonx credentials and model_id before running.

import os
import tempfile
import pickle
from typing import List, Dict, Tuple

import fitz  # pymupdf
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import streamlit as st

# IBM watsonx AI SDK
from ibm_watsonx_ai.foundation_models.inference import ModelInference
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator

# -----------------------------
# Config
# -----------------------------
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384  # dimension for all-MiniLM-L6-v2
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 5

# IBM watsonx config - replace with your values or set as environment variables
WATSONX_API_KEY = os.getenv('WATSONX_API_KEY', '')
WATSONX_URL = os.getenv('WATSONX_URL', '')  # e.g. "https://api.us-south.watsonx.ai"
WATSONX_MODEL_ID = os.getenv('WATSONX_MODEL_ID', 'mixtral_8x7b_instruct_v01')

# -----------------------------
# Utilities: PDF extraction
# -----------------------------

def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes using PyMuPDF (fitz)."""
    with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name
    try:
        doc = fitz.open(tmp_path)
        texts = []
        for page in doc:
            # extract text in reading order (layout)
            texts.append(page.get_text('text'))
        return "\n\n".join(texts)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


# -----------------------------
# Utilities: chunking
# -----------------------------

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Simple whitespace-based sliding window chunker."""
    tokens = text.split()
    chunks = []
    start = 0
    n = len(tokens)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = " ".join(tokens[start:end])
        chunks.append(chunk)
        if end == n:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


# -----------------------------
# Vector store helpers
# -----------------------------

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    """Build a FAISS IndexFlatL2 index for exact nearest neighbor search."""
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype('float32'))
    return index


# -----------------------------
# IBM watsonx helper
# -----------------------------

def create_watsonx_client(api_key: str, url: str) -> ModelInference:
    """Create IBM watsonx ModelInference client (uses IBM SDK)."""
    if not api_key or not url:
        raise ValueError("Please set WATSONX_API_KEY and WATSONX_URL environment variables.")
    authenticator = IAMAuthenticator(api_key)
    client = ModelInference(credentials=authenticator, verify=True)
    client.base_url = url
    return client


def watsonx_generate_answer(client: ModelInference, model_id: str, prompt: str, max_tokens: int = 512) -> str:
    """Call watsonx model to generate text. Adjust params as needed."""
    params = {
        "input": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 0.95,
    }
    # The SDK's predict/infer method varies by version. Use `client.infer` or `client.predict` depending on your SDK.
    # We'll use `client.call_model` style with a conservative approach. If your SDK differs, check docs.
    response = client.post_model_inference(model_id=model_id, json=params)
    # Response parsing depends on exact SDK; attempt common fields
    try:
        result_text = response.get_result().get('output', '')
        if isinstance(result_text, list):
            result_text = ' '.join([str(x) for x in result_text])
        return str(result_text)
    except Exception:
        # fallback: stringify raw response
        return str(response)


# -----------------------------
# Main pipeline class
# -----------------------------
class StudyMate:
    def __init__(self, embedding_model_name: str = EMBEDDING_MODEL_NAME):
        st.debug(f"Loading embedder {embedding_model_name}...")
        self.embedder = SentenceTransformer(embedding_model_name)
        self.index = None
        self.metadatas: List[Dict] = []

    def ingest_pdfs(self, pdf_files: List[bytes]):
        all_chunks = []
        self.metadatas = []
        for i, pdf_bytes in enumerate(pdf_files):
            text = extract_text_from_pdf_bytes(pdf_bytes)
            chunks = chunk_text(text)
            for j, c in enumerate(chunks):
                all_chunks.append(c)
                self.metadatas.append({
                    'source_pdf': f'uploaded_{i}',
                    'chunk_id': len(self.metadatas),
                    'page_preview': c[:200]
                })
        if not all_chunks:
            st.warning("No text extracted from uploaded PDFs.")
            return
        embeddings = self.embedder.encode(all_chunks, convert_to_numpy=True, show_progress_bar=True)
        self.index = build_faiss_index(np.array(embeddings))
        # store embeddings vector map for retrieval by id (faiss returns indices)
        self.embeddings = np.array(embeddings).astype('float32')
        st.success(f"Ingested {len(all_chunks)} chunks from {len(pdf_files)} files.")

    def query(self, question: str, top_k: int = TOP_K) -> List[Tuple[float, Dict, str]]:
        if self.index is None:
            raise ValueError("Index is empty. Ingest PDFs first.")
        q_emb = self.embedder.encode([question], convert_to_numpy=True)
        D, I = self.index.search(np.array(q_emb).astype('float32'), top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            meta = self.metadatas[idx]
            chunk_text = self.embedder.tokenize if False else None
            # We don't keep full chunk text in metadata to reduce memory in this example; store it in metadata preview.
            # For a real app, keep the chunk texts in memory or a key->text mapping.
            results.append((float(score), meta, "<chunk text omitted in preview>"))
        return results


# -----------------------------
# Streamlit UI
# -----------------------------

def main():
    st.set_page_config(page_title="StudyMate — PDF QA", layout='wide')
    st.title("StudyMate — Conversational Q&A for Academic PDFs")

    st.sidebar.header("Index / Model settings")
    top_k = st.sidebar.number_input("Top K", min_value=1, max_value=20, value=TOP_K)
    chunk_size = st.sidebar.number_input("Chunk size (words)", min_value=100, max_value=2000, value=CHUNK_SIZE)
    chunk_overlap = st.sidebar.number_input("Chunk overlap (words)", min_value=0, max_value=1000, value=CHUNK_OVERLAP)

    uploaded = st.file_uploader("Upload one or more PDFs", type=['pdf'], accept_multiple_files=True)

    if 'studymate' not in st.session_state:
        st.session_state['studymate'] = StudyMate()

    if uploaded:
        if st.button("Ingest PDFs"):
            files_bytes = [f.read() for f in uploaded]
            with st.spinner("Extracting text and building index — this may take a while..."):
                st.session_state['studymate'].ingest_pdfs(files_bytes)

    question = st.text_input("Ask a question about your documents:")
    if st.button("Ask") and question:
        try:
            sm = st.session_state['studymate']
            with st.spinner("Searching..."):
                hits = sm.query(question, top_k=top_k)
            st.subheader("Top retrieved contexts")
            for score, meta, chunk in hits:
                st.write(f"Score: {score:.4f} — Source: {meta['source_pdf']} — Preview: {meta['page_preview']}")

            # Build prompt for Watsonx: include retrieved previews and the question
            context_texts = '\n\n'.join([meta['page_preview'] for _, meta, _ in hits])
            prompt = (
                "You are an academic assistant. Use the provided context to answer the user's question. If the answer is not contained in the context, say you cannot find it in the provided documents.\n\n"
                f"Context:\n{context_texts}\n\nQuestion: {question}\n\nAnswer concisely and cite the source_pdf in your final answer."
            )

            # Call IBM watsonx
            try:
                client = create_watsonx_client(WATSONX_API_KEY, WATSONX_URL)
                st.info(f"Calling watsonx model {WATSONX_MODEL_ID}...")
                raw_answer = watsonx_generate_answer(client, WATSONX_MODEL_ID, prompt, max_tokens=512)
                st.subheader("Answer")
                st.write(raw_answer)
            except Exception as e:
                st.error(f"Error calling watsonx: {e}")
        except Exception as e:
            st.error(f"Query failed: {e}")


if __name__ == '__main__':
    main()

# -----------------------------
# requirements.txt (paste to a file)
# -----------------------------
# streamlit
# pymupdf
# sentence-transformers
# faiss-cpu
# ibm-watsonx-ai
# ibm-cloud-sdk-core
# numpy

# -----------------------------
# README NOTES
# -----------------------------
# 1) Install requirements: pip install -r requirements.txt
# 2) Set environment variables WATSONX_API_KEY, WATSONX_URL, and optionally WATSONX_MODEL_ID
# 3) Run: streamlit run studymate_app.py
# 4) This example keeps chunk previews in metadata only to minimize memory. For production, keep chunk texts
#    or store them in a database and persist FAISS index + metadata to disk.
