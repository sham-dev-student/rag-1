import streamlit as st
from google import genai
import chromadb
from sentence_transformers import SentenceTransformer
from google.genai import errors

# --- Page Setup ---
st.set_page_config(page_title="My RAG Assistant", page_icon="🤖")
st.title("🤖 Document Q&A (RAG)")

# --- Load API Key from Streamlit Secrets ---
if "GEMINI_API_KEY" not in st.secrets:
    st.error("Missing GEMINI_API_KEY in Streamlit Secrets!")
    st.stop()

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# --- Cache Models so they only load once ---
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_embedder()

# --- Overlapping Character Chunker ---
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# --- Session State for Vector DB ---
if "collection" not in st.session_state:
    chroma_client = chromadb.Client()
    st.session_state.collection = chroma_client.get_or_create_collection(
        name="rag_docs",
        metadata={"hnsw:space": "cosine"}
    )

# --- Step 1: Ingest Text ---
with st.sidebar:
    st.header("1. Add Knowledge")
    raw_text = st.text_area("Paste your notes or document text here:", height=250)
    if st.button("Index Document"):
        if raw_text.strip():
            with st.spinner("Chunking & embedding..."):
                chunks = chunk_text(raw_text)
                embeddings = embedder.encode(chunks).tolist()
                ids = [f"chunk_{i}" for i in range(len(chunks))]

                # Reset collection for fresh upload
                chroma_client = chromadb.Client()
                chroma_client.delete_collection("rag_docs")
                collection = chroma_client.get_or_create_collection(
                    name="rag_docs",
                    metadata={"hnsw:space": "cosine"}
                )
                collection.add(documents=chunks, embeddings=embeddings, ids=ids)
                st.session_state.collection = collection
            st.success(f"Indexed {len(chunks)} chunks!")
        else:
            st.warning("Please paste some text first.")

# --- Step 2: Query & Generate ---
st.header("2. Ask a Question")
query = st.text_input("What do you want to know from your document?")

if st.button("Ask AI") and query.strip():
    collection = st.session_state.collection
    if collection.count() == 0:
        st.warning("Please paste and index a document in the sidebar first.")
    else:
        with st.spinner("Searching & generating answer..."):
            # Embed query and retrieve top 3 chunks
            query_embedding = embedder.encode([query]).tolist()
            results = collection.query(query_embeddings=query_embedding, n_results=min(3, collection.count()))
            context = "\n\n---\n\n".join(results["documents"][0])

            # Generate grounded answer
            prompt = f"""Answer the user's question using ONLY the context below. If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {query}
"""
            models_to_try = [
                "gemini-3.5-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.8-flash",
            ]
            response = None
            last_error = None

            for model_name in models_to_try:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt
                    )
                    break
                except errors.ServerError as e:
                    last_error = e
                    continue

            if response is None:
                st.error(f"All Gemini models are temporarily unavailable: {last_error}")
                st.stop()

        st.subheader("Answer")
        st.write(response.text)

        with st.expander("View Retrieved Context Chunks"):
            for i, doc in enumerate(results["documents"][0], 1):
                st.markdown(f"**Chunk {i}:** {doc}")
