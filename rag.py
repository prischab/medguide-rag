"""
rag.py — Reusable RAG core. Both generate.py (CLI) and app.py (API) use this.

Keeping the retrieval + generation logic in one place (instead of duplicating
it across the CLI and the API) is cleaner and means a fix only has to be made once.
"""

import os
import chromadb
from chromadb.utils import embedding_functions
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "guidelines"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K = 5
MODEL = "claude-sonnet-4-6"

_client = Anthropic()

# Load the collection once at import time so we don't reload the embedding
# model on every request (important for API performance).
_embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBED_MODEL
)
_chroma = chromadb.PersistentClient(path=CHROMA_DIR)
_collection = _chroma.get_collection(name=COLLECTION_NAME, embedding_function=_embed_fn)


def retrieve(question, k=TOP_K):
    results = _collection.query(query_texts=[question], n_results=k)
    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
        })
    return chunks


def _build_context(chunks):
    blocks = []
    for i, c in enumerate(chunks, 1):
        blocks.append(
            f"[Source {i}] (document: {c['source']}, page: {c['page']})\n{c['text']}"
        )
    return "\n\n".join(blocks)


def answer_question(question):
    """Return (answer_text, list_of_sources)."""
    chunks = retrieve(question)
    context = _build_context(chunks)

    system_prompt = (
        "You are a friendly medical information assistant for an EDUCATIONAL DEMO. "
        "You answer questions using ONLY the sources provided below.\n"
        "How to write your answer:\n"
        "- Use plain, everyday language a non-expert can understand. Explain jargon "
        "in simple terms.\n"
        "- Write in short, clear paragraphs and simple sentences. Do NOT use markdown "
        "headers (##), bold (**), or bullet symbols — just normal readable prose.\n"
        "- Keep it concise. Get to the point.\n"
        "Rules you must follow:\n"
        "1. Use ONLY information in the sources. Do not use outside knowledge.\n"
        "2. If the sources do not contain the answer, say plainly: "
        "'The guidelines I have access to don\'t cover this.' Do not guess.\n"
        "3. After a sentence that uses a source, cite it inline like [Source 2].\n"
        "4. This is not medical advice.\n\n"
        f"SOURCES:\n{context}"
    )

    response = _client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=system_prompt,
        messages=[{"role": "user", "content": question}],
    )

    answer = response.content[0].text
    sources = [{"source": c["source"], "page": c["page"]} for c in chunks]
    return answer, sources