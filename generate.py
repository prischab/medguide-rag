"""
generate.py — The answer layer. Retrieves relevant chunks, then asks Claude
to answer using ONLY those chunks, with citations.

This is RAG's "G" (generation), grounded on the "R" (retrieval) you already
verified works in test_retrieval.py.

Usage:
    python generate.py
Then type questions at the prompt. Type 'quit' to exit.
"""

import os
import chromadb
from chromadb.utils import embedding_functions
from anthropic import Anthropic
from dotenv import load_dotenv

# ---------- Config ----------
load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "guidelines"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K = 5
MODEL = "claude-sonnet-4-6"

client = Anthropic()  # automatically picks up ANTHROPIC_API_KEY from environment


def get_collection():
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    chroma = chromadb.PersistentClient(path=CHROMA_DIR)
    return chroma.get_collection(name=COLLECTION_NAME, embedding_function=embed_fn)


def retrieve(collection, question, k=TOP_K):
    """Return the top-k chunks with their source metadata."""
    results = collection.query(query_texts=[question], n_results=k)
    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
        })
    return chunks


def build_context(chunks):
    """Format retrieved chunks into a numbered context block for the prompt."""
    blocks = []
    for i, c in enumerate(chunks, 1):
        blocks.append(
            f"[Source {i}] (document: {c['source']}, page: {c['page']})\n{c['text']}"
        )
    return "\n\n".join(blocks)


def answer_question(collection, question):
    chunks = retrieve(collection, question)
    context = build_context(chunks)

    system_prompt = (
        "You are a medical information assistant for an EDUCATIONAL DEMO. "
        "You answer questions using ONLY the sources provided below. "
        "Rules:\n"
        "1. Answer using ONLY information in the sources. Do not use outside knowledge.\n"
        "2. If the sources do not contain the answer, say clearly: "
        "'The provided guidelines do not contain information to answer this question.' "
        "Do not guess.\n"
        "3. Cite the source number(s) you used inline, like [Source 2].\n"
        "4. This is not medical advice. Keep answers factual and grounded.\n\n"
        f"SOURCES:\n{context}"
    )

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=system_prompt,
        messages=[{"role": "user", "content": question}],
    )

    answer = response.content[0].text
    return answer, chunks


def main():
    collection = get_collection()
    print("MedGuide RAG — ask a question (type 'quit' to exit)\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        answer, chunks = answer_question(collection, question)

        print("\n--- ANSWER ---")
        print(answer)
        print("\n--- SOURCES USED ---")
        for i, c in enumerate(chunks, 1):
            print(f"[Source {i}] {c['source']} (page {c['page']})")
        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()