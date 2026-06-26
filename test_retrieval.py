"""
test_retrieval.py — Sanity-check that retrieval works BEFORE building the LLM layer.

This is the most important checkpoint in the whole project. If the chunks
that come back here aren't relevant to the question, nothing downstream will
work no matter how good your prompt is. Fix retrieval first.

Usage:
    python test_retrieval.py
"""

import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "guidelines"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K = 4   # how many chunks to retrieve per question


def get_collection():
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(name=COLLECTION_NAME, embedding_function=embed_fn)


def search(collection, question, k=TOP_K):
    results = collection.query(query_texts=[question], n_results=k)
    return results


def main():
    collection = get_collection()

    # Edit these to match what's actually in YOUR documents
    test_questions = [
        "What are the eligibility criteria for contraceptive use?",
        "How is advanced HIV disease managed?",
        "What causes infertility and how is it diagnosed?",
        "How are bloodstream infections prevented?",
    ]

    for q in test_questions:
        print("=" * 70)
        print(f"QUESTION: {q}\n")
        results = search(collection, q)

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        for rank, (doc, meta, dist) in enumerate(zip(docs, metas, dists), 1):
            # lower distance = more similar
            print(f"[{rank}] source: {meta['source']} (page {meta['page']}) "
                  f"| distance: {dist:.3f}")
            print(f"    {doc[:200].replace(chr(10), ' ')}...")
            print()


if __name__ == "__main__":
    main()