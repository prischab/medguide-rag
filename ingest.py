"""
ingest.py — Build the vector store from clinical guideline PDFs.

v2 improvements over v1:
- Chunks across the WHOLE document instead of page-by-page, so passages
  aren't cut off at page boundaries (gives fuller, more useful content).
- Filters out tiny chunks (titles, headers, page numbers) that were
  crowding out real content in retrieval.
- Still tracks page numbers for citations by recording where each chunk starts.

Run this ONCE (or whenever you add/change documents in data/).

Usage:
    python ingest.py
"""

import os
import fitz  # PyMuPDF
import chromadb
from chromadb.utils import embedding_functions

# ---------- Config ----------
DATA_DIR = "data"
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "guidelines"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 200   # skip chunks shorter than this (titles, headers, page numbers)


def load_pdf_with_pages(pdf_path):
    """Return the full document text plus a map of character-offset -> page number.
    The offset map lets us figure out which page a chunk started on, for citations."""
    doc = fitz.open(pdf_path)
    full_text = ""
    offset_to_page = []  # list of (start_offset, page_number)

    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            offset_to_page.append((len(full_text), i + 1))
            full_text += text + "\n\n"
    doc.close()
    return full_text, offset_to_page


def page_for_offset(offset, offset_to_page):
    """Given a character offset, find which page it falls on."""
    page = 1
    for start_offset, page_num in offset_to_page:
        if offset >= start_offset:
            page = page_num
        else:
            break
    return page


def chunk_document(full_text, offset_to_page, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split the whole document into overlapping chunks, tagging each with the
    page it started on. Skips chunks that are too short to be useful content."""
    chunks = []
    start = 0
    while start < len(full_text):
        end = start + size
        chunk = full_text[start:end].strip()

        # Skip tiny chunks — these are almost always titles/headers/page numbers
        if len(chunk) >= MIN_CHUNK_CHARS:
            page = page_for_offset(start, offset_to_page)
            chunks.append((chunk, page))

        start += size - overlap
    return chunks


def build_store():
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
    )

    documents, metadatas, ids = [], [], []
    chunk_counter = 0

    pdf_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"No PDFs found in '{DATA_DIR}/'. Put your guideline PDFs there first.")
        return

    for pdf_file in pdf_files:
        path = os.path.join(DATA_DIR, pdf_file)
        print(f"Reading {pdf_file} ...")
        full_text, offset_to_page = load_pdf_with_pages(path)
        chunks = chunk_document(full_text, offset_to_page)

        for chunk_text, page_num in chunks:
            documents.append(chunk_text)
            metadatas.append({"source": pdf_file, "page": page_num})
            ids.append(f"chunk_{chunk_counter}")
            chunk_counter += 1

    print(f"\nTotal chunks (after filtering short ones): {len(documents)}. "
          f"Embedding and storing (this may take a minute)...")

    BATCH = 100
    for i in range(0, len(documents), BATCH):
        collection.add(
            documents=documents[i:i + BATCH],
            metadatas=metadatas[i:i + BATCH],
            ids=ids[i:i + BATCH],
        )
        print(f"  stored {min(i + BATCH, len(documents))}/{len(documents)}")

    print(f"\nDone. Vector store rebuilt at '{CHROMA_DIR}/' with {len(documents)} chunks.")


if __name__ == "__main__":
    build_store()