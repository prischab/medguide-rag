# MedGuide — Clinical Guideline RAG Assistant

> **Educational demo.** Answers are generated from a small set of public WHO guideline documents and are **not medical advice.**

A retrieval-augmented generation (RAG) system that answers medical questions grounded in real clinical guideline PDFs. Every answer is built only from retrieved source passages and cites the document and page it came from. When the guidelines don't cover a question, the system says so instead of guessing.

---

## What it does

Ask a question in plain language — *"How is advanced HIV disease managed?"* — and the system:

1. Searches a corpus of WHO clinical guidelines for the most relevant passages
2. Passes only those passages to an LLM with strict instructions to answer from them alone
3. Returns a plain-language answer with inline citations (`[Source 2]`) and a list of the documents and pages used
4. Refuses to answer when the corpus doesn't contain the information

This is the difference between RAG and a plain chatbot: the answer is **grounded** in real sources, not generated from the model's memory.

---

## Why RAG

A language model alone doesn't know your specific documents and can hallucinate confident but wrong answers. RAG fixes both problems: it retrieves the actual relevant text first, then constrains the model to answer only from that text — with citations so every claim is traceable.

---

## Architecture

The system has two pipelines: ingestion runs once to build the searchable store; the query pipeline runs on every question.

```
INGESTION (run once)
  PDFs ─► parse text ─► chunk (cross-document, filtered) ─► embed ─► ChromaDB

QUERY (per question)
  question ─► embed ─► vector search (top-k) ─► retrieved passages
                                                      │
                                                      ▼
                          LLM: "answer using ONLY these sources, cite them"
                                                      │
                                                      ▼
                                 grounded answer + citations ─► web UI
```

---

## Tech stack

| Layer | Tool |
|---|---|
| Language | Python |
| PDF parsing | PyMuPDF |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`, runs locally) |
| Vector store | ChromaDB (persistent) |
| LLM | Anthropic Claude API |
| Web framework | FastAPI |
| Frontend | HTML / CSS / vanilla JS |

---

## Evaluation

RAG systems are easy to make *look* like they work and hard to verify. This project includes an evaluation harness (`eval/run_eval.py`) that measures three behaviours against a labelled test set:

- **Retrieval accuracy** — for questions known to be covered, does the system retrieve from the correct source document?
- **Citation grounding** — do in-scope answers actually cite their sources?
- **Refusal accuracy** — for out-of-scope questions, does the system correctly decline instead of hallucinating?

**Results on the current test set (12 questions):**

| Metric | Score |
|---|---|
| Retrieval accuracy (in-scope) | 8 / 8 (100%) |
| Citation present (in-scope) | 8 / 8 (100%) |
| Refusal accuracy (out-of-scope) | 4 / 4 (100%) |
| **Overall** | **12 / 12 (100%)** |

The harness makes regressions easy to catch as documents are added or the pipeline changes — evaluation is treated as infrastructure, not a one-off check.

---

## Engineering notes

**Chunking strategy.** The first version chunked each PDF page independently. This surfaced title pages, headers, and reference lists in retrieval — short fragments that matched queries on keywords but carried no real content, so answers came back thin. Switching to **cross-document chunking with a minimum-length filter** (dropping fragments under 200 characters) removed ~500 noise chunks and made retrieved passages substantive. Answer quality improved markedly with no change to the model or prompt.

---

## Running locally

**Prerequisites:** Python 3.10+, an Anthropic API key.

```bash
# 1. Install dependencies
pip install pymupdf chromadb sentence-transformers anthropic python-dotenv fastapi uvicorn

# 2. Add your API key
echo "ANTHROPIC_API_KEY=your-key-here" > .env

# 3. Build the vector store from the PDFs in data/
python ingest.py

# 4. Start the web app
uvicorn app:app --reload
```

Then open **http://127.0.0.1:8000**.

Other entry points:
- `python generate.py` — ask questions in the terminal (CLI version)
- `python eval/run_eval.py` — run the evaluation harness
- FastAPI auto-docs at **http://127.0.0.1:8000/docs**

---

## Project structure

```
medguide-rag/
├── data/                 # WHO guideline PDFs (sources listed below)
├── eval/
│   ├── run_eval.py       # evaluation harness
│   └── test_questions.json
├── static/
│   └── index.html        # web UI
├── ingest.py             # build the vector store
├── rag.py                # retrieval + generation core
├── app.py                # FastAPI server
├── generate.py           # terminal interface
├── .env.example
└── .gitignore
```

---

## Document sources

The corpus uses openly available WHO clinical guidelines, including guidance on advanced HIV disease management, medical eligibility criteria for contraceptive use, prevention of catheter-related bloodstream infections, diagnosis and treatment of infertility, and COVID-19 clinical management. The PDFs themselves are not committed to the repository; see the WHO Guidelines library (https://www.who.int/publications/who-guidelines) for the source documents.

---

## Limitations & future work

- **Retrieval is dense-only.** Adding hybrid (keyword + vector) search or a re-ranking step would improve recall on multi-hop questions.
- **Small evaluation set.** The test set proves the core behaviours; expanding it would strengthen the guarantee.
- **No multi-document reasoning.** The system retrieves and summarises but doesn't compare or reconcile conflicting guidance across documents.
- **Possible extensions:** multilingual answering, retrieval over tables and figures, and an agentic layer that decides when to search versus answer directly.

---

> This project is for educational and portfolio purposes. It is not a medical device and must not be used for clinical decisions.
