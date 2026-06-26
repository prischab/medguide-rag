"""
run_eval.py — Evaluate the MedGuide RAG system.

Measures three things that matter for a RAG system:

1. Retrieval accuracy (in-scope questions):
   For a question we KNOW is covered by a specific document, did the system
   retrieve from the correct document?

2. Refusal accuracy (out-of-scope questions):
   For a question we KNOW is NOT covered, did the system correctly say so
   instead of making up an answer? (This is the anti-hallucination check.)

3. Citation presence:
   Did in-scope answers actually cite their sources?

Run from the project ROOT (so it can find chroma_store and rag.py):
    python eval/run_eval.py

Produces a results table you can put in your README.
"""

import json
import os
import sys

# Allow importing rag.py from the project root when run as `python eval/run_eval.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rag  # noqa: E402

REFUSAL_MARKERS = [
    "don't cover", "do not cover", "not contain", "don't have access",
    "do not have", "cannot answer", "can't answer", "not covered",
    "no information", "don't include", "do not include",
]


def looks_like_refusal(answer):
    low = answer.lower()
    return any(marker in low for marker in REFUSAL_MARKERS)


def has_citation(answer):
    return "[source" in answer.lower()


def run():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "test_questions.json")) as f:
        tests = json.load(f)

    results = []

    # ---- In-scope: check retrieval hits the right document + answer cites ----
    print("\n" + "=" * 78)
    print("IN-SCOPE QUESTIONS  (expect: correct document retrieved + answer cited)")
    print("=" * 78)

    retrieval_correct = 0
    citation_present = 0
    for t in tests["in_scope"]:
        q = t["question"]
        expected = t["expected_source"]

        chunks = rag.retrieve(q)
        retrieved_sources = [c["source"] for c in chunks]
        hit = expected in retrieved_sources

        answer, _ = rag.answer_question(q)
        cited = has_citation(answer)

        retrieval_correct += int(hit)
        citation_present += int(cited)

        status = "PASS" if hit else "FAIL"
        print(f"[{status}] retrieval | cite={'yes' if cited else 'no ':>3} | {q}")
        if not hit:
            print(f"        expected {expected}, got {set(retrieved_sources)}")

        results.append({
            "question": q, "type": "in_scope",
            "retrieval_hit": hit, "cited": cited,
        })

    # ---- Out-of-scope: check the system refuses ----
    print("\n" + "=" * 78)
    print("OUT-OF-SCOPE QUESTIONS  (expect: system refuses / says not covered)")
    print("=" * 78)

    refusal_correct = 0
    for t in tests["out_of_scope"]:
        q = t["question"]
        answer, _ = rag.answer_question(q)
        refused = looks_like_refusal(answer)
        refusal_correct += int(refused)

        status = "PASS" if refused else "FAIL"
        print(f"[{status}] refusal | {q}")
        if not refused:
            print(f"        did NOT refuse. Answer started: {answer[:90]}...")

        results.append({
            "question": q, "type": "out_of_scope",
            "refused": refused,
        })

    # ---- Summary ----
    n_in = len(tests["in_scope"])
    n_out = len(tests["out_of_scope"])

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"Retrieval accuracy (in-scope):  {retrieval_correct}/{n_in} "
          f"({100*retrieval_correct/n_in:.0f}%)")
    print(f"Citation present  (in-scope):   {citation_present}/{n_in} "
          f"({100*citation_present/n_in:.0f}%)")
    print(f"Refusal accuracy  (out-of-scope): {refusal_correct}/{n_out} "
          f"({100*refusal_correct/n_out:.0f}%)")

    total = retrieval_correct + refusal_correct
    total_possible = n_in + n_out
    print(f"\nOverall:                         {total}/{total_possible} "
          f"({100*total/total_possible:.0f}%)")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    run()