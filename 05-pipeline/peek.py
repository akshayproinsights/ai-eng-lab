"""Look inside the pipeline for one question, one stage at a time.

python 05-pipeline/peek.py "what is DEV 530?" DEV-530
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "04-bm25-from-scratch"))
from bm25_tf import (bm25_credit, bm25_idf, bm25_search, build_counts, build_index,
                     counts_len, doc_freqs, tokenize)

from dense import cache_key, embed_all, read_cache
from loader import build_chunks, load_documents, split_sections


def title(text):
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else "what is DEV 530?"
    wanted = sys.argv[2] if len(sys.argv) > 2 else "DEV-530"

    docs = load_documents()
    chunks = build_chunks(docs)
    doc = next(d for d in docs if wanted in d.doc_id)
    mine = [c for c in chunks if c.doc_id == doc.doc_id]

    title(f"1. DOCUMENT  {doc.doc_id}")
    print(f"title: {doc.title}\nbody, first 300 characters:\n{doc.body[:300]}")

    title("2. SECTIONS (cut at headings)")
    for heading, text in split_sections(doc.body)[:6]:
        print(f"{heading:25} {len(text.split()):4} words")

    title(f"3. CHUNKS (this document has {len(mine)}, first 3 shown)")
    for c in mine[:3]:
        print(f"{c.chunk_id}\n{c.text[:250]}\n")

    texts = {c.chunk_id: c.text for c in chunks}
    counts = build_counts(texts)
    idf = bm25_idf(doc_freqs(build_index(texts)), len(texts))
    lengths = counts_len(counts)
    average = sum(lengths.values()) / len(lengths)

    title("4. BM25 VIEW of the first chunk: words and counts")
    print(dict(counts[mine[0].chunk_id].most_common(12)))
    print(f"different words in the whole corpus: {len(idf)}")

    title("5. BM25 SCORES: which word gave which points")
    words = sorted(set(tokenize(question)))
    print("IDF:", {w: round(idf.get(w, 0), 2) for w in words})
    for chunk_id, score in bm25_search(question, counts, idf, k=5):
        points = {
            w: round(idf[w] * bm25_credit(counts[chunk_id][w], lengths[chunk_id], average), 2)
            for w in words if counts[chunk_id][w]
        }
        print(f"{score:6.2f}  {lengths[chunk_id]:4} words  {chunk_id}  {points}")

    title("6. DENSE VIEW: 768 numbers per chunk")
    cache = read_cache()
    keys = [cache_key(c.text, "RETRIEVAL_DOCUMENT") for c in chunks]
    ready = sum(k in cache for k in keys)
    if ready < len(chunks):
        print(f"{ready} of {len(chunks)} vectors saved. Finish compare.py first.")
        return
    matrix = embed_all([c.text for c in chunks], "RETRIEVAL_DOCUMENT")
    query_vector = embed_all([question], "RETRIEVAL_QUERY")[0]
    first = matrix[chunks.index(mine[0])]
    print("question   :", np.round(query_vector[:8], 3), "...")
    print("first chunk:", np.round(first[:8], 3), "...")

    title("7. DENSE SCORES: cosine between question and chunk")
    scores = matrix @ query_vector
    for i in sorted(range(len(chunks)), key=lambda i: -scores[i])[:5]:
        print(f"{scores[i]:.3f}  {chunks[i].chunk_id}")


if __name__ == "__main__":
    main()
