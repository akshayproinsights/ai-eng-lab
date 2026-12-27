"""BM25 vs dense on the 20 dev questions. The holdout file is never opened here."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "04-bm25-from-scratch"))
from bm25_tf import bm25_idf, bm25_search, build_counts, build_index, doc_freqs  # pyright: ignore[reportMissingImports]

from dense import dense_rank, embed_all
from loader import SOURCES, Chunk, build_chunks, load_documents


def answers_in(chunk, row):
    """Numbers of the expected answers this chunk contains, or an empty set."""
    return {
        i for i, label in enumerate(row["relevant"])
        if label["doc"] == chunk.doc_id and " ".join(label["evidence"].split()) in chunk.text
    }


def score_query(ranked, row, k=5):
    """ranked = chunks, best first. Returns (recall, reciprocal_rank) for the top k."""
    ranked = ranked[:k]
    found = {i for i, chunk in enumerate(ranked) for i in answers_in(chunk, row)}
    if not row["relevant"]:
        return None, None
    if len(found) == 0:
        return 0.0, 0.0
    if len(found) == len(row["relevant"]):
        recall = 1.0
    if len(found) == 0:
        recall = 0.0    
    if len(found) < len(row["relevant"]):   
        # recall = len(found) / len(row["relevant"])
        recall = 1.0 if row["need"] == "any" else len(found) / len(row["relevant"])
    rr = 1.0 / (min((i for i, chunk in enumerate(ranked) if answers_in(chunk, row)), default=k) + 1)
    return recall, rr   
    # raise NotImplementedError("your part")


def check_score_query():
    def chunk(doc, text):
        return Chunk(f"{doc}::{text}", doc, "", text)

    a, b, noise = chunk("A", "fix a"), chunk("B", "fix b"), chunk("X", "noise")
    labels = [{"doc": "A", "evidence": "fix a"}, {"doc": "B", "evidence": "fix b"}]
    any_row = {"need": "any", "relevant": labels}
    all_row = {"need": "all", "relevant": labels}

    assert score_query([a, noise], {"need": "any", "relevant": []}) == (None, None)
    assert score_query([noise, a], any_row) == (1.0, 0.5)
    assert score_query([noise, a], all_row) == (0.5, 0.5)
    assert score_query([a, b], all_row) == (1.0, 1.0)
    assert score_query([a, a, noise], all_row) == (0.5, 1.0)
    assert score_query([noise, noise, a], any_row, k=2) == (0.0, 0.0)


def first_right_rank(ranked, row):
    for rank, chunk in enumerate(ranked, start=1):
        if answers_in(chunk, row):
            return rank
    return None


def evaluate(name, rankings, rows, k=5):
    print(f"\n{name}")
    print(f"{'id':5} {'type':15} {'R@' + str(k):>5} {'RR':>5} {'rank':>5}  question")
    recalls, rrs = [], []
    for row, ranked in zip(rows, rankings):
        recall, rr = score_query(ranked, row, k)
        if recall is None:
            continue
        recalls.append(recall)
        rrs.append(rr)
        rank = first_right_rank(ranked, row) or ">50"
        print(f"{row['qid']:5} {row['type']:15} {recall:5.2f} {rr:5.2f} {rank:>5}  {row['query'][:60]}")
    print(f"{name}: Recall@{k} = {sum(recalls) / len(recalls):.2f}, "
          f"MRR@{k} = {sum(rrs) / len(rrs):.2f}  ({len(recalls)} questions)")


def main():
    check_score_query()
    chunks = build_chunks(load_documents(), size=200, overlap=40)
    by_id = {c.chunk_id: c for c in chunks}
    with open(SOURCES / "golden_set_v1_dev.jsonl", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]

    texts = {c.chunk_id: c.text for c in chunks}
    counts = build_counts(texts)
    idf = bm25_idf(doc_freqs(build_index(texts)), len(texts))
    bm25 = [[by_id[i] for i, _ in bm25_search(r["query"], counts, idf, k=50)] for r in rows]
    evaluate("BM25", bm25, rows)

    print()
    matrix = embed_all([c.text for c in chunks], "RETRIEVAL_DOCUMENT")
    questions = embed_all([r["query"] for r in rows], "RETRIEVAL_QUERY")
    ids = [c.chunk_id for c in chunks]
    dense = [[by_id[i] for i in dense_rank(q, matrix, ids)] for q in questions]
    evaluate("Dense", dense, rows)


if __name__ == "__main__":
    main()
