"""
threshold_sweep.py - choose the similarity threshold from evidence, not a guess.

  Step 1  Embed every golden-set question ONCE and cache the cosine scores.
  Step 2  Sweep many thresholds offline (no API calls, instant).
  Step 3  Plot precision / recall / F1 and the raw score distribution,
          then pick a threshold you can defend.

Run:
  python threshold_sweep.py            # uses semantic_scores.json if it exists
  python threshold_sweep.py --refresh  # re-embeds the questions (costs API calls)

Put this file next to your RAG script and set RAG_MODULE below.
"""

import argparse
import importlib
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt

RAG_MODULE = "rag_app"  # <-- your RAG script's filename, without ".py"
CACHE_FILE = Path("semantic_scores.json")
TOP_K = 3
CURRENT_THRESHOLD = 0.70
THRESHOLDS = [round(0.30 + 0.01 * i, 2) for i in range(66)]  # 0.30 ... 0.95


# ============================================================
# 1. COLLECT SCORES ONCE
# Embedding calls cost money and time. Scores do not change unless the
# embedding model, dimensions, chunks or questions change, so cache them.
# ============================================================

def collect_scores(refresh=False):

    if CACHE_FILE.exists() and not refresh:
        cache = json.loads(CACHE_FILE.read_text())
        print(f"Loaded cached scores: {CACHE_FILE} "
              f"({cache['embedding_model']}, {cache['dimensions']}-d)")
        return cache["records"]

    # Importing your script runs its top-level prints. main() does not run,
    # because it is guarded by `if __name__ == "__main__"`.
    rag = importlib.import_module(RAG_MODULE)

    knowledge_base = rag.build_knowledge_base(rag.chunks)

    records = []
    for question, expected_ids in rag.test_questions:
        ranking = rag.semantic_search(question, knowledge_base)
        records.append({
            "question": question,
            "expected": expected_ids,
            "ranking": [
                {"id": r["id"], "score": round(r["score"], 6)}
                for r in ranking
            ],
        })

    # Store the model and dimensions with the scores: scores from a
    # different embedding model are not comparable.
    CACHE_FILE.write_text(json.dumps({
        "embedding_model": rag.EMBEDDING_MODEL,
        "dimensions": rag.DIMENSIONS,
        "records": records,
    }, indent=2))

    print(f"Saved {len(records)} query rankings to {CACHE_FILE}")
    return records


# ============================================================
# 2. YOUR TURN - write this function yourself
# Do not copy evaluate_strategy() from your RAG script. Close it and
# write this from memory. self_check() below tells you if it is right.
# ============================================================

def evaluate_threshold(records, threshold, top_k):
    """
    For each record:
      - selected = chunks whose score >= threshold, then keep the first top_k
        (ranking is already sorted, highest score first)
      - compare the selected ids with record["expected"]

    Add up TP, FP and FN across ALL queries (micro-average), then return:
      {
        "threshold": threshold,
        "precision": ...,
        "recall": ...,
        "f1": ...,
        "rejection_rate": ...,  # share of unanswerable queries
                                # (expected == []) where nothing was selected
      }

    Decide for yourself what to return when a denominator is 0,
    and be ready to explain why.
    """
    raise NotImplementedError(
        "Write evaluate_threshold() yourself, then run this file again."
    )


def self_check():
    """Tiny hand-made data with answers you can verify on paper."""

    toy = [
        {   # answerable: chunk 1 is the right answer
            "question": "toy answerable",
            "expected": [1],
            "ranking": [{"id": 1, "score": 0.90}, {"id": 2, "score": 0.60}],
        },
        {   # unanswerable: nothing should be retrieved
            "question": "toy unanswerable",
            "expected": [],
            "ranking": [{"id": 1, "score": 0.50}, {"id": 2, "score": 0.40}],
        },
    ]

    # Threshold 0.55 -> query 1 selects [1, 2]: TP=1, FP=1, FN=0
    #                   query 2 selects []:     correctly rejected
    r = evaluate_threshold(toy, 0.55, 3)
    assert abs(r["precision"] - 1 / 2) < 1e-9, r
    assert abs(r["recall"] - 1.0) < 1e-9, r
    assert abs(r["f1"] - 2 / 3) < 1e-9, r
    assert abs(r["rejection_rate"] - 1.0) < 1e-9, r

    # Threshold 0.45 -> query 2 now selects [1]: one more FP, rejection fails
    r = evaluate_threshold(toy, 0.45, 3)
    assert abs(r["precision"] - 1 / 3) < 1e-9, r
    assert abs(r["rejection_rate"] - 0.0) < 1e-9, r

    # Top-K must cap the selection: K=1 keeps only chunk 1 for query 1
    r = evaluate_threshold(toy, 0.55, 1)
    assert abs(r["precision"] - 1.0) < 1e-9, r

    # Nothing passes: every denominator is 0. Must not crash.
    r = evaluate_threshold(toy, 0.99, 3)
    for key in ("precision", "recall", "f1", "rejection_rate"):
        assert isinstance(r[key], (int, float)), (key, r)

    print("self_check passed")


# ============================================================
# 3. SWEEP, REPORT AND PICK
# ============================================================

def sweep(records):

    results = [evaluate_threshold(records, t, TOP_K) for t in THRESHOLDS]

    print(f"\n{'Threshold':<11}{'Precision':<11}{'Recall':<9}"
          f"{'F1':<9}{'Rejection':<10}")
    for r in results:
        if round(r["threshold"] * 100) % 5 == 0:  # print every 0.05
            print(f"{r['threshold']:<11.2f}{r['precision']:<11.0%}"
                  f"{r['recall']:<9.0%}{r['f1']:<9.0%}"
                  f"{r['rejection_rate']:<10.0%}")

    # Best = highest F1, ties broken by better rejection of unanswerable
    # questions. Many neighbouring thresholds often tie; take the middle of
    # that plateau so the threshold sits as far as possible from the edges.
    best_key = max((r["f1"], r["rejection_rate"]) for r in results)
    plateau = [r for r in results
               if abs(r["f1"] - best_key[0]) < 1e-9
               and abs(r["rejection_rate"] - best_key[1]) < 1e-9]
    chosen = plateau[len(plateau) // 2]

    print(f"\nBest F1 = {best_key[0]:.0%} with rejection {best_key[1]:.0%}, "
          f"for thresholds {plateau[0]['threshold']:.2f}"
          f" to {plateau[-1]['threshold']:.2f}")
    print(f"Chosen (middle of that range): {chosen['threshold']:.2f}")

    return results, chosen


def print_score_margins(records):
    """Per query: is there a gap between relevant and irrelevant scores?"""

    print(f"\n{'Question':<52}{'Lowest relevant':<17}{'Highest irrelevant':<19}")
    for rec in records:
        expected = set(rec["expected"])
        relevant = [c["score"] for c in rec["ranking"] if c["id"] in expected]
        irrelevant = [c["score"] for c in rec["ranking"] if c["id"] not in expected]
        low_rel = f"{min(relevant):.3f}" if relevant else "-"
        high_irr = f"{max(irrelevant):.3f}" if irrelevant else "-"
        print(f"{rec['question'][:50]:<52}{low_rel:<17}{high_irr:<19}")


# ============================================================
# 4. PLOT
# Top:    precision, recall and F1 as the threshold moves.
# Bottom: every (question, chunk) score. The threshold is a vertical
#         line: everything to its right gets retrieved.
# ============================================================

COLORS = {"precision": "#257de0", "recall": "#f47230", "f1": "#00b894"}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
IRRELEVANT = "#9c9c9c"


def plot(results, records, chosen, path="threshold_sweep.png"):

    thresholds = [r["threshold"] for r in results]

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.4]},
    )

    for key, label in [("precision", "Precision"),
                       ("recall", "Recall"),
                       ("f1", "F1")]:
        values = [r[key] * 100 for r in results]
        top.plot(thresholds, values, color=COLORS[key], linewidth=2, label=label)

    bottom.set_xlabel("Similarity threshold (cosine)", color=TEXT)
    top.set_ylabel("Score (%)", color=TEXT)
    top.set_ylim(-3, 105)
    top.set_title(f"Retrieval quality vs threshold (Top-K = {TOP_K}, "
                  f"{len(records)} golden queries)",
                  loc="left", fontsize=11, color=TEXT, pad=28)

    # Score distribution: relevant pairs vs irrelevant pairs
    rng = random.Random(7)
    for rec in records:
        expected = set(rec["expected"])
        for c in rec["ranking"]:
            is_relevant = c["id"] in expected
            y = (1 if is_relevant else 0) + rng.uniform(-0.18, 0.18)
            bottom.scatter(c["score"], y, s=28,
                           color=COLORS["precision"] if is_relevant else IRRELEVANT,
                           edgecolor="white", linewidth=0.8, zorder=3)

    bottom.set_yticks([0, 1])
    bottom.set_yticklabels(["Irrelevant pairs", "Relevant pairs"], color=TEXT)
    bottom.set_ylim(-0.6, 1.6)

    # Reference lines on both panels (labelled once, in the legend)
    for ax in (top, bottom):
        ax.axvline(chosen["threshold"], color=TEXT, linewidth=1, linestyle="--",
                   label=f"Chosen {chosen['threshold']:.2f}" if ax is top else None)
        ax.axvline(CURRENT_THRESHOLD, color=MUTED, linewidth=1, linestyle=":",
                   label=f"Current {CURRENT_THRESHOLD:.2f}" if ax is top else None)
        ax.grid(axis="y" if ax is top else "x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)

    top.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5,
               frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"\nSaved plot: {path}")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true",
                        help="re-embed questions instead of using the cache")
    args = parser.parse_args()

    self_check()  # stops here until evaluate_threshold() is correct

    records = collect_scores(refresh=args.refresh)
    print_score_margins(records)
    results, chosen = sweep(records)
    plot(results, records, chosen)


if __name__ == "__main__":
    main()
