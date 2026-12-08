"""
my_solutions.py - YOUR code for the ladder.

rag_eval_ladder.py imports these functions and tests them. Keeping your
code in its own file means a new version of the ladder never overwrites
your work.

FIRST: copy your Level 1-4 functions from your old rag_eval_ladder.py
and paste each one over the matching stub below.
"""


# ============================================================
# LEVEL 1 - paste your select_by_threshold() over this stub
# ============================================================
def select_by_threshold(ranking, threshold):
    """
    Return the ids of chunks whose score is >= threshold, in ranking order.

    Example (the refund question's ranking):
        threshold 0.70 -> ["refund", "payment"]     (0.88 and 0.71 pass)
        threshold 0.95 -> []                         (nothing passes)

    Hint: an empty list, a for loop, an if, .append().
    """
    # TODO: write this (about 5 lines)
    select_ids = []
    for item in ranking:
        if item["score"] >= threshold:
            select_ids.append(item["id"])
    return select_ids
    # raise NotImplementedError("Level 1: write select_by_threshold()")

# ============================================================
# LEVEL 2 - paste your select() over this stub
# ============================================================
def select(ranking, threshold, top_k):
    """
    Like Level 1, but keep at most top_k chunks.

    Example (the refund question):
        threshold 0.50, top_k 2  -> ["refund", "payment"]   (3 pass, keep 2)
        threshold 0.50, top_k 10 -> ["refund", "payment", "cancel"]

    Hint: reuse select_by_threshold(), then slice. One line is enough.
    """
    # TODO: write this (1-2 lines)
    selected_chunks = select_by_threshold(ranking, threshold)
    return selected_chunks[:top_k]
    # raise NotImplementedError("Level 2: write select()")

# ============================================================
# LEVEL 3 - paste your confusion() over this stub
# ============================================================

def confusion(expected_ids, retrieved_ids):
    """Return (tp, fp, fn)."""
    raise NotImplementedError("Level 3: paste your confusion() into my_solutions.py")


# ============================================================
# LEVEL 4 - paste your precision_recall_f1() over this stub
# ============================================================

def precision_recall_f1(tp, fp, fn):
    """Return (precision, recall, f1); 0.0 for any division by zero."""
    raise NotImplementedError("Level 4: paste your precision_recall_f1() into my_solutions.py")


# ============================================================
# LEVEL 5 - PROVIDED. Read every comment, then explain it back.
# ============================================================

def evaluate(questions, threshold, top_k):

    # Running totals across ALL questions.
    # Micro-averaging: add up the counts first, divide ONCE at the end.
    total_tp = 0
    total_fp = 0
    total_fn = 0

    # LEVEL 6 (your job): add two more counters here.
    #   unanswerable       = how many questions have expected == []
    #   correctly_rejected = how many of THOSE retrieved nothing

    for question in questions:

        # Level 2: which chunks did the retriever hand over?
        retrieved = select(question["ranking"], threshold, top_k)

        # Level 3: grade them against the ground truth.
        tp, fp, fn = confusion(question["expected"], retrieved)

        # Add this question's counts to the running totals.
        total_tp += tp
        total_fp += fp
        total_fn += fn

        # LEVEL 6 (your job): if this question is unanswerable, count it.
        #   If it ALSO retrieved nothing, count a correct rejection.

    # Level 4: one calculation, on the totals.
    precision, recall, f1 = precision_recall_f1(total_tp, total_fp, total_fn)

    # LEVEL 6 (your job): replace 0.0 with
    #   correctly_rejected / unanswerable, with a divide-by-zero guard.
    rejection_rate = 0.0

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "rejection_rate": rejection_rate,
    }


# ============================================================
# LEVEL 7 - write these two
# ============================================================

def sweep(questions, thresholds, top_k):
    """One evaluate() result per threshold, in the same order."""
    # Hint: a list comprehension that calls evaluate() for each threshold.
    raise NotImplementedError("Level 7: write sweep() in my_solutions.py")


def pick_best(results):
    """Result with the highest f1; ties go to the higher rejection_rate."""
    # Hint: max(results, key=lambda r: (r["f1"], r["rejection_rate"]))
    raise NotImplementedError("Level 7: write pick_best() in my_solutions.py")