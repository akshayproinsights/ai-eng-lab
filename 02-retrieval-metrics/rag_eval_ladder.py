"""
rag_eval_ladder.py - retrieval evaluation, one level at a time.

Example: a food-delivery support bot with 5 help-article chunks.
Each level asks you to write ONE small function. Each level builds on
the previous one. Level 8 plugs your code into your real Gemini RAG.

Run a level:
    python rag_eval_ladder.py 1
    python rag_eval_ladder.py 2
    ...

Rules
  - Write every TODO yourself. No AI, no copying from your rag.py.
  - Read the level's docstring first. Trace the example on paper.
  - Move to the next level only when you see "LEVEL N: ALL PASSED".
"""

import sys


# ============================================================
# THE DATA (read it, don't change it)
# ============================================================

# The knowledge base. You never need the text in code; it's here so
# you can judge for yourself whether a chunk answers a question.
KNOWLEDGE_BASE = {
    "refund":  "Refunds reach your original payment method in 5-7 days.",
    "payment": "If a payment fails, any deducted money is auto-reversed in 48 hours.",
    "cancel":  "Orders can be cancelled until the restaurant accepts them.",
    "late":    "If delivery is 30+ minutes late, you get a coupon.",
    "address": "You can change the delivery address until the order is picked up.",
}


def _ranking(pairs):
    return [{"id": chunk_id, "score": score} for chunk_id, score in pairs]


# Answerable questions. "ranking" = what the retriever scored for each
# chunk, already sorted best first. "expected" = the correct chunk ids.
ANSWERABLE = [
    {"question": "When will I get my refund?",
     "expected": ["refund"],
     "ranking": _ranking([("refund", 0.88), ("payment", 0.71), ("cancel", 0.55),
                          ("late", 0.40), ("address", 0.22)])},

    {"question": "My payment failed but money was deducted",
     "expected": ["payment", "refund"],
     "ranking": _ranking([("payment", 0.84), ("refund", 0.69), ("cancel", 0.48),
                          ("address", 0.30), ("late", 0.25)])},

    {"question": "My food is 40 minutes late",
     "expected": ["late"],
     "ranking": _ranking([("late", 0.79), ("cancel", 0.58), ("refund", 0.51),
                          ("address", 0.33), ("payment", 0.20)])},

    {"question": "Can I cancel my order?",
     "expected": ["cancel"],
     "ranking": _ranking([("cancel", 0.86), ("refund", 0.62), ("late", 0.44),
                          ("payment", 0.35), ("address", 0.31)])},

    {"question": "I want to change where the food goes",
     "expected": ["address"],
     "ranking": _ranking([("address", 0.66), ("cancel", 0.57), ("late", 0.45),
                          ("refund", 0.28), ("payment", 0.21)])},
]

# Unanswerable questions: no chunk answers them. The ideal retriever
# returns NOTHING for these, so the bot says "I don't know".
UNANSWERABLE = [
    {"question": "Do you deliver alcohol?",
     "expected": [],
     "ranking": _ranking([("address", 0.52), ("cancel", 0.47), ("late", 0.38),
                          ("payment", 0.26), ("refund", 0.24)])},

    {"question": "Who won the IPL final?",
     "expected": [],
     "ranking": _ranking([("late", 0.31), ("cancel", 0.27), ("refund", 0.22),
                          ("address", 0.19), ("payment", 0.15)])},

    # Tricky: sounds related to payments, but no chunk covers tipping.
    {"question": "Can I tip my delivery partner?",
     "expected": [],
     "ranking": _ranking([("payment", 0.63), ("refund", 0.55), ("late", 0.41),
                          ("address", 0.36), ("cancel", 0.30)])},
]

ALL_QUESTIONS = ANSWERABLE + UNANSWERABLE


# ============================================================
# LEVEL 1 - Pick chunks above a threshold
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


def level_1():
    ranking = ANSWERABLE[0]["ranking"]
    check("threshold 0.70", select_by_threshold(ranking, 0.70), ["refund", "payment"])
    check("threshold 0.95", select_by_threshold(ranking, 0.95), [])
    check("threshold 0.00", select_by_threshold(ranking, 0.00),
          ["refund", "payment", "cancel", "late", "address"])
    check("exactly equal passes (>=)", select_by_threshold(ranking, 0.88), ["refund"])


# ============================================================
# LEVEL 2 - Add the Top-K cap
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


def level_2():
    ranking = ANSWERABLE[0]["ranking"]
    check("0.50, K=2", select(ranking, 0.50, 2), ["refund", "payment"])
    check("0.50, K=10", select(ranking, 0.50, 10), ["refund", "payment", "cancel"])
    check("0.95, K=3", select(ranking, 0.95, 3), [])
    check("0.00, K=1", select(ranking, 0.00, 1), ["refund"])


# ============================================================
# LEVEL 3 - Count TP, FP, FN for ONE question
# ============================================================

def confusion(expected_ids, retrieved_ids):
    """
    Return (tp, fp, fn) as three integers.

        tp = in expected AND in retrieved      (good chunk, we got it)
        fp = in retrieved but NOT in expected  (junk we let in)
        fn = in expected but NOT in retrieved  (good chunk we missed)

    Example:
        expected ["payment", "refund"], retrieved ["payment", "cancel"]
        -> tp 1 (payment), fp 1 (cancel), fn 1 (refund) -> (1, 1, 1)

    Hint: convert both to set(), then use & and -, then len().
    """
    # TODO: write this (about 4 lines)
    tp = len(set(expected_ids) & set(retrieved_ids))
    fp = len(set(retrieved_ids) - set(expected_ids))
    fn = len(set(expected_ids) - set(retrieved_ids))
    return (tp, fp, fn)
    # raise NotImplementedError("Level 3: write confusion()")


def level_3():
    check("one of each", confusion(["payment", "refund"], ["payment", "cancel"]), (1, 1, 1))
    check("perfect", confusion(["late"], ["late"]), (1, 0, 0))
    check("got nothing", confusion(["late"], []), (0, 0, 1))
    check("unanswerable, retrieved junk", confusion([], ["payment"]), (0, 1, 0))
    check("unanswerable, retrieved nothing", confusion([], []), (0, 0, 0))


# ============================================================
# LEVEL 4 - Precision, Recall, F1 from the counts
# ============================================================

def precision_recall_f1(tp, fp, fn):
    """
    Return (precision, recall, f1) as three floats between 0 and 1.

        precision = tp / (tp + fp)     how clean is the bag?
        recall    = tp / (tp + fn)     did we get every good one?
        f1        = 2 * p * r / (p + r)

    Any division by zero must return 0.0 instead of crashing.

    Example: tp 3, fp 1, fn 2  ->  (0.75, 0.60, 0.667)
    (This is the 10-chunk example from your notes.)
    """
    # TODO: write this (about 4 lines)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return (precision, recall, f1)


def level_4():
    check("your notes example", precision_recall_f1(3, 1, 2), (0.75, 0.60, 2 * 0.75 * 0.6 / 1.35))
    check("perfect", precision_recall_f1(2, 0, 0), (1.0, 1.0, 1.0))
    check("one of each", precision_recall_f1(1, 1, 1), (0.5, 0.5, 0.5))
    check("retrieved only junk", precision_recall_f1(0, 2, 0), (0.0, 0.0, 0.0))
    check("all zero, no crash", precision_recall_f1(0, 0, 0), (0.0, 0.0, 0.0))


# ============================================================
# LEVEL 5 - Many questions: micro-average
# ============================================================

def evaluate(questions, threshold, top_k):
    total_tp = 0
    total_fp = 0
    total_fn = 0
    unanswerable = 0               # ← ADD 1: how many questions have no answer
    correctly_rejected = 0         # ← ADD 1: how many of those got nothing

    for question in questions:
        retrieved = select(question["ranking"], threshold, top_k)
        tp, fp, fn = confusion(question["expected"], retrieved)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        if question["expected"] == []:          # ← ADD 2: is it unanswerable?
            unanswerable += 1
            if retrieved == []:                 #   did we retrieve nothing?
                correctly_rejected += 1         #   then it was a correct rejection

    precision, recall, f1 = precision_recall_f1(total_tp, total_fp, total_fn)

    rejection_rate = (correctly_rejected / unanswerable   # ← ADD 3: the real formula
                      if unanswerable > 0 else 0.0)

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "rejection_rate": rejection_rate,
    }

def level_5():
    r = evaluate(ANSWERABLE, 0.60, 3)
    check("0.60 precision (6 TP, 2 FP)", r["precision"], 0.75)
    check("0.60 recall    (6 TP, 0 FN)", r["recall"], 1.0)
    check("0.60 f1", r["f1"], 2 * 0.75 * 1.0 / 1.75)
    r = evaluate(ANSWERABLE, 0.70, 3)
    check("0.70 precision", r["precision"], 0.8)
    check("0.70 recall (misses 2 now)", r["recall"], 4 / 6)


# ============================================================
# LEVEL 6 - Unanswerable questions: rejection rate
# ============================================================
#
# Go back and UPGRADE evaluate() from Level 5. Don't write a new function.
#
#   rejection_rate = out of the unanswerable questions (expected == []),
#                    how many did we correctly retrieve NOTHING for?
#
# You need two more counters inside the loop. If there are no
# unanswerable questions at all, return 0.0.
#
# Before coding, trace this on paper: at threshold 0.55, which of the
# 3 unanswerable questions retrieve something? (Look at their top scores.)

def level_6():
    r = evaluate(ALL_QUESTIONS, 0.55, 3)
    check("0.55 rejection (tip question slips through)", r["rejection_rate"], 2 / 3)
    check("0.55 precision (junk from 'tip' counts as FP)", r["precision"], 6 / 13)
    r = evaluate(ALL_QUESTIONS, 0.65, 3)
    check("0.65 rejection", r["rejection_rate"], 1.0)
    r = evaluate(ANSWERABLE, 0.65, 3)
    check("no unanswerable questions -> 0.0", r["rejection_rate"], 0.0)
    check("Level 5 still passes", evaluate(ANSWERABLE, 0.60, 3)["precision"], 0.75)


# ============================================================
# LEVEL 7 - Sweep thresholds and pick the best
# ============================================================

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]


def sweep(questions, thresholds, top_k):
    results = []                                         # empty list for answers
    for t in thresholds:                                 # 0.50, 0.55, 0.60 ...
        result = evaluate(questions, t, top_k)           # score this threshold
        results.append(result)                           # save it
    return results                                       # one dict per threshold

def pick_best(results):
    return max(results, key=lambda r: (r["f1"], r["rejection_rate"]))

def level_7():
    results = sweep(ALL_QUESTIONS, THRESHOLDS, 5)
    check("one result per threshold", len(results), len(THRESHOLDS))
    check("same order as thresholds", [r["threshold"] for r in results], THRESHOLDS)
    best = pick_best(results)
    check("best threshold", best["threshold"], 0.65)
    check("best f1", best["f1"], 2 * (6 / 7) * 1.0 / (6 / 7 + 1.0))

    print("\n  Your sweep:")
    print(f"  {'Thresh':<8}{'Prec':<8}{'Recall':<8}{'F1':<8}{'Reject':<8}")
    for r in results:
        print(f"  {r['threshold']:<8.2f}{r['precision']:<8.0%}{r['recall']:<8.0%}"
              f"{r['f1']:<8.0%}{r['rejection_rate']:<8.0%}")
    print("\n  Question for you: why does F1 drop again above 0.65?")
    print("  Which answerable question is the first to lose its chunk?")


# ============================================================
# LEVEL 8 - Your real data (no code to write here)
# ============================================================
#
# Your evaluate() takes the SAME record format as threshold_sweep.py
# ("question", "expected", "ranking" with "id" and "score").
#
# 1. Put this file next to threshold_sweep.py.
# 2. In threshold_sweep.py, replace the whole body of evaluate_threshold()
#    with these two lines:
#
#        from rag_eval_ladder import evaluate
#        return evaluate(records, threshold, top_k)
#
# 3. Run:  python threshold_sweep.py
#    Its self_check() now tests YOUR code, then it embeds your 12 Gemini
#    questions, prints the table and saves threshold_sweep.png.


# ============================================================
# CHECKER AND RUNNER (no need to read)
# ============================================================

_results = {"pass": 0, "fail": 0}


def _same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 1e-6
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}"
    if isinstance(v, tuple):
        return "(" + ", ".join(_fmt(x) for x in v) + ")"
    return repr(v)


def check(label, got, expected):
    if _same(got, expected):
        _results["pass"] += 1
        print(f"  PASS  {label}")
    else:
        _results["fail"] += 1
        print(f"  FAIL  {label}\n        got      {_fmt(got)}\n        expected {_fmt(expected)}")


LEVELS = {1: level_1, 2: level_2, 3: level_3, 4: level_4,
          5: level_5, 6: level_6, 7: level_7}


def main():
    if len(sys.argv) != 2 or not sys.argv[1].isdigit() or int(sys.argv[1]) not in LEVELS:
        print("Usage: python rag_eval_ladder.py <level 1-7>")
        return

    level = int(sys.argv[1])
    print(f"\nLEVEL {level}\n")
    try:
        LEVELS[level]()
    except NotImplementedError as todo:
        print(f"  TODO  {todo}")
        return

    if _results["fail"] == 0:
        print(f"\nLEVEL {level}: ALL PASSED ({_results['pass']} checks)")
        if level < 7:
            print(f"Next: python rag_eval_ladder.py {level + 1}")
        else:
            print("Next: Level 8 - plug evaluate() into threshold_sweep.py (see bottom of file)")
    else:
        print(f"\nLEVEL {level}: {_results['fail']} failed, {_results['pass']} passed. "
              "Read the FAIL lines, trace on paper, fix, run again.")


if __name__ == "__main__":
    main()
