"""
BM25 from scratch: a step-by-step walkthrough.

Run it:   python 04-bm25-from-scratch/bm25_walkthrough.py

Every step follows the same pattern:
    PROBLEM  - what goes wrong without this step
    IDEA     - the one idea that fixes it
    CODE     - the smallest function that does it
    LOOK FOR - what to check in the printed output

Each step fixes a flaw you can SEE in the previous step's output.
That is the whole story of BM25:

    overlap  ->  + IDF (rare words count more)
             ->  + k1  (repeats help, but with diminishing returns)
             ->  + b   (long docs don't win just by being long)
             =   BM25

Before each run, write your prediction in the PREDICTION comments in main().
"""

import math
import re
from collections import Counter

DOCS = {
    "vpn_password_reset": "To reset the VPN password, open the VPN portal and choose forgot password. A reset link is sent to your work email within five minutes.",
    "new_laptop_faq": "How do I get a new laptop? I raise a request with my manager. How long do I wait? Usually five working days.",
    "leave_request_faq": "How do I apply for leave? I open the HR portal and enter my dates. My manager approves it within two days.",
    "printer_faq": "How do I add a printer? Open settings on my laptop, choose printers and select the floor printer.",
    "email_password_reset": "Forgot your email password? Use the reset button on the sign in page. The new password needs 12 characters.",
    "vpn_slow": "If the VPN is slow, disconnect and connect again. Then check that my home internet works.",
    "account_locked": "After five wrong password attempts the account is locked for 15 minutes. Do not share your password with anyone.",
    "mfa_setup": "Set up MFA on your phone before you connect to the VPN for the first time.",
    "expense_claims": "How do I claim expenses? I submit my receipts within 30 days of the trip.",
    "wifi_guest": "How do I get guest wifi for my visitor? Ask reception for a code. The code changes every week.",
}

QUERY = "how do i reset my vpn password"


# =============================================================================
# STEP 1 - TOKENIZE
# =============================================================================
# PROBLEM  A computer can't compare sentences. "VPN" and "vpn," look different.
# IDEA     Lowercase, then keep only runs of letters/digits. Punctuation is dropped.
# NOTE     No stopword list. Step 6 (IDF) makes generic words cheap automatically,
#          and that is the point of this lab.
def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


# =============================================================================
# STEP 2 - FORWARD INDEX  (doc -> set of words)
# =============================================================================
# PROBLEM  Re-tokenizing every doc for every query is wasted work.
# IDEA     Tokenize each doc ONCE and store its words.
#          A set, because for now we only care WHETHER a word appears,
#          not how many times (that comes back in Step 7).
def build_forward_index(docs: dict[str, str]) -> dict[str, set[str]]:
    """Return {doc_id: set of distinct words in that doc}."""
    return {doc_id: set(tokenize(text)) for doc_id, text in docs.items()}


# STEP 2b - INVERTED INDEX  (word -> set of doc_ids)   [interview topic]
# Same information, flipped around. A real search engine uses this one:
# for the query "vpn" it jumps straight to the 3 docs that contain "vpn"
# instead of scanning all 10 (or all 10 million).
def build_inverted_index(forward: dict[str, set[str]]) -> dict[str, set[str]]:
    """Return {word: set of doc_ids containing that word}."""
    inverted: dict[str, set[str]] = {}
    for doc_id, words in forward.items():
        for word in words:
            inverted.setdefault(word, set()).add(doc_id)
    return inverted


# =============================================================================
# STEP 3 - DOCUMENT FREQUENCY  (df)
# =============================================================================
# PROBLEM  We need to know which words are common and which are rare.
# IDEA     df(word) = how many DOCUMENTS contain the word (not how many times).
#          Because the forward index holds sets, each doc votes at most once.
def doc_freqs(forward: dict[str, set[str]]) -> Counter:
    """Return {word: number of docs that contain it}."""
    return Counter(word for words in forward.values() for word in words)


# =============================================================================
# STEP 4 - ONE SEARCH FUNCTION, ANY WEIGHTS
# =============================================================================
# IDEA     score(doc) = sum of weight[w] for every query word w found in the doc.
#          Change only the weights and you get a different ranker.
#          Overlap and IDF search are the SAME function with different weights.
# RULES    query as a set (a repeated query word counts once)
#          drop docs that score 0
#          sort by (-score, doc_id): highest first, ties broken alphabetically,
#          so the result never depends on dict order.
def weighted_search(query: str, forward: dict[str, set[str]],
                    weights: dict[str, float], k: int = 3) -> list[tuple[str, float]]:
    query_words = set(tokenize(query))
    results = []
    for doc_id, doc_words in forward.items():
        score = sum(weights.get(w, 0.0) for w in query_words & doc_words)
        if score > 0:
            results.append((doc_id, score))
    results.sort(key=lambda pair: (-pair[1], pair[0]))
    return results[:k]


# =============================================================================
# STEP 5 - OVERLAP  (rung 1)
# =============================================================================
# IDEA     Every word is worth 1.0. Score = number of distinct query words in the doc.
# FLAW     "how", "do", "i", "my" are worth as much as "vpn" and "password".
#          Any doc phrased as "How do I..." gets 4 free points.
def overlap_weights(df: Counter) -> dict[str, float]:
    return {word: 1.0 for word in df}


# =============================================================================
# STEP 6 - IDF  (rung 2): rare words count more
# =============================================================================
# PROBLEM  Step 5's flaw: generic words outvote topic words.
# IDEA     Weight each word by how RARE it is across the collection.
#
# Plain IDF:   ln(N / df)
#     - a word in every doc gets ln(1) = 0 (it can never help)
#
# BM25 IDF:    ln( (N - df + 0.5) / (df + 0.5) + 1 )
#     - the +0.5 terms smooth the edges
#     - the +1 INSIDE the ln keeps every weight above zero, even for "the"
def plain_idf(df: Counter, n_docs: int) -> dict[str, float]:
    return {w: math.log(n_docs / d) for w, d in df.items()}


def bm25_idf(df: Counter, n_docs: int) -> dict[str, float]:
    return {w: math.log((n_docs - d + 0.5) / (d + 0.5) + 1) for w, d in df.items()}


# =============================================================================
# STEP 7 - TERM FREQUENCY WITH SATURATION, k1  (rung 3)
# =============================================================================
# PROBLEM  Steps 5-6 ignore repeats. A doc saying "password" 3 times is
#          probably more about passwords than one saying it once.
#          But raw counts are dangerous: 100 x "password" would score 100.
# IDEA     Let repeats help with DIMINISHING RETURNS:
#
#              tf * (k1 + 1)
#              -------------          tf=1 -> 1.0   tf=2 -> 1.43   tf=10 -> 2.17
#                tf + k1              never exceeds k1 + 1 = 2.5  (k1 = 1.5)
#
#          k1 = 0  -> repeats ignored (back to Step 6)
#          k1 big  -> close to raw counts
#
# NEEDS    A Counter per doc instead of a set. Sets throw away the counts.
def build_tf_index(docs: dict[str, str]) -> dict[str, Counter]:
    """Return {doc_id: Counter(word -> times it appears in that doc)}."""
    return {doc_id: Counter(tokenize(text)) for doc_id, text in docs.items()}


# =============================================================================
# STEP 8 - LENGTH NORMALIZATION, b  (rung 4)  ->  full BM25
# =============================================================================
# PROBLEM  Long docs contain more words, so they match more by accident.
# IDEA     Compare each doc's length (dl) with the average (avgdl) and make
#          the k1 term bigger for long docs (it saturates sooner):
#
#              k1 * (1 - b + b * dl / avgdl)
#
#          b = 0  -> length ignored
#          b = 1  -> full normalization
#          a doc of exactly average length is unaffected, whatever b is
#
# FULL BM25, for each query word w found in the doc:
#
#                       tf * (k1 + 1)
#   idf(w) * -----------------------------------
#             tf + k1 * (1 - b + b * dl / avgdl)
def bm25_search(query: str, tf_index: dict[str, Counter], idf: dict[str, float],
                k1: float = 1.5, b: float = 0.75, k: int = 3) -> list[tuple[str, float]]:
    query_words = set(tokenize(query))
    doc_lens = {doc_id: sum(counts.values()) for doc_id, counts in tf_index.items()}
    avgdl = sum(doc_lens.values()) / len(doc_lens)

    results = []
    for doc_id, counts in tf_index.items():
        norm = k1 * (1 - b + b * doc_lens[doc_id] / avgdl)
        score = 0.0
        for w in query_words:
            tf = counts[w]                     # Counter gives 0 for a missing word
            if tf == 0:
                continue
            score += idf[w] * (tf * (k1 + 1)) / (tf + norm)
        if score > 0:
            results.append((doc_id, score))
    results.sort(key=lambda pair: (-pair[1], pair[0]))
    return results[:k]


# =============================================================================
# RUN EVERY STEP
# =============================================================================
def show(title: str, results: list[tuple[str, float]]) -> None:
    print(f"\n--- {title} ---")
    for rank, (doc_id, score) in enumerate(results, start=1):
        print(f"  {rank}. {doc_id:<22} {score:.3f}")


def main() -> None:
    n_docs = len(DOCS)
    forward = build_forward_index(DOCS)
    inverted = build_inverted_index(forward)
    df = doc_freqs(forward)

    print(f"Query: {QUERY!r}")
    print(f"Query words: {sorted(set(tokenize(QUERY)))}")

    # Step 2b / 3: look at the raw numbers before ranking anything
    print("\n--- Step 2b/3: which docs contain each query word (df) ---")
    for w in sorted(set(tokenize(QUERY))):
        print(f"  {w:<9} df={df[w]}  docs={sorted(inverted.get(w, set()))}")

    # PREDICTION (Step 5, overlap): top doc = ____ , vpn_password_reset rank = ____
    show("Step 5: overlap (every word = 1)",
         weighted_search(QUERY, forward, overlap_weights(df), k=6))

    # PREDICTION (Step 6): does vpn_password_reset move to #1?  YES / NO
    show("Step 6a: plain IDF  ln(N/df)",
         weighted_search(QUERY, forward, plain_idf(df, n_docs)))

    # PREDICTION: vpn_password_reset score goes UP / DOWN vs 6a because ____
    show("Step 6b: BM25 IDF  ln((N-df+0.5)/(df+0.5)+1)",
         weighted_search(QUERY, forward, bm25_idf(df, n_docs)))

    # PREDICTION: IDF of "the" (df 9) is above / below plain IDF's value
    plain, bm25 = plain_idf(df, n_docs), bm25_idf(df, n_docs)
    print(f"\n  idf('the'): plain={plain['the']:.3f}  bm25={bm25['the']:.3f}")
    print(f"  idf('vpn'): plain={plain['vpn']:.3f}  bm25={bm25['vpn']:.3f}")

    tf_index = build_tf_index(DOCS)
    idf = bm25_idf(df, n_docs)

    # PREDICTION: with b=0 (no length effect), which doc gains most from repeats?
    show("Step 7: + k1 saturation (k1=1.5, b=0)",
         bm25_search(QUERY, tf_index, idf, k1=1.5, b=0.0))

    # PREDICTION: turning b on helps SHORT / LONG docs
    show("Step 8: full BM25 (k1=1.5, b=0.75)",
         bm25_search(QUERY, tf_index, idf, k1=1.5, b=0.75))

    # Sanity check: k1=0 switches off tf, b then has nothing to scale,
    # so BM25 must equal Step 6b exactly.
    for (id_a, s_a), (id_b, s_b) in zip(bm25_search(QUERY, tf_index, idf, k1=0.0),
                                        weighted_search(QUERY, forward, idf)):
        assert id_a == id_b and math.isclose(s_a, s_b), "k1=0 should reduce BM25 to IDF search"
    print("\nOK: k1=0 reduces BM25 to plain IDF search (Step 6b).")


if __name__ == "__main__":
    main()
