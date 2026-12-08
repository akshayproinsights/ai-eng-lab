# PREDICTION after switching ln(N/df) -> BM25 IDF:
# vpn_password_reset score goes UP / DOWN from 4.02 because ____
# top-3 order changes?  YES / NO
# IDF of "the" (df 9) is above / below the old 0.105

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


def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def build_index(docs: dict[str, str]) -> dict[str, set[str]]:
    """Forward index: {doc_id: set of distinct words in that doc}."""
    return {doc_id: set(tokenize(text)) for doc_id, text in docs.items()}


def doc_freqs(index: dict[str, set[str]]) -> Counter:
    """{word: number of DOCUMENTS that contain it}."""
    return Counter(word for words in index.values() for word in words)


def bm25_idf(df: Counter, n_docs: int) -> dict[str, float]:
    """{word: ln((N - df + 0.5) / (df + 0.5) + 1)}. The +1 keeps every weight > 0."""
    return {w: math.log((n_docs - d + 0.5) / (d + 0.5) + 1) for w, d in df.items()}


def weighted_search(query: str, index: dict[str, set[str]],
                    weights: dict[str, float], k: int = 10) -> list[tuple[str, float]]:
    """Score = sum of weights of distinct query words found in the doc.

    Zero scores are dropped; ties are broken by doc_id.
    """
    query_words = set(tokenize(query))
    # print(f"Query words: {query_words}")
    scores = []
    for doc_id, doc_words in index.items():
        score = sum(weights.get(w, 0.0) for w in query_words & doc_words)
        if score > 0:
            scores.append((doc_id, score))
            # print(f"Doc: {doc_id}, Words: {doc_words}, Score: {score}")
            # print("**"*100)
    scores.sort(key=lambda pair: (-pair[1], pair[0]))
    return scores[:k]


def main() -> None:
    index = build_index(DOCS)
    print(f"Index: {index}")
    print("**"*100)
    df = doc_freqs(index)
    # print(f"Document frequencies: {df}")
    # print("**"*100)
    overlap = weighted_search(QUERY, index, {w: 1.0 for w in df}, k=10)
    print(f"Overlap:  {overlap}")
    print("**"*100)
    idf = bm25_idf(df, len(DOCS))
    print(f"BM25 IDF: {weighted_search(QUERY, index, idf)}")
    print(f"idf('the') = {idf['the']:.3f}")
        # --- asserts ---
    ov = weighted_search(QUERY, index, {w: 1.0 for w in df}, k=10)
    assert [d for d, _ in ov[:5]] == ["expense_claims", "leave_request_faq", "new_laptop_faq",
                                      "printer_faq", "wifi_guest"] and ov[5] == ("vpn_password_reset", 3.0)
    top = weighted_search(QUERY, index, idf,k=3)
    assert [(d, round(s, 2)) for d, s in top] == [("vpn_password_reset", 3.77),
                                                  ("email_password_reset", 2.63), ("expense_claims", 2.44)]
    rev = build_index(dict(reversed(DOCS.items())))
    assert weighted_search(QUERY, rev, idf,k=3) == top                      # tie-break holds
    assert weighted_search(QUERY + " urgently", index, idf,k=3) == top      # unknown word is harmless
    rp = weighted_search("reset password", index, idf, k=10)
    assert [d for d, _ in rp] == ["email_password_reset", "vpn_password_reset", "account_locked"]
    assert all(isinstance(d, str) and s > 0 for d, s in rp) and len(top) <= 3
    print("All 6 asserts pass")

if __name__ == "__main__":
    main()
