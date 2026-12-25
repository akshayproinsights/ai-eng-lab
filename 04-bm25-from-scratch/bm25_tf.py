# PREDICTION after switching ln(N/df) -> BM25 IDF:
# vpn_password_reset score goes UP / DOWN from 4.02 because ____
# top-3 order changes?  YES / NO
# IDF of "the" (df 9) is above / below the old 0.105

import math                      # for math.log (natural log, "ln")
import re                        # regular expressions, used to split text into words
from collections import Counter  # a dict that counts things for us

# ------------------------------------------------------------------
# Our tiny "knowledge base": 10 help-desk documents.
# Key = document id, value = the document text.
# ------------------------------------------------------------------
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

# The question a user types into the search box.
QUERY = "how do i reset my vpn password"


def tokenize(text):
    # Turn a sentence into a list of lowercase words.
    # Example: "Reset the VPN!" -> ["reset", "the", "vpn"]
    # \w+ means "one or more letters/digits", so punctuation is dropped.
    return re.findall(r"\w+", text.lower())


def build_index(docs):
    # For every document, store the SET of different words it contains.
    # A set ignores repeats: "password ... password" is kept only once.
    # Result looks like: {"vpn_slow": {"if", "the", "vpn", ...}, ...}
    index = {}
    for doc_id, text in docs.items():
        index[doc_id] = set(tokenize(text))
        # print(doc_id, "->", index[doc_id])
    return index


def doc_freqs(index):
    # Document frequency (df) = in how many DOCUMENTS does a word appear?
    # "the" is in 9 of the 10 docs -> df = 9 (very common, tells us little)
    # "vpn" is in 3 docs           -> df = 3 (rarer, tells us more)
    df = Counter()
    for words in index.values():
        df.update(words)  # adds 1 for every word found in this doc
    return df


def bm25_idf(df, n_docs):
    # IDF = "inverse document frequency".
    # Idea: RARE words get a BIG weight, COMMON words get a SMALL weight.
    #
    # BM25 formula:  ln( (N - df + 0.5) / (df + 0.5) + 1 )
    #   N  = total number of documents (10 here)
    #   df = number of documents that contain the word
    # The "+ 1" keeps every weight above 0, so a very common word
    # can never pull a score down.
    idf = {}
    for word, d in df.items():
        idf[word] = math.log((n_docs - d + 0.5) / (d + 0.5) + 1)
        # print(f"{word:12} df={d}  idf={idf[word]:.3f}")
    return idf


def weighted_search(query, index, weights, k=10):
    # Give every document a score for the query and return the top k.
    # Score of a doc = sum of the weights of the query words it contains.
    query_words = set(tokenize(query))
    # print("Query words:", query_words)

    results = []
    for doc_id, doc_words in index.items():
        matched = query_words & doc_words  # "&" = words that are in BOTH sets
        score = sum(weights.get(w, 0) for w in matched)  # unknown word counts as 0
        # print(f"{doc_id:22} matched={matched}  score={score:.2f}")
        if score > 0:  # skip docs that share no words with the query
            results.append((doc_id, score))

    # Sort: highest score first. If two scores are equal, sort by doc_id (A-Z)
    # so the order is always the same.
    results.sort(key=lambda pair: (-pair[1], pair[0]))
    return results[:k]  # keep only the top k


# ------------------------------------------------------------------
# Part 2: TF (term frequency) - how many TIMES a word appears in a doc
# ------------------------------------------------------------------

def build_counts(docs):
    # Like build_index, but KEEPS the repeats.
    # For every document, count how many times each word appears.
    # Result looks like: {"vpn_password_reset": {"reset": 2, "vpn": 2, "password": 2, ...}, ...}
    counts = {}
    for doc_id, text in docs.items():
        counts[doc_id] = Counter(tokenize(text))
        # print(doc_id, "->", counts[doc_id])
    return counts


def counts_len(counts):
    # Number of words in each document: {doc_id: length}.
    # Adding up all the word counts of a doc gives its total length.
    return {doc_id: sum(doc_counts.values()) for doc_id, doc_counts in counts.items()}


def tf_credit(tf, k1=1.5):
    # tf = how many times the word appears in this document.
    # More repeats should help, but each extra repeat helps LESS ("saturation"):
    #   tf=1 -> 1.00   tf=2 -> 1.43   tf=3 -> 1.67   tf=100 -> 2.46
    # It can never go above k1 + 1 (= 2.5), so repeating a word 100 times
    # doesn't make a doc win.
    #
    # Formula:  (tf * (k1 + 1)) / (tf + k1)
    #   k1 = how quickly it saturates.
    #        k1 = 0 -> every match is worth exactly 1 (same as IDF-only search)
    #        bigger k1 -> repeats count for more
    if tf == 0:
        return 0.0  # word not in doc -> no credit (also avoids 0/0 when k1 = 0)
    return (tf * (k1 + 1)) / (tf + k1)


def tf_search(query, counts, weights, k1=1.5, k=10):
    # Score of a doc = sum over query words of (IDF weight * TF credit).
    # Now a word that appears twice in a doc counts more than a word that appears once.
    query_words = set(tokenize(query))

    results = []
    for doc_id, doc_counts in counts.items():
        score = 0.0
        for word in query_words:
            tf = doc_counts.get(word, 0)  # 0 if the word is not in this doc
            score += weights.get(word, 0) * tf_credit(tf, k1)
            # if tf > 0:
            #     print(f"{doc_id:22} {word:10} tf={tf}  credit={tf_credit(tf, k1):.2f}")
        if score > 0:
            results.append((doc_id, score))

    results.sort(key=lambda pair: (-pair[1], pair[0]))  # same sort as before
    return results[:k]


# ------------------------------------------------------------------
# Part 3: length normalisation (the "b" in BM25)
# ------------------------------------------------------------------

def bm25_credit(tf, doc_len, avg_doc_len, k1=1.5, b=0.75):
    # Same idea as tf_credit, but also looks at how LONG the document is.
    # Why: a long doc contains lots of words just because it is long, so a
    # match there means less than the same match in a short doc.
    #
    # Formula:  (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))
    #   doc_len     = number of words in this document
    #   avg_doc_len = average number of words per document
    #   b           = how much length matters (0 = not at all, 1 = fully)
    #
    # Example: tf = 2, average doc = 19.2 words (tf_credit alone gives 1.43)
    #   short doc (15 words) -> 1.54   shorter than average: credit goes UP
    #   long doc  (25 words) -> 1.30   longer than average: credit goes DOWN
    # With b = 0 the length part becomes 1, so this is exactly tf_credit.
    if tf == 0:
        return 0.0
    length_ratio = doc_len / avg_doc_len  # 1.0 = exactly average length
    denom = tf + k1 * (1 - b + b * length_ratio)
    return (tf * (k1 + 1)) / denom


def bm25_search(query, counts, weights, k1=1.5, b=0.75, k=10):
    # Full BM25: score of a doc = sum over query words of (IDF weight * bm25_credit).
    query_words = set(tokenize(query))
    lengths = counts_len(counts)  # {doc_id: number of words}
    avg_doc_len = sum(lengths.values()) / len(lengths)
    # print(f"avg_doc_len = {avg_doc_len:.1f}")

    results = []
    for doc_id, doc_counts in counts.items():
        score = 0.0
        for word in query_words:
            tf = doc_counts.get(word, 0)
            score += weights.get(word, 0) * bm25_credit(tf, lengths[doc_id], avg_doc_len, k1, b)
        # print(f"{doc_id:22} len={lengths[doc_id]}  score={score:.2f}")
        if score > 0:
            results.append((doc_id, score))

    results.sort(key=lambda pair: (-pair[1], pair[0]))
    return results[:k]


def print_results(title, results):
    # Print one ranking: score first, then the doc id.
    print(f"\n{title}")
    for doc_id, score in results:
        print(f"  {score:.2f}  {doc_id}")


def main():
    # Step 1: build the index (doc -> set of words)
    index = build_index(DOCS)
    # print("Index:", index)

    # Step 2: count how many docs each word appears in
    df = doc_freqs(index)
    # print("Document frequencies:", df)

    # Step 3: simple word OVERLAP - every word is worth 1 point
    equal_weights = {word: 1.0 for word in df}
    print_results("Overlap (every word = 1 point):",
                  weighted_search(QUERY, index, equal_weights))

    # Step 4: BM25 IDF - rare words are worth more than common words
    idf = bm25_idf(df, len(DOCS))
    print_results("BM25 IDF (rare words worth more):",
                  weighted_search(QUERY, index, idf))
    print(f"\nidf('the') = {idf['the']:.3f}")

    # Step 5: add TF - a word repeated in a doc earns more (with diminishing returns)
    counts = build_counts(DOCS)
    # print("Counts:", counts)
    print_results("IDF x TF (repeats count, k1=1.5):",
                  tf_search(QUERY, counts, idf, k1=1.5))
    # Check: with k1 = 0 every match is worth exactly 1, so this gives the
    # same scores as Step 4. Uncomment to compare:
    # print_results("k1=0 (should match Step 4):", tf_search(QUERY, counts, idf, k1=0))

    # Step 6: full BM25 - also lowers credit in long docs, raises it in short ones
    print_results("Full BM25 (TF + length, k1=1.5, b=0.75):",
                  bm25_search(QUERY, counts, idf))
    # Check: with b = 0 length is ignored, so this gives the same scores
    # as Step 5. Uncomment to compare:
    # print_results("b=0 (should match Step 5):", bm25_search(QUERY, counts, idf, b=0))

    assert round(bm25_credit(2, 15, 19.2), 2) == 1.54
    assert round(bm25_credit(2, 25, 19.2), 2) == 1.30
    assert bm25_credit(0, 25, 19.2) == 0.0

    no_b = [(d, round(s, 6)) for d, s in bm25_search(QUERY, counts, idf, b=0)]
    k1_only = [(d, round(s, 6)) for d, s in tf_search(QUERY, counts, idf)]
    assert no_b == k1_only                 # b = 0 must equal the k1 version

    full = bm25_search(QUERY, counts, idf)
    assert round(full[0][1], 2) == 4.91
    for doc_id, score in full:
        print(f"  {score:.2f}  {doc_id}")


if __name__ == "__main__":
    main()

