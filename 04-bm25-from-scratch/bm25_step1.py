# =============================================================================
# bm25_step1.py — Step 1 towards BM25: simple keyword-overlap search
# =============================================================================
#
# GOAL OF THIS FILE
#   Given a small set of HR policy documents and a user question (the QUERY),
#   find which documents are most relevant to the question.
#
# HOW (in this step)
#   1. Break every text into lowercase words ("tokens").
#   2. Throw away very common words ("stopwords") like "a", "can", "the".
#   3. Score each document = how many query words it also contains.
#   4. Sort documents by score, highest first.
#
# WHY THIS IS ONLY "STEP 1"
#   Every matching word counts the same (1 point). A common word like
#   "request" (found in 6 of 10 docs) is worth as much as a rare, meaningful
#   word like "sick" (found in 1 doc). BM25 fixes this using "document
#   frequency" (how many docs contain a word) — which we also compute below
#   so you can see the numbers BM25 will use.
# =============================================================================

import math
import re                                   # "regular expressions": pattern matching on text
from collections import Counter
import token             # a dict that counts things for you

from nltk.corpus import stopwords           # NLTK ships a ready-made list of stopwords

# Turn debug printing on/off in one place. Set to False for quiet output.
DEBUG = True


def debug(*args) -> None:
    """Print only when DEBUG is True. Lets you switch all debug output off at once."""
    if DEBUG:
        print("[DEBUG]", *args)


def section(title: str) -> None:
    """Print a visible header so the output is easy to scan."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# -----------------------------------------------------------------------------
# DATA
# -----------------------------------------------------------------------------
# DOCS is a dictionary:  key = document ID (a short name),
#                        value = the document's text.
# In a real RAG system these would be chunks of real policy files.
DOCS = {
    "sick_leave":      "Sick leave: up to 12 days per year with a doctor note after 2 days.",
    "laptop_policy":   "Employees can request a new laptop every 3 years through the IT portal.",
    "wfh_policy":      "Remote work is allowed two days per week with manager approval.",
    "payroll":         "Salaries are credited on the last working day of each month.",
    "travel_policy":   "Book business travel through the portal and submit receipts within 30 days.",
    "annual_leave":    "Employees can request annual leave through the HR portal at least two weeks in advance.",
    "maternity_leave": "Employees can request 26 weeks of paid maternity leave after 80 days of service.",
    "expense_claims":  "Employees can request reimbursement for approved expenses by submitting a claim within 30 days.",
    "resignation":     "Employees must give 60 days notice; a resignation request is approved by the manager.",
    "id_card":         "Lost ID cards can be replaced; employees request a new card from the facilities desk.",
}

# The question the user is asking. We want "sick_leave" to come out on top.
QUERY = "can employees request a sick leave urgently"

# A set of English stopwords from NLTK ("a", "the", "can", "is", ...).
# A set is used because checking "word in set" is very fast.
# NOTE: needs a one-time download:  python -c "import nltk; nltk.download('stopwords')"
stop_words = set(stopwords.words("english"))


# -----------------------------------------------------------------------------
# STEP A: TOKENIZE — turn a sentence into a list of words
# -----------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """Split a string into lowercase words, removing punctuation.

    Example: "Sick leave: up to 12 days." -> ["sick", "leave", "up", "to", "12", "days"]
    """
    # text.lower()      -> make everything lowercase so "Sick" and "sick" match
    # r"\b\w+\b"        -> regex pattern meaning "a whole word":
    #                        \w+ = one or more letters/digits/underscore
    #                        \b  = word boundary (start/end of a word)
    # re.findall(...)   -> return every match as a list of strings
    # Punctuation like ":" and "." is not matched by \w, so it is dropped.
    return re.findall(r"\b\w+\b", text.lower())


# -----------------------------------------------------------------------------
# STEP B: SEARCH — score every document by word overlap with the query
# -----------------------------------------------------------------------------
def search(query: str, docs: dict[str, str], k: int = 10) -> list[tuple[str, int]]:
    """Return the top-k (doc_id, score) pairs ranked by overlap with the query.

    query : the user's question (plain text)
    docs  : {doc_id: document text}  <- must be RAW TEXT, not sets of words
    k     : how many results to return
    """
    # 1) Tokenize the query and turn it into a set (removes duplicate words).
    query_tokens = set(tokenize(query))
    debug("Query tokens (before stopword removal):", sorted(query_tokens))

    # 2) Remove stopwords. This is a "set comprehension":
    #    keep each word ONLY IF it is not in the stopword set.
    query_tokens = {word for word in query_tokens if word not in stop_words}
    debug("Query tokens (after stopword removal): ", sorted(query_tokens))

    # 3) Score every document. This is a "dict comprehension" that builds
    #    {doc_id: score}. For each document:
    #      - tokenize its text and make a set of its words
    #      - "&" = set INTERSECTION = words that appear in BOTH sets
    #      - len(...) = how many shared words = the score
    overlap_scores = {}
    for doc_id, doc in docs.items():
        doc_tokens = set(tokenize(doc))
        shared = query_tokens & doc_tokens
        overlap_scores[doc_id] = len(shared)
        debug(f"{doc_id:<16} shared words = {sorted(shared)} -> score {len(shared)}")

    # 4) Sort by score, highest first.
    #    overlap_scores.items()   -> pairs like ("sick_leave", 2)
    #    key=lambda pair: pair[1] -> sort using the 2nd item of each pair (the score)
    #    reverse=True             -> biggest score first
    ranked = sorted(overlap_scores.items(), key=lambda pair: pair[1], reverse=True)

    # 5) Keep only the top k results. [:k] = "first k items of the list".
    return ranked[:k]


# -----------------------------------------------------------------------------
# STEP C: BUILD INDEX — precompute each document's set of words
# -----------------------------------------------------------------------------
def build_index(docs: dict[str, str]) -> dict[str, set[str]]:
    """Return {doc_id: set of words in that document}.

    Doing this once up front means we don't re-tokenize the same text
    over and over. (search() above doesn't use it yet — BM25 will.)
    """
    return {doc_id: set(tokenize(text)) for doc_id, text in docs.items()}


# -----------------------------------------------------------------------------
# STEP D: DOCUMENT FREQUENCY — in how many documents does each word appear?
# -----------------------------------------------------------------------------
def doc_freq(index: dict[str, set[str]]) -> dict[str, int]:
    """Return {word: number of documents containing that word}.

    Because each document's words are stored as a SET, a word that appears
    twice in one document is still counted only once for that document.
    """
    freq = {}                                    # start with an empty counter
    for doc_tokens in index.values():            # loop over each document's word set
        for token in doc_tokens:                 # loop over each word in that document
            # freq.get(token, 0) -> current count, or 0 if we haven't seen it yet
            freq[token] = freq.get(token, 0) + 1
    return freq


# =============================================================================
# MAIN — run everything and print what's happening
# =============================================================================
# This block runs only when you execute this file directly
# (python bm25_step1.py), not when another file imports it.
if __name__ == "__main__":

    # ---- 1. Show the inputs ------------------------------------------------
    section("1. INPUTS")
    print(f"Number of documents: {len(DOCS)}")
    print(f"Query: {QUERY!r}")

    # ---- 2. Show tokenization on one example --------------------------------
    section("2. TOKENIZATION EXAMPLE")
    example_text = DOCS["sick_leave"]
    print("Original text :", example_text)
    print("Tokens        :", tokenize(example_text))
    print("Query tokens  :", tokenize(QUERY))
    print("Stopwords in query:", [w for w in tokenize(QUERY) if w in stop_words])

    # ---- 3. Build the index -------------------------------------------------
    section("3. INDEX (doc_id -> set of words)")
    index = build_index(DOCS)
    for doc_id, tokens in index.items():
        print(f"{doc_id:<16} ({len(tokens):>2} unique words): {sorted(tokens)}")

    # ---- 4. Document frequency ----------------------------------------------
    section("4. DOCUMENT FREQUENCY (how many docs contain each word)")
    freq = doc_freq(index)
    # Sort so the most common words are shown first — easier to read.
    for word, count in sorted(freq.items(), key=lambda pair: pair[1], reverse=True)[:15]:
        print(f"{word:<12} appears in {count} doc(s)")
    print(f"... ({len(freq)} distinct words in total)")

    # Same result, computed in one line with Counter (just to show the shortcut).
    df = Counter(tok for toks in index.values() for tok in toks)
    debug("doc_freq() and Counter give identical results:", df == freq)

    # Document frequency for just the query words — the key numbers for BM25.
    print("\nDocument frequency of each QUERY word:")
    for word in tokenize(QUERY):
        note = "(stopword, ignored)" if word in stop_words else ""
        print(f"  {word:<10} -> in {df[word]} of {len(DOCS)} docs {note}")

    # ---- 5. Search ----------------------------------------------------------
    section("5. SEARCH (overlap scoring)")
    # IMPORTANT: pass DOCS (raw text), not build_index(DOCS) (sets of words).
    results = search(QUERY, DOCS, k=10)

    section("6. RESULTS (highest score first)")
    for rank, (doc_id, score) in enumerate(results, start=1):
        print(f"{rank:>2}. {doc_id:<16} score = {score}")

    # ---- 7. What to notice --------------------------------------------------
    section("7. WHAT TO NOTICE")
    print("Every shared word counts as 1 point, no matter how common it is.")
    print("'request' and 'employees' are in 6 docs each, so they say little;")
    print("'sick' is in only 1 doc, so it is the most telling word in the query.")
    print("BM25 (next step) weights rare words higher using document frequency.")

# print(len(DOCS))
def idf_draft(df: dict[str, int], n_docs: int) -> dict[str, float]:
    """Return {word: idf score} for each word in df.

    df      : {word: number of documents containing that word}
    n_docs  : total number of documents
    """
    idf = {}
    # print(df.shape)
    for word, doc_count in df.items():
        # IDF = log(total docs / docs containing this word)
        # idf[word] = n_docs / doc_count
        # print(word, (len(DOCS)/doc_count))
            # return idf
        return {word: n_docs / count for word, count in df.items()} 

weights = idf_draft(freq, n_docs=len(DOCS))
print(weights,"This is the weights")
assert weights["sick"] == 10
assert round(weights["leave"], 2) == 3.33
assert round(weights["employees"], 2) == 1.67
print({w: round(weights.get(w, 0.0), 2) for w in tokenize(QUERY)})

def weighted_search(query: str, index: dict[str, set[str]],
                    weights: dict[str, float], k: int = 3) -> list[tuple[str, float]]:
    
    # 1. tokenize the query ONCE, as a set. NO stop-word filter: IDF replaces it
    # 2. for each doc_id, doc_tokens in index: score = sum of weights[w] for w in (query ∩ doc_tokens)
    # 3. drop docs with score 0
    # 4. sort by (-score, doc_id)  → hint: key=lambda pair: (-pair[1], pair[0])
    # 5. return the top k as (doc_id, score) tuples

    tokens = set(tokenize(query))
    scores = []
    for doc_id, doc_tokens in index.items():
        print(doc_id, doc_tokens)
        score = sum(weights.get(w, 0) for w in tokens & doc_tokens)
        if score > 0:
            scores.append((doc_id, score))
    scores.sort(key=lambda pair: (-pair[1], pair[0]))
    return scores[:k]

# weighted_results = weighted_search(QUERY, index, weights, k=10)
# print("\nWeighted search results (BM25 step 1):")
# for rank, (doc_id, score) in enumerate(weighted_results, start=1):
#     print(f"{rank:>2}. {doc_id:<16} score = {score:.2f}")

results = weighted_search(QUERY, index, weights, k=3)
assert all(score > 0 for _, score in results)
assert results[0][0] == "sick_leave"

# a tie must not depend on dict order
rev = dict(reversed(list(DOCS.items())))
rev_index = build_index(rev)
assert weighted_search(QUERY, rev_index, idf_draft(doc_freq(rev_index), 10), k=3) == results

for doc_id, score in results:
    print(f"{doc_id:<16} {score:.2f}")


import math

def bm25_idf(df: dict[str, int], n_docs: int) -> dict[str, float]:
    """BM25 IDF: ln((N - df + 0.5) / (df + 0.5) + 1) for every token."""

    return {word: math.log((n_docs - count + 0.5) / (count + 0.5) + 1) for word, count in df.items()}

# assert round(bm25_idf(freq, len(DOCS))["sick"], 2) == 2.30

idf = bm25_idf(freq, n_docs=len(DOCS))
assert round(idf["sick"], 2) == 1.99
assert round(idf["employees"], 2) == 0.53

results = weighted_search(QUERY, index, idf, k=5)
for doc_id, score in results:
    print(f"{doc_id:<16} {score:.2f}")