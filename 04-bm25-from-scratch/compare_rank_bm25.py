from rank_bm25 import BM25Okapi

from bm25_tf import (DOCS, QUERY, bm25_idf, bm25_search, build_counts,
                     build_index, doc_freqs, tokenize)

# My version
my_idf = bm25_idf(doc_freqs(build_index(DOCS)), len(DOCS))
mine = dict(bm25_search(QUERY, build_counts(DOCS), my_idf))

# Library version, same tokenizer, same k1 and b
lib = BM25Okapi([tokenize(text) for text in DOCS.values()], k1=1.5, b=0.75)

# with this fixed IDF, the library version should match mine
lib.idf = my_idf
fixed = dict(zip(DOCS, lib.get_scores(tokenize(QUERY))))
for doc_id in DOCS:
    assert abs(mine[doc_id] - fixed[doc_id]) < 1e-6, doc_id
print("\nSame IDF -> all 10 scores match")

theirs = dict(zip(DOCS, lib.get_scores(tokenize(QUERY))))

print("Scores             mine   library")
for doc_id in sorted(DOCS, key=lambda d: -theirs[d]):
    print(f"{doc_id:22} {mine[doc_id]:.2f}   {theirs[doc_id]:.2f}")

print("\nIDF        mine   library")
for word in tokenize(QUERY):
    print(f"{word:10} {my_idf[word]:.2f}   {lib.idf[word]:.2f}")
