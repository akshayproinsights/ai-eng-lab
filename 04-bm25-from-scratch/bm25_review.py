from collections import Counter
import math
from bm25_tf import DOCS, QUERY, tokenize


def rank(query, docs, k1=1.5, b=0.75):
    counts = {d: Counter(tokenize(t)) for d, t in docs.items()}
    print("this is count", counts)
    lengths = {d: sum(c.values()) for d, c in counts.items()}
    print(f"Document lengths: {lengths}")
    avg_len = sum(lengths.values()) / len(lengths)
    print(f"Average length: {avg_len:.2f}")
    
    df = Counter()
    for c in counts.values():
        # print(c)
        df.update(set(c))
        # print(df)

    results = []
    for d, c in counts.items():
        score = 0.0
        for word in set(tokenize(query)):
            tf = c.get(word, 0)
            if tf == 0:
                continue
            idf = math.log((len(docs) - df[word] + 0.5) / (df[word] + 0.5) + 1)
            ratio = lengths[d] / avg_len
            credit = tf * (k1 + 1) / (tf + k1 * (1 - b + b * ratio))
            score += idf * credit
        results.append((d, score))

    return sorted(results, key=lambda r: (-r[1], r[0]))


for doc_id, score in rank(QUERY, DOCS)[:5]:
    print(QUERY)
    print(DOCS)
    print(f"{score:6.2f}  {doc_id}")