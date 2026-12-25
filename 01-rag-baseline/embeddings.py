import math, os
import re
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

def embed(text, task_type):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=768,
                                        task_type=task_type),
    )
    assert response.embeddings, "No embeddings returned"
    return response.embeddings[0].values

def normalize_vector(vector):
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        return vector
    return [x / norm for x in vector]

chunks = [
    "Regenerate expired authentication credentials.",
    "Check the network connectivity.",
    "Verify user access permissions.",
    "Restart the integration service.",
    "Download invoices from the billing portal.",
    "INT-402: Integration failure. Restart the integration service. "
    "Create a backup before restarting. Reprocess the failed transaction.",
]

def build_knowledge_base(chunks):
    knowledge_base = []
    for i, chunk in enumerate(chunks):
        embedding = embed(chunk, "RETRIEVAL_DOCUMENT")
        normalized_embedding = normalize_vector(embedding)
        knowledge_base.append({
            "id": i + 1,
            "text": chunk,
            "embedding": normalized_embedding
        })
    return knowledge_base


kb = build_knowledge_base(chunks)
assert len(kb) == 6
assert kb[5]["id"] == 6 and kb[5]["text"].startswith("INT-402")
assert all(abs(math.sqrt(sum(x * x for x in row["embedding"])) - 1.0) < 1e-6 for row in kb)
# print("step 2 ok")

def dot_product(vec1, vec2):
    if len(vec1) != len(vec2):
        raise ValueError(f"length mismatch: {len(vec1)} vs {len(vec2)}")
    return sum(x * y for x, y in zip(vec1, vec2))

def cosine(vec1, vec2):
    dot = dot_product(vec1, vec2)
    norm1 = math.sqrt(dot_product(vec1, vec1))
    norm2 = math.sqrt(dot_product(vec2, vec2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)

import math
assert math.isclose(cosine([3, 4], [6, 8]), 1.0)
assert math.isclose(cosine([1, 0], [0, 1]), 0.0)
assert math.isclose(dot_product([3, 4], [6, 8]), 50)
try:
    cosine([1, 2], [1, 2, 3]); assert False, "should raise"
except ValueError:
    pass

row = kb[0]["embedding"]                       # already normalised
assert math.isclose(dot_product(row, row), cosine(row, row))   # normalised → dot == cosine
# print("step 3 ok")

text = "Restart the integration service."
as_doc = normalize_vector(embed(text, "RETRIEVAL_DOCUMENT"))
as_query = normalize_vector(embed(text, "RETRIEVAL_QUERY"))
print(round(dot_product(as_doc, as_query), 4))
# print(kb)

def retrieve(query_vec, kb, threshold = 0.7, top_k = 3):
    results = []
    for row in kb:
        score = cosine(query_vec, row["embedding"])
        if score >= threshold:
            results.append({"id": row["id"], "text": row["text"], "score": score})
    results.sort(key=lambda r: (-r["score"], r["id"]))   # equal scores -> lower id first
    # print(f"retrieve: threshold={threshold} top_k={top_k} results={results}")
    return results[:top_k]

def is_correct(retrieved_ids, expected):
    if expected is None:
        return not retrieved_ids
    return expected in retrieved_ids

fake = [{"id": 1, "text": "a", "embedding": [1, 0]},
        {"id": 2, "text": "b", "embedding": [0, 1]},
        {"id": 3, "text": "c", "embedding": [1, 1]}]
ids = lambda rs: [r["id"] for r in rs]
assert ids(retrieve([1, 0], fake)) == [1, 3]
assert retrieve([0, -1], fake) == []
assert ids(retrieve([1, 0], fake, threshold=0.0, top_k=2)) == [1, 3]
assert ids(retrieve([1, 1], fake, threshold=0.5)) == [3, 1, 2]
assert ids(retrieve([1, 1], list(reversed(fake)), threshold=0.5)) == [3, 1, 2]   # tie-break
assert is_correct([], None) is True
assert is_correct([5], None) is False
assert is_correct([4, 6], 4) is True
assert is_correct([], 4) is False
# print("step 4 ok")

test_questions = [
    ("My password is no longer valid.", 1),
    ("How do I renew my credentials?", 1),
    ("My internet is not working.", 2),
    ("I don't have access permissions.", 3),
    ("My integration service has stopped working.", 4),
    ("Where can I get my monthly bill?", 5),
    ("How do I cook pizza?", None),
    ("Who won the cricket match?", None),
    ("How do I resolve INT-999?", None),
]

correct = 0
for question, expected_id in test_questions:
    query_embedding = normalize_vector(embed(question, "RETRIEVAL_QUERY"))
    retrieved_ids = ids(retrieve(query_embedding, kb))                 # real decision: threshold 0.70
    best = retrieve(query_embedding, kb, threshold=-1.0, top_k=2) # diagnostic: nearest chunk, no threshold
    ok = is_correct(retrieved_ids, expected_id)
    correct += ok
    print(f"{'✅' if ok else '❌'} {question} | best {best[0]['id']} @ {best[0]['score']:.3f}"
          f" | retrieved {retrieved_ids} | expected {expected_id}")
print(f"correct: {correct}/{len(test_questions)}")
