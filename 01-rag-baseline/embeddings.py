from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

# response = client.models.embed_content(
#     model="gemini-embedding-001",
#     contents="My password has expired."
# )

# embedding = response.embeddings[0].values

# print(embedding[:10])
# print(type(embedding))
# print(len(embedding))

from google.genai import types

# response = client.models.embed_content(
#     model="gemini-embedding-001",
#     contents="My password has expired.",
#     config=types.EmbedContentConfig(
#         output_dimensionality=768
#     )
# )

# embedding = response.embeddings[0].values

# print(len(embedding))

def get_embedding(text, task_type):

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            output_dimensionality=768,
            task_type=task_type
        )
    )

    return response.embeddings[0].values

chunks = [
    "Regenerate expired authentication credentials.",
    "Check the network connectivity.",
    "Verify user access permissions.",
    "Restart the integration service.",
    "Download invoices from the billing portal.",
    "INT-402: Integration failure. Restart the integration service. Create a backup before restarting. Reprocess the failed transaction."
]

knowledge_base = []

for i, chunk in enumerate(chunks):

    embedding = get_embedding(
        chunk,
        "RETRIEVAL_DOCUMENT"
    )

    knowledge_base.append({
        "id": i + 1,
        "text": chunk,
        "embedding": embedding
    })

print(len(knowledge_base))
# print(knowledge_base[0]["text"])
# print(knowledge_base[0]["embedding"][:5])
# print(knowledge_base)

test_questions = [
    ("My password is no longer valid.", 1),
    ("How do I renew my credentials?", 1),
    ("My internet is not working.", 2),
    ("I don't have access permissions.", 3),
    ("My integration service has stopped working.", 4),
    ("Where can I get my monthly bill?", 5),
    ("How do I cook pizza?", None),
    ("Who won the cricket match?", None),
    ("How do I resolve INT-999?", None)
]

for question, expected_id in test_questions:
    query_embedding = get_embedding(
        question,
        "RETRIEVAL_QUERY"
    )

print(len(query_embedding))

import math

def cosine_similarity(a, b):

    if len(a) != len(b):
        raise ValueError("Dimensions must match")

    dot_product = sum(x * y for x, y in zip(a, b))

    magnitude_a = math.sqrt(sum(x ** 2 for x in a))
    magnitude_b = math.sqrt(sum(y ** 2 for y in b))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Zero vector is not supported")

    return dot_product / (magnitude_a * magnitude_b)

results = []

for chunk in knowledge_base:

    score = cosine_similarity(
        query_embedding,
        chunk["embedding"]
    )

    results.append({
        "id": chunk["id"],
        "text": chunk["text"],
        "score": score
    })

results.sort(
    key=lambda x: x["score"],
    reverse=True
)

for result in results:
    print(
        result["id"],
        round(result["score"], 4),
        result["text"]
    )

threshold = 0.70
top_k = 3

retrieved_chunks = [
    result
    for result in results
    if result["score"] >= threshold
][:top_k]

if not retrieved_chunks:
    print("No relevant information found.")
else:
    for chunk in retrieved_chunks:
        print(chunk)

        evaluation_results = []

for question, expected_id in test_questions:

    query_embedding = get_embedding(
        question,
        "RETRIEVAL_QUERY"
    )

    results = []

    for chunk in knowledge_base:

        score = cosine_similarity(
            query_embedding,
            chunk["embedding"]
        )

        results.append({
            "id": chunk["id"],
            "score": score,
            "text": chunk["text"]
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    best = results[0]

    evaluation_results.append({
        "question": question,
        "expected": expected_id,
        "retrieved": best["id"],
        "score": best["score"]
    })


for result in evaluation_results:

    print("Question:", result["question"])
    print("Expected:", result["expected"])
    print("Retrieved:", result["retrieved"])
    print("Score:", round(result["score"], 4))
    print("-" * 50)


threshold = 0.70
top_k = 3

retrieved_chunks = [
    result
    for result in results
    if result["score"] >= threshold
][:top_k]

if not retrieved_chunks:

    print("No relevant information found.")

else:

    context = "\n\n".join(
        f"Chunk {chunk['id']}: {chunk['text']}"
        for chunk in retrieved_chunks
    )

    prompt = f"""
    You are a customer support assistant.

    Answer using only the provided context.
    Do not invent information.
    If the context is insufficient, say so.
    Mention the source chunk IDs.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = client.models.generate_content(
        model=os.environ["GEMINI_MODEL"],
        contents=prompt
    )

    print("\nRetrieved context:")
    print(context)

    print("\nFinal answer:")
    print(response.text)
