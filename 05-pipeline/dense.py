"""Embed chunks and questions with Gemini. Every vector is saved, so no text is sent twice."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

MODEL = "gemini-embedding-001"
DIMENSIONS = 768
BATCH_SIZE = 20
CACHE_FILE = Path(__file__).parent / "cache" / "vectors.jsonl"


def cache_key(text, task_type):
    return hashlib.sha256(f"{MODEL}|{DIMENSIONS}|{task_type}|{text}".encode()).hexdigest()


def read_cache():
    cache = {}
    if CACHE_FILE.exists():
        with open(CACHE_FILE, encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cache[row["key"]] = row["vector"]
    return cache


def call_gemini(client, texts, task_type):
    from google.genai import errors, types

    config = types.EmbedContentConfig(output_dimensionality=DIMENSIONS, task_type=task_type)
    for attempt in range(6):
        try:
            response = client.models.embed_content(model=MODEL, contents=texts, config=config)
            assert response.embeddings, "Gemini returned no vectors"
            return [e.values for e in response.embeddings]
        except errors.APIError as error:
            if error.code == 429 and "PerDay" in str(error):
                raise SystemExit("Daily Gemini limit reached. Saved vectors are safe. "
                                 "Run again after the reset (13:30 IST).")
            if error.code not in (429, 500, 503) or attempt == 5:
                raise
            print(f"  Gemini said {error.code}, waiting 30 s")
            time.sleep(30)
    raise RuntimeError("Gemini gave no answer after 6 tries")


def embed_all(texts, task_type, client=None):
    """Return one unit-length vector per text. Only new or changed text reaches the API."""
    cache = read_cache()
    keys = [cache_key(t, task_type) for t in texts]
    todo = list({k: t for k, t in zip(keys, texts) if k not in cache}.items())
    print(f"{task_type}: {len(texts) - len(todo)} from cache, {len(todo)} to embed")
    if todo and client is None:
        from dotenv import load_dotenv
        from google import genai
        load_dotenv()
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    CACHE_FILE.parent.mkdir(exist_ok=True)
    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo[start:start + BATCH_SIZE]
        vectors = call_gemini(client, [t for _, t in batch], task_type)
        assert len(vectors) == len(batch), "one vector per text expected"
        with open(CACHE_FILE, "a", encoding="utf-8") as file:
            for (key, _), vector in zip(batch, vectors):
                cache[key] = vector
                file.write(json.dumps({"key": key, "vector": vector}) + "\n")
        print(f"  saved {start + len(batch)}/{len(todo)}")

    matrix = np.array([cache[k] for k in keys], dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def dense_rank(query_vector, chunk_matrix, chunk_ids, k=50):
    """All vectors have length 1, so the dot product is the cosine."""
    scores = chunk_matrix @ query_vector
    order = sorted(range(len(chunk_ids)), key=lambda i: (-scores[i], chunk_ids[i]))
    return [chunk_ids[i] for i in order[:k]]
