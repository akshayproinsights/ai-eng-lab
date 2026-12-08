from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# question = "How do I resolve error code INT-402?"

# response = client.models.generate_content(
#     model=os.environ["GEMINI_MODEL"],
#     contents=question
# )

# print(response.text)

context = """
INT-401: Regenerate API credentials.

INT-402: Restart the integration service
and reprocess the failed transaction.

INT-403: Verify user access permissions.
"""

question = "What do we do with 402"

prompt = f"""
Answer the question using only the context below.

If the answer is not available in the context,
say that you do not have enough information.

Context:
{context}

Question:
{question}
"""

response = client.models.generate_content(
    model=os.environ["GEMINI_MODEL"],
    contents=prompt
)

# print(response.text)

import re

document = """
INT-401: Authentication failure
Resolution: Regenerate API credentials.
Limitation: Administrator access is required.

INT-402: Integration failure
Resolution: Restart the integration service.
Prerequisite: Create a backup.

INT-403: Permission failure
Resolution: Verify user access permissions.
"""

chunks = re.split(r"(?m)(?=^INT-\d+:)", document)

chunks = [
    chunk.strip()
    for chunk in chunks
    if chunk.strip()
]

for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:")
    print(chunk)
    print()

prompt = f"""
Split the following document into meaningful chunks.

Rules:
- Each chunk should represent one coherent topic.
- Preserve the original wording and order.
- Do not summarize or rewrite.
- Do not omit any information.
- Separate chunks using the delimiter <CHUNK>.

Document:
{document}
"""

response = client.models.generate_content(
    model=os.environ["GEMINI_MODEL"],
    contents=prompt
)

chunks = [
    chunk.strip()
    for chunk in response.text.split("<CHUNK>")
    if chunk.strip()
]

for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:")
    print(chunk)
    print()
