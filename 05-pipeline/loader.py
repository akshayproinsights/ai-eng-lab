"""Load the simple corpus and cut it into chunks. The text stays local, never in git."""
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

SOURCES = Path.home() / "sources"


@dataclass
class Document:
    doc_id: str
    title: str
    body: str
    content_hash: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str


def read_document(path, doc_id):
    raw = path.read_text(encoding="utf-8")
    meta, body = {}, raw
    match = re.match(r"---\n(.*?)\n---\n?(.*)", raw, re.S)
    if match:
        body = match.group(2)
        for line in match.group(1).splitlines():
            key, sep, value = line.partition(":")
            if sep:
                value = value.strip()
                if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                meta[key.strip()] = value
    title = meta.get("title", doc_id)
    if "id" in meta:
        title = f"{meta['id']} {title}"
    return Document(doc_id, title, body, hashlib.sha256(raw.encode()).hexdigest())


def load_documents():
    docs = []
    manifest = (SOURCES / "handbook_manifest.txt").read_text(encoding="utf-8")
    for line in manifest.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            path = SOURCES / "gitlab-handbook" / line
            docs.append(read_document(path, line.removeprefix("content/")))
    for path in sorted((SOURCES / "runbooks_draft").glob("*.md")):
        if path.name != "README.md":
            docs.append(read_document(path, f"runbooks/{path.name}"))
    return docs


def split_sections(body):
    """Cut a page at its headings. Returns (heading, text) pairs."""
    sections, heading, lines, in_code = [], "Intro", [], False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = re.match(r"#{1,6}\s+(.*)", line)
        if match and not in_code:
            sections.append((heading, "\n".join(lines)))
            heading, lines = match.group(1).strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines)))
    return [(h, t) for h, t in sections if t.strip()]


def split_words(words, size=200, overlap=40):
    """Cut a list of words into windows. Neighbours share `overlap` words."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size must be positive and overlap must be in [0, size)")
    windows = []
    for start in range(0, len(words), size - overlap):
        windows.append(words[start:start + size])
        if start + size >= len(words):
            break
    return windows


def build_chunks(docs, size=200, overlap=40):
    chunks = []
    for doc in docs:
        number = 0
        for section, text in split_sections(doc.body):
            for window in split_words(text.split(), size, overlap):
                chunks.append(Chunk(
                    chunk_id=f"{doc.doc_id}::{number:03d}",
                    doc_id=doc.doc_id,
                    section=section,
                    text=f"{doc.title} | {section}\n{' '.join(window)}",
                ))
                number += 1
    return chunks


def check_split_words():
    w = [str(i) for i in range(10)]
    assert split_words([], 4, 1) == []
    assert split_words(w[:3], 4, 1) == [w[:3]]
    assert split_words(w[:4], 4, 1) == [w[:4]]
    assert split_words(w, 4, 1) == [w[0:4], w[3:7], w[6:10]]
    assert split_words(w, 4, 0) == [w[0:4], w[4:8], w[8:10]]
    try:
        split_words(w, 4, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("overlap >= size must raise ValueError")


def check_evidence(chunks):
    """Every dev answer line must sit whole inside at least one chunk."""
    found = total = 0
    with open(SOURCES / "golden_set_v1_dev.jsonl", encoding="utf-8") as file:
        for row in map(json.loads, file):
            for label in row["relevant"]:
                total += 1
                evidence = " ".join(label["evidence"].split())
                if any(c.doc_id == label["doc"] and evidence in c.text for c in chunks):
                    found += 1
                else:
                    print("LOST", row["qid"], label["doc"])
    print(f"evidence found: {found}/{total}")


if __name__ == "__main__":
    check_split_words()
    docs = load_documents()
    print(f"documents: {len(docs)}")
    for size, overlap in [(200, 40), (50, 0), (50, 10), (100, 20), (100, 50), (200, 0)]:
        chunks = build_chunks(docs, size, overlap)
        assert len({c.chunk_id for c in chunks}) == len(chunks)
        print(f"\nsize {size}, overlap {overlap}: {len(chunks)} chunks")
        check_evidence(chunks)