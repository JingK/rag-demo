#!/usr/bin/env python3
"""
A tiny, beginner-friendly RAG (Retrieval-Augmented Generation) demo.

Usage:
    python ask.py "What is Acme's return policy?"

What it does, step by step:
    1. Loads the .txt files in ./docs and splits them into small "chunks".
    2. Turns each chunk into a vector using a simple local TF-IDF method
       (no extra API key needed — this runs entirely on your machine).
    3. Finds the chunks most similar to your question (the "retrieval" step).
    4. Sends those chunks + your question to Claude for a grounded answer.

Only one credential is required: ANTHROPIC_API_KEY.
"""

import os
import re
import sys
import math
from collections import Counter

import anthropic

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL = "claude-haiku-4-5"  # Cheapest/fastest model — great for experimenting.
DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")
TOP_K = 3                   # How many chunks to retrieve and send to Claude.

SYSTEM_PROMPT = (
    "You are a helpful assistant for Acme Robotics. "
    "Answer the user's question using ONLY the context provided to you. "
    "The context is retrieved from Acme's internal documents. "
    "If the answer is not in the context, say you don't know rather than "
    "guessing. Keep answers short and quote specific facts (prices, dates, "
    "policies) from the context when relevant."
)


# ---------------------------------------------------------------------------
# Step 1 — Load documents and split them into chunks
# ---------------------------------------------------------------------------
def load_chunks():
    """Read every .txt file in DOCS_DIR and split it into paragraph chunks."""
    chunks = []
    for filename in sorted(os.listdir(DOCS_DIR)):
        if not filename.endswith(".txt"):
            continue
        path = os.path.join(DOCS_DIR, filename)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        # Split on blank lines -> one chunk per paragraph.
        for paragraph in re.split(r"\n\s*\n", text):
            paragraph = paragraph.strip()
            if paragraph:
                chunks.append({"source": filename, "text": paragraph})
    return chunks


# ---------------------------------------------------------------------------
# Step 2 — Embed chunks as TF-IDF vectors (local, no API)
# ---------------------------------------------------------------------------
def tokenize(text):
    """Lowercase and split into word tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index(chunks):
    """Compute an IDF weight for every word and a TF-IDF vector per chunk.

    This is a minimal stand-in for a real embedding model. It captures which
    words matter in each chunk, which is enough to demonstrate retrieval.
    """
    # Document frequency: in how many chunks does each word appear?
    doc_freq = Counter()
    tokenized = []
    for chunk in chunks:
        tokens = tokenize(chunk["text"])
        tokenized.append(tokens)
        for word in set(tokens):
            doc_freq[word] += 1

    n = len(chunks)
    idf = {word: math.log((1 + n) / (1 + df)) + 1 for word, df in doc_freq.items()}

    vectors = [tfidf_vector(tokens, idf) for tokens in tokenized]
    return vectors, idf


def tfidf_vector(tokens, idf):
    """Turn a list of tokens into a {word: weight} TF-IDF vector."""
    counts = Counter(tokens)
    total = len(tokens) or 1
    return {word: (count / total) * idf.get(word, 0.0) for word, count in counts.items()}


def cosine_similarity(a, b):
    """Cosine similarity between two sparse {word: weight} vectors."""
    # Dot product over shared words.
    shared = set(a) & set(b)
    dot = sum(a[w] * b[w] for w in shared)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Step 3 — Retrieve the most relevant chunks for the question
# ---------------------------------------------------------------------------
def retrieve(question, chunks, vectors, idf):
    query_vec = tfidf_vector(tokenize(question), idf)
    scored = [
        (cosine_similarity(query_vec, vec), chunk)
        for vec, chunk in zip(vectors, chunks)
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:TOP_K]


# ---------------------------------------------------------------------------
# Step 4 — Ask Claude, grounded in the retrieved chunks
# ---------------------------------------------------------------------------
def answer(question, retrieved):
    context = "\n\n".join(
        f"[Source: {chunk['source']}]\n{chunk['text']}" for _score, chunk in retrieved
    )
    user_message = (
        f"Context from Acme's documents:\n\n{context}\n\n"
        f"Question: {question}"
    )

    client = anthropic.Anthropic()  # Reads ANTHROPIC_API_KEY from the environment.

    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        # Prompt caching: the system prompt is stable across questions, so we
        # mark it cacheable. Repeated runs can reuse it instead of re-processing.
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_message}],
    )

    text = next((b.text for b in response.content if b.type == "text"), "")
    return text, response.usage


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print('Usage: python ask.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])

    chunks = load_chunks()
    if not chunks:
        print(f"No .txt documents found in {DOCS_DIR}")
        sys.exit(1)

    vectors, idf = build_index(chunks)
    retrieved = retrieve(question, chunks, vectors, idf)

    print(f"\nQuestion: {question}\n")
    print("Retrieved chunks (most relevant first):")
    for score, chunk in retrieved:
        preview = chunk["text"].replace("\n", " ")[:70]
        print(f"  - {chunk['source']} (score {score:.2f}): {preview}...")

    text, usage = answer(question, retrieved)

    print("\nClaude's grounded answer:")
    print(text)

    # Show prompt-cache activity so you can see caching in action.
    print(
        f"\n[tokens] input={usage.input_tokens} "
        f"cache_write={getattr(usage, 'cache_creation_input_tokens', 0)} "
        f"cache_read={getattr(usage, 'cache_read_input_tokens', 0)} "
        f"output={usage.output_tokens}"
    )


if __name__ == "__main__":
    main()
