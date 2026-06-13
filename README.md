# rag-demo — a tiny RAG (Retrieval-Augmented Generation) demo

Ask questions about a set of local text documents, and get answers from
Claude that are **grounded in those documents**.

```
rag-demo/
  docs/            # the "knowledge base" — plain .txt files
    acme_overview.txt
    acme_products.txt
    acme_support.txt
  ask.py           # python ask.py "your question"
  requirements.txt
```

## How it works (the RAG loop)

```
Your question
     │
     ▼
[1] Split docs into chunks      (load_chunks)
[2] Turn chunks into vectors    (build_index — local TF-IDF, no API key)
[3] Find the most relevant ones (retrieve — cosine similarity)
[4] Send chunks + question      ──▶  Claude  ──▶  grounded answer
```

The docs are about a **made-up** company (Acme Robotics), so you can tell the
answers come from *your files* — Claude couldn't know these facts otherwise.

## Setup

```bash
cd rag-demo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."   # your key from console.anthropic.com
```

## Run it

```bash
python ask.py "What is Acme's return policy?"
python ask.py "How much does the ChefMate cost?"
python ask.py "Who is the CEO?"
python ask.py "What is the capital of France?"   # not in the docs -> Claude says it doesn't know
```

You'll see the retrieved chunks, Claude's answer, and a token line showing
prompt-cache activity.

## Things to try / tweak

- **Add your own knowledge:** drop any `.txt` file into `docs/` and ask about it.
- **More powerful answers:** in `ask.py`, change `MODEL` to `"claude-opus-4-8"`
  (this demo defaults to the fast, low-cost `claude-haiku-4-5`).
- **Retrieve more context:** raise `TOP_K` in `ask.py`.

## Notes for the curious

- **Embeddings are local.** Real production RAG usually uses a dedicated
  embedding model (e.g. Voyage AI) and a vector database. This demo uses a
  small TF-IDF method in pure Python so it runs with just your Anthropic key.
- **Prompt caching** is enabled on the system prompt (`cache_control`). Caching
  only kicks in once the cached prefix is large enough (a few thousand tokens),
  so on this tiny demo you may see `cache_read=0` — the mechanism is wired up
  correctly and would pay off with a larger, reused instruction block.
