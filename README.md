# ContextPack Lab

**Live: https://contextpack-lab.vercel.app**

Your AI can only read so much at once. When documents, chat history, tool
results and memory add up to more than the token budget, something has to be
left out — and *what* you leave out decides answer quality and cost.
ContextPack Lab packs the most useful pieces into the budget four different
ways and proves which method wins on your numbers.

## The four methods

| Method | Idea |
|---|---|
| **Naive top-k** | Highest relevance first — what most RAG pipelines do today. Ignores duplicates. |
| **Value density** | Most relevance per token first. Small, sharp pieces win. |
| **Exact optimum** | Group-aware knapsack solved exactly by dynamic programming over relevance value. Provably the most effective relevance that fits. |
| **MMR diversity** | Relevance minus a penalty for repeating the same kind of piece (λ adjustable). |

Key details:

- **Effective relevance** counts a near-duplicate group once (its best member).
  A second copy of the same policy adds tokens, not knowledge — naive top-k's
  inflated total is exposed, with the duplicate waste in tokens.
- **Pinned pieces** (system-critical memory, repo map, brief) are always in;
  a stronger duplicate of a pinned piece only counts its incremental gain.
- **Suggested reading order** puts the strongest pieces at the start and end
  of the context and the weakest in the middle ("lost in the middle"
  mitigation).
- Cost per request and per 10k requests at your input price, relevance per
  1k tokens, budget utilisation, high-relevance drops.
- Four presets (support agent, coding agent, research agent, long chat
  memory), fully editable pieces, randomiser, paste-text token estimator,
  JSON/CSV/Markdown export, copyable Python packer, share links that restore
  the exact inputs, and a server cross-check button.

## Architecture

One engine, three runtimes — identical results, verified by parity tests:

- `index.html` — the whole UI plus the engine in vanilla JS (no build step)
- `api/pack.py` — Vercel serverless function (`POST /api/pack`)
- `backend/engine.py` + `backend/main.py` — the same engine behind FastAPI

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload   # POST /pack, GET /health
python -m pytest tests/ -q          # 19 tests
```

The exact solver is a DP over total relevance value (0–100 per piece), not
over tokens, so it stays fast even with a 256k window. Optimality is verified
against brute force on random inputs in the test suite, and the browser
engine is checked for exact parity with the Python engine.

## API

```bash
curl -X POST https://contextpack-lab.vercel.app/api/pack \
  -H 'Content-Type: application/json' \
  -d '{"window_tokens":32000,"system_tokens":1200,"output_reserve":2000,
       "items":[{"name":"Refund policy","kind":"document","tokens":4200,"relevance":92,"group":"refund"},
                {"name":"Refund policy (old)","kind":"document","tokens":3900,"relevance":88,"group":"refund"},
                {"name":"Order status","kind":"tool","tokens":1800,"relevance":85}]}'
```

Built by **Nikhil Kumar Jha**, Software Engineer — Python, FastAPI, LangGraph,
Graph RAG, MCP and AWS. MIT licensed.
