# ContextPack Lab

Give your AI only the information it needs.

**Live demo: https://contextpack-lab.vercel.app**

Imagine you have a small bag before an exam and 12 books in front of you.
They will not all fit. You pack the books that help you score the most. You
never pack two copies of the same book. Working with an AI is much the
same. Space is limited. Information is not. ContextPack Lab shows which
pieces are worth packing and what to leave out.

## The four methods

| Method | Idea |
|---|---|
| **Naive top-k** | Highest relevance first. This is what most retrieval pipelines do today. It ignores duplicates. |
| **Value density** | Most relevance per token first. Small and sharp pieces win. |
| **Exact optimum** | A solver finds the most effective relevance that fits. The result is exact. |
| **MMR diversity** | Relevance minus a penalty for repeating the same kind of piece. |

Key details:

- Effective relevance counts a duplicate group once. A second copy of the
  same policy adds tokens. It does not add knowledge.
- Pinned pieces are always included. A stronger duplicate of a pinned piece
  only counts the extra gain.
- The suggested reading order puts strong pieces at the start and end. Weak
  pieces sit in the middle.
- The page shows cost per request and cost per 10k requests. It also shows
  budget use and strong pieces that were dropped.
- Presets cover a support agent and a coding agent. Research work and long
  chat memory are included too.
- Every piece can be edited. You can add random pieces or paste text to
  estimate its size. Reports can be downloaded or copied. A Python packer
  and a share link are included. One button checks the page against the
  server API.

## How it is built

The same engine runs in three places. Results match across all three.

- `index.html` holds the full page and the browser engine.
- `api/pack.py` is the Vercel serverless function for `POST /api/pack`.
- `backend/engine.py` and `backend/main.py` run the same engine behind
  FastAPI.

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload
python -m pytest tests/ -q
```

The exact solver works over relevance value from 0 to 100 per piece. That
keeps it fast even with a large window. Tests check it against brute force
on random inputs.

## API

```bash
curl -X POST https://contextpack-lab.vercel.app/api/pack \
  -H 'Content-Type: application/json' \
  -d '{"window_tokens":32000,"system_tokens":1200,"output_reserve":2000,
       "items":[{"name":"Refund policy","kind":"document","tokens":4200,"relevance":92,"group":"refund"},
                {"name":"Refund policy (old)","kind":"document","tokens":3900,"relevance":88,"group":"refund"},
                {"name":"Order status","kind":"tool","tokens":1800,"relevance":85}]}'
```

Built by **Nikhil Kumar Jha**, Software Engineer. MIT licensed.
