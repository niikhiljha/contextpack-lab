"""ContextPack Lab engine.

Packs candidate context items (documents, chat history, tool results, memory)
into a fixed LLM token budget and compares four packing strategies:

- naive    : highest relevance first (what most RAG pipelines do)
- density  : highest relevance-per-token first
- optimal  : exact group-aware knapsack (dynamic programming over value)
- mmr      : maximal marginal relevance, penalising same-kind redundancy

Pinned items are always included. Items sharing a non-empty ``group`` are
near-duplicates: every strategy except ``naive`` keeps at most one per group,
so the cost of ignoring duplicates is visible in the comparison.

The same engine runs in the browser (index.html), in the Vercel serverless
function (api/pack.py) and behind the FastAPI backend (backend/main.py).
"""

KINDS = ("document", "history", "tool", "memory", "code")


def _validate(payload):
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    window = int(payload.get("window_tokens", 0))
    system = int(payload.get("system_tokens", 0))
    reserve = int(payload.get("output_reserve", 0))
    lam = float(payload.get("mmr_lambda", 0.35))
    price = float(payload.get("price_per_million", 3.0))
    if window <= 0:
        raise ValueError("window_tokens must be positive")
    if system < 0 or reserve < 0:
        raise ValueError("system_tokens and output_reserve cannot be negative")
    if system + reserve >= window:
        raise ValueError("system prompt + output reserve leaves no room for context")
    if not 0.0 <= lam <= 1.0:
        raise ValueError("mmr_lambda must be between 0 and 1")
    if price < 0:
        raise ValueError("price_per_million cannot be negative")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("items must be a non-empty list")
    if len(raw_items) > 60:
        raise ValueError("at most 60 items are supported")
    items = []
    seen = set()
    for i, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            raise ValueError(f"item {i} must be an object")
        name = str(raw.get("name", "")).strip()
        if not name:
            raise ValueError(f"item {i} needs a name")
        if name in seen:
            raise ValueError(f"duplicate item name: {name}")
        seen.add(name)
        kind = str(raw.get("kind", "document")).strip().lower()
        if kind not in KINDS:
            raise ValueError(f"item {name}: kind must be one of {', '.join(KINDS)}")
        tokens = int(raw.get("tokens", 0))
        relevance = int(raw.get("relevance", 0))
        if tokens <= 0:
            raise ValueError(f"item {name}: tokens must be positive")
        if not 0 <= relevance <= 100:
            raise ValueError(f"item {name}: relevance must be 0-100")
        items.append({
            "name": name,
            "kind": kind,
            "tokens": tokens,
            "relevance": relevance,
            "pinned": bool(raw.get("pinned", False)),
            "group": str(raw.get("group", "")).strip(),
        })
    return window, system, reserve, lam, price, items


def _metrics(picked, pinned, items, budget, price):
    chosen = pinned + picked
    used = sum(it["tokens"] for it in chosen)
    relevance = sum(it["relevance"] for it in chosen)
    chosen_names = {it["name"] for it in chosen}
    dropped = [it for it in items if it["name"] not in chosen_names]
    # Tokens spent on 2nd+ members of a duplicate group = wasted budget.
    seen_groups = set()
    duplicate_waste = 0
    for it in sorted(chosen, key=lambda x: -x["relevance"]):
        if it["group"]:
            if it["group"] in seen_groups:
                duplicate_waste += it["tokens"]
            seen_groups.add(it["group"])
    # Effective relevance counts a duplicate group once (its best member):
    # a second copy of the same policy adds tokens, not knowledge.
    group_best = {}
    effective = 0
    for it in chosen:
        if it["group"]:
            group_best[it["group"]] = max(group_best.get(it["group"], 0), it["relevance"])
        else:
            effective += it["relevance"]
    effective += sum(group_best.values())
    return {
        "effective_relevance": effective,
        "picked": [it["name"] for it in chosen],
        "dropped": [it["name"] for it in dropped],
        "tokens_used": used,
        "budget": budget,
        "utilisation_pct": round(100.0 * used / budget, 1) if budget else 0.0,
        "total_relevance": relevance,
        "relevance_per_1k_tokens": round(1000.0 * relevance / used, 2) if used else 0.0,
        "high_relevance_dropped": sum(1 for it in dropped if it["relevance"] >= 80),
        "duplicate_waste_tokens": duplicate_waste,
        "cost_per_request_usd": round(price * used / 1_000_000.0, 6),
        "cost_per_10k_requests_usd": round(price * used / 100.0, 2),
    }


def _greedy(optional, room, key, respect_groups, pinned_groups):
    picked, used_groups = [], set()
    remaining = room
    for it in sorted(optional, key=key):
        if it["tokens"] > remaining:
            continue
        if respect_groups and it["group"] and it["group"] in used_groups:
            continue
        picked.append(it)
        remaining -= it["tokens"]
        if it["group"]:
            used_groups.add(it["group"])
    return picked


def _optimal(optional, room, pinned_groups):
    """Exact knapsack: DP over effective relevance, one optional per group.

    ``pinned_groups`` maps a duplicate group to the pinned member's relevance:
    an optional mate of a pinned item only adds the relevance above the
    pinned copy, so the DP optimises exactly the effective-relevance metric.
    """
    groups = {}
    for it in optional:
        key = it["group"] if it["group"] else f"__solo__{it['name']}"
        groups.setdefault(key, []).append(it)
    # dp[value] = (tokens, tuple of names); keep the cheapest way to reach value
    dp = {0: (0, ())}
    for options in groups.values():
        nxt = dict(dp)
        for value, (tokens, names) in dp.items():
            for it in options:
                gain = it["relevance"]
                if it["group"] and it["group"] in pinned_groups:
                    gain = max(0, gain - pinned_groups[it["group"]])
                nv, nt = value + gain, tokens + it["tokens"]
                if nt > room:
                    continue
                cur = nxt.get(nv)
                cand_names = names + (it["name"],)
                if cur is None or nt < cur[0] or (nt == cur[0] and cand_names < cur[1]):
                    nxt[nv] = (nt, cand_names)
        dp = nxt
    best_value = max(dp, key=lambda v: (v, -dp[v][0]))
    by_name = {it["name"]: it for it in optional}
    return [by_name[n] for n in dp[best_value][1]]


def _mmr(optional, room, lam, pinned, pinned_groups):
    picked, used_groups = [], set()
    remaining = room
    kind_counts = {}
    for it in pinned:
        kind_counts[it["kind"]] = kind_counts.get(it["kind"], 0) + 1
    pool = list(optional)
    while pool:
        best, best_score = None, None
        for it in pool:
            if it["tokens"] > remaining:
                continue
            if it["group"] and it["group"] in used_groups:
                continue
            redundancy = min(1.0, 0.35 * kind_counts.get(it["kind"], 0))
            score = it["relevance"] / 100.0 - lam * redundancy
            rank = (score, it["relevance"], -it["tokens"])
            if best_score is None or rank > best_score:
                best, best_score = it, rank
        if best is None:
            break
        picked.append(best)
        pool.remove(best)
        remaining -= best["tokens"]
        kind_counts[best["kind"]] = kind_counts.get(best["kind"], 0) + 1
        if best["group"]:
            used_groups.add(best["group"])
    return picked


def _suggested_order(chosen):
    """U-shaped order: strongest items at the start and end of the context,
    weakest in the middle ('lost in the middle' mitigation)."""
    ranked = sorted(chosen, key=lambda x: (-x["relevance"], x["tokens"], x["name"]))
    front, back = [], []
    for i, it in enumerate(ranked):
        (front if i % 2 == 0 else back).append(it["name"])
    return front + list(reversed(back))


def pack(payload):
    window, system, reserve, lam, price, items = _validate(payload)
    budget = window - system - reserve
    pinned = [it for it in items if it["pinned"]]
    optional = [it for it in items if not it["pinned"]]
    pinned_tokens = sum(it["tokens"] for it in pinned)
    pinned_groups = {it["group"]: it["relevance"] for it in pinned if it["group"]}
    room = max(0, budget - pinned_tokens)

    strategies = {
        "naive": _greedy(optional, room,
                         key=lambda x: (-x["relevance"], x["tokens"], x["name"]),
                         respect_groups=False, pinned_groups=pinned_groups),
        "density": _greedy(optional, room,
                           key=lambda x: (-x["relevance"] / x["tokens"], -x["relevance"], x["name"]),
                           respect_groups=True, pinned_groups=pinned_groups),
        "optimal": _optimal(optional, room, pinned_groups),
        "mmr": _mmr(optional, room, lam, pinned, pinned_groups),
    }
    results = {name: _metrics(picked, pinned, items, budget, price)
               for name, picked in strategies.items()}

    best_relevance = max(r["effective_relevance"] for r in results.values())
    for r in results.values():
        r["efficiency_vs_best_pct"] = (
            round(100.0 * r["effective_relevance"] / best_relevance, 1) if best_relevance else 100.0
        )

    # Recommend the exact optimum unless MMR nearly matches it with fewer tokens.
    recommended = "optimal"
    if (results["mmr"]["effective_relevance"] >= 0.98 * results["optimal"]["effective_relevance"]
            and results["mmr"]["tokens_used"] < results["optimal"]["tokens_used"]):
        recommended = "mmr"

    by_name = {it["name"]: it for it in items}
    chosen = [by_name[n] for n in results[recommended]["picked"]]
    return {
        "budget_tokens": budget,
        "pinned_tokens": pinned_tokens,
        "pinned_overflow": pinned_tokens > budget,
        "candidate_tokens": sum(it["tokens"] for it in items),
        "candidate_count": len(items),
        "strategies": results,
        "recommended": recommended,
        "suggested_order": _suggested_order(chosen),
        "naive_vs_recommended": {
            "relevance_gain": results[recommended]["effective_relevance"] - results["naive"]["effective_relevance"],
            "tokens_saved": results["naive"]["tokens_used"] - results[recommended]["tokens_used"],
            "cost_saved_per_10k_usd": round(
                results["naive"]["cost_per_10k_requests_usd"]
                - results[recommended]["cost_per_10k_requests_usd"], 2),
        },
    }


# --- Vercel serverless handler (same engine as backend/engine.py) ---
import json as _json
from http.server import BaseHTTPRequestHandler


class handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = _json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"status": "ok", "service": "contextpack-lab",
                         "usage": "POST a pack payload to this endpoint"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = _json.loads(self.rfile.read(length) or b"{}")
            self._send(200, pack(payload))
        except ValueError as exc:
            self._send(422, {"error": str(exc)})
        except Exception as exc:  # malformed JSON etc.
            self._send(400, {"error": f"bad request: {exc}"})
