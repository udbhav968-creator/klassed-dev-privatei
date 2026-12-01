"""
Topic-wise test pool (separate from the adaptive test and from full-length papers).

A topic paper draws ONLY from one topic's own pool. The difficulty mix follows the
student's level for that topic (the rule-based level from the state machine), the
paper is ordered easy -> hard as a warm-up, and it never repeats a question the
student already saw (until the pool is exhausted, then least-recent repeats are
used and flagged), never includes two near-duplicates, never has duplicates.

The mix per level is a chosen policy, not a measurement.
"""
from __future__ import annotations

import random
from collections import Counter

from .adaptive_engine import siblings

TIERS = ("basic", "medium", "advanced")
DEFAULT_TOPIC_LENGTH = 20   # policy; not fixed by the lead
LEVEL_MIX = {               # policy
    "basic": {"basic": 0.6, "medium": 0.3, "advanced": 0.1},
    "medium": {"basic": 0.25, "medium": 0.5, "advanced": 0.25},
    "advanced": {"basic": 0.1, "medium": 0.4, "advanced": 0.5},
}
REMEDIAL_MIX = {"basic": 0.9, "medium": 0.1, "advanced": 0.0}   # policy: after a failed topic test
REMEDIAL_WINDOW = 10            # last answers in this topic that are looked at
REMEDIAL_MIN_ANSWERS = 5        # need at least this many answers before judging
REMEDIAL_MAX_ACCURACY = 0.4     # at or below this recent accuracy, serve the remedial mix


def recent_topic_accuracy(results: list[bool]) -> float | None:
    window = results[-REMEDIAL_WINDOW:]
    if len(window) < REMEDIAL_MIN_ANSWERS:
        return None
    return sum(window) / len(window)


def effective_level(level: str, recent_results: list[bool] | None = None) -> str:
    acc = recent_topic_accuracy(recent_results or [])
    if level == "basic" and acc is not None and acc <= REMEDIAL_MAX_ACCURACY:
        return "remedial"
    return level


def _targets(length: int, level: str) -> dict[str, int]:
    mix = REMEDIAL_MIX if level == "remedial" else LEVEL_MIX.get(level, LEVEL_MIX["basic"])
    exact = {t: mix[t] * length for t in TIERS}
    out = {t: int(v) for t, v in exact.items()}
    for t in sorted(TIERS, key=lambda t: exact[t] - out[t], reverse=True)[: length - sum(out.values())]:
        out[t] += 1
    return out


def build_topic_paper(pool: list[dict], level: str, length: int = DEFAULT_TOPIC_LENGTH, seen_order: list[str] | None = None, seed: int | None = None) -> dict:
    rng = random.Random(seed)
    sib = siblings()
    seen_order = seen_order or []
    seen = set(seen_order)
    by_tier = {t: [q for q in pool if q["tier"] == t and q["question_id"] not in seen] for t in TIERS}
    for t in TIERS:
        rng.shuffle(by_tier[t])
    chosen: list[dict] = []
    taken: set[str] = set()

    def ok(q):
        qid = q["question_id"]
        return qid not in taken and not any(qid in sib.get(x["question_id"], ()) or x["question_id"] in sib.get(qid, ()) for x in chosen)

    def take(tier, n):
        for q in by_tier[tier]:
            if n <= 0:
                break
            if ok(q):
                chosen.append({**q, "repeat": False})
                taken.add(q["question_id"])
                n -= 1

    for tier, n in _targets(length, level).items():
        take(tier, n)
    if len(chosen) < length:
        order = {"basic": ("basic", "medium", "advanced"), "medium": ("medium", "basic", "advanced"), "advanced": ("advanced", "medium", "basic")}[level if level in LEVEL_MIX else "basic"]
        for tier in order:
            take(tier, length - len(chosen))
    repeats = 0
    if len(chosen) < length:
        rank = {qid: i for i, qid in enumerate(seen_order)}
        old = sorted((q for q in pool if q["question_id"] in seen and q["question_id"] not in taken), key=lambda q: rank.get(q["question_id"], 0))
        for q in old[: length - len(chosen)]:
            chosen.append({**q, "repeat": True})
            repeats += 1
    chosen.sort(key=lambda q: (TIERS.index(q["tier"]), rng.random()))
    return {"picks": chosen, "tier_mix": dict(Counter(q["tier"] for q in chosen)), "repeats": repeats, "short_by": max(0, length - len(chosen)), "pool_size": len(pool)}


def pool_summary(pools_by_topic: dict[str, list[dict]], length: int = DEFAULT_TOPIC_LENGTH) -> list[dict]:
    rows = []
    for topic, pool in sorted(pools_by_topic.items()):
        mix = Counter(q["tier"] for q in pool)
        rows.append({"topic_id": topic, "questions": len(pool), "by_tier": {t: mix.get(t, 0) for t in TIERS}, "non_repeating_papers": len(pool) // length if length else 0})
    return rows
