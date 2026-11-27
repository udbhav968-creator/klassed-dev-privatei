"""
Adaptive test engine (ML-assisted) for the Klassed NEET Adaptive Engine.

Scope: ONLY the adaptive test. Full-length papers stay in paper_generator.py
(unchanged) and topic-wise papers live in topic_pool.py.

How a paper is built
  1. Ability: IRT 3PL ability (EAP on a grid, prior N(0, 1)) from the student's
     whole attempt history, plus a per-topic ability with a hierarchical prior
     centred on the global ability (prior sd 0.5), so a topic with 2 answers
     barely moves from the global estimate.
  2. Allocation: topic importance (model/topic_importance.json) x need, where
     need = 1 - mean predicted success on that topic's items at the topic ability.
     Mastered topics still get a share (floor), and no topic takes more than
     MAX_SHARE_PER_TOPIC of the paper.
  3. Selection: inside a topic, items are scored by Fisher information times a
     "zone of proximal development" weight that prefers P(correct) near 0.65, at an
     ability sampled from the student's uncertainty (wide estimate = spread picks,
     tight estimate = focused picks). The final choice is random among the best few.
  4. Exposure control: items already shown to many students are down-weighted, so the
     "best" few items are not used for everyone.
  5. Hygiene: never a question the student already saw (unless the pool is
     exhausted, then the least recent repeats are used and flagged), never two
     near-duplicates in one paper, no duplicates.

Honesty: item parameters in model/adaptive/item_params.json are hand-designed
priors / cold-start predictions, NOT fitted on student responses (none exist yet).
The thresholds marked "policy" below are chosen values, not measurements.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .paths import MODEL_DIR

ADAPTIVE_DIR = MODEL_DIR / "adaptive"
D_SCALING = 1.7
THETA_GRID = np.linspace(-4.0, 4.0, 161)
PRIOR_SD_GLOBAL = 1.0
PRIOR_SD_TOPIC = 0.5
ZPD_TARGET_P = 0.65          # policy
ZPD_SD = 0.2                 # policy
NEED_FLOOR = 0.25            # policy: mastered topics still appear
MAX_SHARE_PER_TOPIC = 0.20   # policy
MIN_TOPIC_CAP = 2            # policy
RANDOMESQUE_POOL = 3         # policy: pick among the best 3 x needed items
EXPOSURE_WEIGHT = 8.0        # policy: score / (1 + weight x share of students who already saw the item)
DEFAULT_LENGTH = 30          # policy; the lead has not fixed the adaptive length


@lru_cache(maxsize=1)
def _params() -> dict:
    return json.loads((ADAPTIVE_DIR / "item_params.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def siblings() -> dict[str, frozenset]:
    path = ADAPTIVE_DIR / "near_duplicate_siblings.json"
    if not path.exists():
        return {}
    return {k: frozenset(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


@lru_cache(maxsize=1)
def topic_importance() -> dict[str, float]:
    return json.loads((MODEL_DIR / "topic_importance.json").read_text(encoding="utf-8"))


def item_params(question_id: str, tier: str) -> tuple[float, float, float, str]:
    row = _params()["items"].get(question_id)
    if row:
        return row[0], row[1], row[2], "bank"
    prior = _params()["tier_priors"].get(tier) or _params()["tier_priors"]["medium"]
    return prior["a"], prior["b"], prior["c"], "tier_prior"


def p_correct(theta, a, b, c):
    z = np.clip(D_SCALING * np.asarray(a) * (np.asarray(theta) - np.asarray(b)), -30.0, 30.0)
    return np.asarray(c) + (1.0 - np.asarray(c)) / (1.0 + np.exp(-z))


def fisher_information(theta, a, b, c):
    p = np.clip(p_correct(theta, a, b, c), 1e-9, 1 - 1e-9)
    q = 1.0 - p
    return (D_SCALING * np.asarray(a)) ** 2 * (q / p) * ((p - np.asarray(c)) / (1.0 - np.asarray(c))) ** 2


def eap(responses: list[tuple[float, float, float, bool]], prior_mean: float = 0.0, prior_sd: float = PRIOR_SD_GLOBAL) -> tuple[float, float]:
    log_post = -0.5 * ((THETA_GRID - prior_mean) / prior_sd) ** 2
    for a, b, c, correct in responses:
        p = np.clip(p_correct(THETA_GRID, a, b, c), 1e-9, 1 - 1e-9)
        log_post = log_post + np.log(p if correct else 1.0 - p)
    w = np.exp(log_post - log_post.max())
    w /= w.sum()
    mean = float((THETA_GRID * w).sum())
    sd = float(math.sqrt(max(((THETA_GRID - mean) ** 2 * w).sum(), 0.0)))
    return mean, sd


def latest_answers(history: list[dict]) -> list[dict]:
    """One answer per question: the last one wins (a retried submission must not count twice)."""
    latest: dict[str, dict] = {}
    for h in history:
        latest[h["question_id"]] = h
    return list(latest.values())


def student_profile(history: list[dict]) -> dict:
    answers = latest_answers(history)
    resp = [(*item_params(h["question_id"], h.get("tier", "medium"))[:3], bool(h["is_correct"])) for h in answers]
    theta, sem = eap(resp)
    by_topic = defaultdict(list)
    for h, r in zip(answers, resp):
        by_topic[h["topic_id"]].append(r)
    topics = {t: (*eap(rs, prior_mean=theta, prior_sd=PRIOR_SD_TOPIC), len(rs)) for t, rs in by_topic.items()}
    return {"theta": theta, "theta_sem": sem, "answers_used": len(answers), "topic_theta": topics}


def _topic_arrays(pool: list[dict]):
    arr = np.array([item_params(q["question_id"], q["tier"])[:3] for q in pool], dtype=float)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def canonical_chapter_name(topic_id: str) -> str:
    """Strip subject disambiguator like 'Thermodynamics (Physics)' -> 'Thermodynamics'."""
    for suffix in (" (Physics)", " (Chemistry)", " (Biology)"):
        if topic_id.endswith(suffix):
            return topic_id[: -len(suffix)]
    return topic_id


def allocate(length: int, pool_by_topic: dict[str, list[dict]], profile: dict, importance: dict[str, float]) -> dict[str, int]:
    split_counts: dict[str, int] = defaultdict(int)
    for topic, pool in pool_by_topic.items():
        if pool:
            split_counts[canonical_chapter_name(topic)] += 1

    weights = {}
    for topic, pool in pool_by_topic.items():
        if not pool:
            continue
        base_chapter = canonical_chapter_name(topic)
        if topic in importance:
            imp = importance[topic]
        elif base_chapter in importance:
            imp = importance[base_chapter] / max(1, split_counts[base_chapter])
        else:
            continue
        theta_t = profile["topic_theta"].get(topic, (profile["theta"],))[0]
        a, b, c = _topic_arrays(pool)
        need = 1.0 - float(np.mean(p_correct(theta_t, a, b, c)))
        weights[topic] = imp * (NEED_FLOOR + need)
    if not weights:
        return {}
    cap = max(MIN_TOPIC_CAP, int(math.ceil(MAX_SHARE_PER_TOPIC * length)))
    alloc = {t: 0 for t in weights}
    remaining = length
    active = dict(weights)
    while remaining > 0 and active:
        total = sum(active.values())
        exact = {t: w / total * remaining for t, w in active.items()}
        base = {t: min(int(v), cap - alloc[t]) for t, v in exact.items()}
        for t, n in base.items():
            alloc[t] += n
        remaining -= sum(base.values())
        extras = sorted(active, key=lambda t: exact[t] - int(exact[t]), reverse=True)
        for t in extras:
            if remaining <= 0:
                break
            if alloc[t] < cap:
                alloc[t] += 1
                remaining -= 1
        active = {t: w for t, w in active.items() if alloc[t] < cap and alloc[t] < len(pool_by_topic[t])}
        if not any(alloc[t] < cap for t in alloc):
            break
    return {t: n for t, n in alloc.items() if n > 0}


def _arrays(items: list[dict]):
    arr = np.array([item_params(q["question_id"], q["tier"])[:3] for q in items], dtype=float)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def score_items(theta: float, items: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b, c = _arrays(items)
    p = p_correct(theta, a, b, c)
    info = fisher_information(theta, a, b, c)
    zpd = np.exp(-0.5 * ((p - ZPD_TARGET_P) / ZPD_SD) ** 2)
    return info * zpd, p, info


def _near_duplicate(qid: str, chosen: list[dict]) -> bool:
    sib = siblings()
    return any(qid in sib.get(x["question_id"], ()) or x["question_id"] in sib.get(qid, ()) for x in chosen)


def pick_for_topic(
    candidates: list[dict],
    theta: float,
    k: int,
    rng: random.Random,
    blocked: set[str],
    exposure_rate: dict[str, float] | None = None,
    theta_sd: float = 0.0,
) -> list[dict]:
    """Pick k items one at a time. Each pick scores items at an ability sampled from N(theta, theta_sd):
    a wide estimate spreads the picks over difficulty, a tight one focuses them near the student's level.
    The final choice is random among the best RANDOMESQUE_POOL valid items."""
    if not candidates or k <= 0:
        return []
    arrays = _arrays(candidates)
    p0, info0 = p_correct(theta, *arrays), fisher_information(theta, *arrays)
    rates = np.array([exposure_rate.get(q["question_id"], 0.0) for q in candidates]) if exposure_rate else None
    chosen: list[dict] = []
    used: set[int] = set()
    for _ in range(k):
        th = theta + rng.gauss(0.0, theta_sd) if theta_sd > 0 else theta
        p, info = p_correct(th, *arrays), fisher_information(th, *arrays)
        score = info * np.exp(-0.5 * ((p - ZPD_TARGET_P) / ZPD_SD) ** 2)
        if rates is not None:
            score = score / (1.0 + EXPOSURE_WEIGHT * rates)
        top: list[int] = []
        for i in np.argsort(-score):
            i = int(i)
            q = candidates[i]
            if i in used or q["question_id"] in blocked or _near_duplicate(q["question_id"], chosen):
                continue
            top.append(i)
            if len(top) >= RANDOMESQUE_POOL:
                break
        if not top:
            break
        i = rng.choice(top)
        used.add(i)
        chosen.append({
            **candidates[i],
            "predicted_p": round(float(p0[i]), 3),
            "information": round(float(info0[i]), 3),
            "score": round(float(score[i]), 4),
            "propensity": round(1.0 / len(top), 4),
        })
    return chosen


def build_adaptive_paper(
    pool_by_topic: dict[str, list[dict]],
    history: list[dict],
    length: int = DEFAULT_LENGTH,
    seed: int | None = None,
    importance: dict[str, float] | None = None,
    exposure: dict[str, int] | None = None,
    exposure_students: int = 0,
) -> dict:
    rng = random.Random(seed)
    importance = importance if importance is not None else topic_importance()
    rates = {qid: n / max(1, exposure_students) for qid, n in (exposure or {}).items()} if exposure_students else None
    profile = student_profile(history)
    seen_order = [h["question_id"] for h in history]
    seen = set(seen_order)
    fresh = {t: [q for q in pool if q["question_id"] not in seen] for t, pool in pool_by_topic.items()}
    alloc = allocate(length, fresh, profile, importance)
    picks: list[dict] = []
    blocked: set[str] = set()
    for topic, k in sorted(alloc.items(), key=lambda kv: -kv[1]):
        entry = profile["topic_theta"].get(topic)
        theta_t = entry[0] if entry else profile["theta"]
        sd_t = entry[1] if entry else math.sqrt(profile["theta_sem"] ** 2 + PRIOR_SD_TOPIC ** 2)
        chosen = pick_for_topic(fresh[topic], theta_t, k, rng, blocked, rates, sd_t)
        for q in chosen:
            blocked.add(q["question_id"])
        picks.extend({**q, "topic_theta": round(theta_t, 3), "repeat": False} for q in chosen)
    repeats = 0
    if len(picks) < length:
        spare_fresh = [q for pool in fresh.values() for q in pool if q["question_id"] not in blocked]
        for q in pick_for_topic(spare_fresh, profile["theta"], length - len(picks), rng, blocked, rates, profile["theta_sem"]):
            blocked.add(q["question_id"])
            picks.append({**q, "topic_theta": round(profile["theta"], 3), "repeat": False})
    if len(picks) < length:
        rank = {qid: i for i, qid in enumerate(seen_order)}
        old = [q for pool in pool_by_topic.values() for q in pool if q["question_id"] in seen and q["question_id"] not in blocked]
        old.sort(key=lambda q: rank.get(q["question_id"], 0))
        for q in old[: length - len(picks)]:
            _, p, info = score_items(profile["theta"], [q])
            picks.append({
                **q,
                "predicted_p": round(float(p[0]), 3),
                "information": round(float(info[0]), 3),
                "score": 0.0,
                "topic_theta": round(profile["theta"], 3),
                "propensity": 1.0,
                "repeat": True,
            })
            repeats += 1
    rng.shuffle(picks)
    return {
        "picks": picks,
        "profile": {"theta": round(profile["theta"], 3), "theta_sem": round(profile["theta_sem"], 3), "answers_used": profile["answers_used"]},
        "allocation": alloc,
        "repeats": repeats,
        "short_by": max(0, length - len(picks)),
        "basis": "prior_item_parameters_not_fitted_on_students",
    }
