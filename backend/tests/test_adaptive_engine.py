"""
Tests for the adaptive engine and the topic-wise pool.

Run from the repo root:   python backend/tests/test_adaptive_engine.py
(also works with pytest).  Uses an in-memory SQLite database and the real
SQLAlchemy models; no files outside the repo are needed.

The simulation test uses SIMULATED students whose answers follow the engine's own
item parameters. It checks that the code behaves as designed; it is not evidence
about real students.
"""
import os as _os_auth
_os_auth.environ.setdefault("KLASSED_REQUIRE_AUTH", "0")  # token checks are covered in test_audit_fixes.py
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app import adaptive_engine as ae  # noqa: E402
from app import schemas  # noqa: E402
from app import topic_pool as tp  # noqa: E402
from app.adaptive_api import router  # noqa: E402
from app.database import get_db  # noqa: E402
from app.db_models import Base, Question, Student, StudentTopicState, TestAttempt, Topic  # noqa: E402
from app.state_machine import process_answer  # noqa: E402

PARAMS = ae._params()["items"]
IMPORTANCE = ae.topic_importance()


def make_pools() -> dict[str, list[dict]]:
    pools = defaultdict(list)
    for qid, row in PARAMS.items():
        if row[3] in IMPORTANCE:
            pools[row[3]].append({"question_id": qid, "topic_id": row[3], "tier": row[5]})
    return pools


POOLS = make_pools()


def make_db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False)
    db = Session()
    seen_topics = set()
    for qid, row in PARAMS.items():
        a, b, c, topic, subject, tier = row
        if topic not in seen_topics:
            db.add(Topic(topic_id=topic, subject=subject, name=topic))
            seen_topics.add(topic)
        db.add(Question(question_id=qid, topic_id=topic, difficulty=tier, expected_time_seconds=90, text=f"text of {qid}", options=["a", "b", "c", "d"], correct_answer="a"))
    db.add(Student(student_id="S1", name="Sim One", email="s1@example.com", password_hash="x", onboarded=True))
    db.commit()
    return Session, db


def answer_history(theta: float, qids: list[str], rng: random.Random) -> list[dict]:
    out = []
    for qid in qids:
        a, b, c, topic, subject, tier = PARAMS[qid]
        p = float(ae.p_correct(theta, a, b, c))
        out.append({"question_id": qid, "topic_id": topic, "tier": tier, "is_correct": rng.random() < p})
    return out


def test_item_math():
    a, b, c = 1.5, 0.4, 0.2
    grid = np.linspace(-4, 4, 81)
    p = ae.p_correct(grid, a, b, c)
    assert np.all(np.diff(p) >= 0) and p.min() >= c - 1e-9 and p.max() <= 1.0
    info = ae.fisher_information(grid, a, b, c)
    assert info.min() >= 0 and abs(grid[int(np.argmax(info))] - b) < 0.8
    assert abs(float(ae.p_correct(b, a, b, 0.0)) - 0.5) < 1e-9


def test_ability_estimate_recovers_truth_and_ignores_retries():
    rng = random.Random(1)
    qids = rng.sample(list(PARAMS), 150)
    errs = []
    for theta in (-1.5, 0.0, 1.5):
        hist = answer_history(theta, qids, rng)
        prof = ae.student_profile(hist)
        errs.append(prof["theta"] - theta)
        assert prof["theta_sem"] < 0.3
        assert ae.student_profile(hist + hist)["theta"] == prof["theta"]
    assert max(abs(e) for e in errs) < 0.4
    assert abs(ae.student_profile([])["theta"]) < 1e-9


def test_topic_ability_is_shrunk_towards_global():
    rng = random.Random(2)
    topic = next(t for t in POOLS if len(POOLS[t]) >= 10)
    ids = [q["question_id"] for q in POOLS[topic][:2]]
    hist = [{"question_id": i, "topic_id": topic, "tier": PARAMS[i][5], "is_correct": True} for i in ids]
    others = answer_history(0.0, rng.sample(list(PARAMS), 100), rng)
    prof = ae.student_profile(others + hist)
    t_theta, _, n = prof["topic_theta"][topic]
    assert n >= 2 and abs(t_theta - prof["theta"]) < 0.6


def test_allocation_sums_respects_cap_and_floor():
    rng = random.Random(3)
    strong = ae.student_profile(answer_history(2.0, rng.sample(list(PARAMS), 200), rng))
    weak = ae.student_profile(answer_history(-2.0, rng.sample(list(PARAMS), 200), rng))
    for prof in (strong, weak):
        alloc = ae.allocate(30, POOLS, prof, IMPORTANCE)
        cap = max(ae.MIN_TOPIC_CAP, int(np.ceil(ae.MAX_SHARE_PER_TOPIC * 30)))
        assert sum(alloc.values()) == 30 and max(alloc.values()) <= cap and all(t in POOLS for t in alloc)
    sa, wa = ae.allocate(30, POOLS, strong, IMPORTANCE), ae.allocate(30, POOLS, weak, IMPORTANCE)
    assert len(sa) >= 10 and len(wa) >= 10
    assert ae.allocate(30, {}, strong, IMPORTANCE) == {}
    assert ae.allocate(30, {"Unknown topic": POOLS[next(iter(POOLS))]}, strong, IMPORTANCE) == {}


def test_paper_hygiene_determinism_and_exposure_control():
    rng = random.Random(4)
    hist = answer_history(0.3, rng.sample(list(PARAMS), 120), rng)
    seen = {h["question_id"] for h in hist}
    r1 = ae.build_adaptive_paper(POOLS, hist, length=30, seed=11)
    r2 = ae.build_adaptive_paper(POOLS, hist, length=30, seed=11)
    r3 = ae.build_adaptive_paper(POOLS, hist, length=30, seed=12)
    ids = [p["question_id"] for p in r1["picks"]]
    assert len(ids) == 30 == len(set(ids)) and not (set(ids) & seen) and r1["repeats"] == 0 and r1["short_by"] == 0
    assert sorted(ids) == sorted(p["question_id"] for p in r2["picks"]) and ids != [p["question_id"] for p in r3["picks"]] or set(ids) != {p["question_id"] for p in r3["picks"]}
    sib = ae.siblings()
    assert not any(b in sib.get(a, ()) for a in ids for b in ids if a != b)
    assert all(0.0 < p["predicted_p"] < 1.0 and p["information"] >= 0 for p in r1["picks"])
    assert r1["basis"] == "prior_item_parameters_not_fitted_on_students"


def test_exhausted_pool_flags_repeats_instead_of_failing():
    topic = next(t for t in POOLS if 12 <= len(POOLS[t]) <= 40)
    small = {topic: POOLS[topic]}
    imp = {topic: 1.0}
    rng = random.Random(5)
    hist = answer_history(0.0, [q["question_id"] for q in small[topic][:10]], rng)
    res = ae.build_adaptive_paper(small, hist, length=len(small[topic]), seed=1, importance=imp)
    assert len(res["picks"]) == len(small[topic]) and res["repeats"] == 10
    assert sum(p["repeat"] for p in res["picks"]) == 10
    res2 = ae.build_adaptive_paper(small, hist, length=len(small[topic]) + 5, seed=1, importance=imp)
    assert res2["short_by"] == 5


def test_difficulty_follows_ability():
    rng = random.Random(6)
    means = {}
    for theta in (-1.5, 0.0, 1.5):
        bs = []
        for k in range(12):
            hist = answer_history(theta, rng.sample(list(PARAMS), 90), rng)
            res = ae.build_adaptive_paper(POOLS, hist, length=30, seed=k)
            bs.extend(ae.item_params(p["question_id"], p["tier"])[1] for p in res["picks"])
        means[theta] = float(np.mean(bs))
    assert means[-1.5] < means[0.0] < means[1.5] and means[1.5] - means[-1.5] > 0.8


def test_topic_pool_only_its_topic_level_mix_order_and_hygiene():
    topic = max(POOLS, key=lambda t: len(POOLS[t]))
    pool = POOLS[topic]
    for level in ("basic", "medium", "advanced"):
        res = tp.build_topic_paper(pool, level, length=20, seed=1)
        ids = [p["question_id"] for p in res["picks"]]
        assert len(ids) == 20 == len(set(ids)) and all(p["topic_id"] == topic for p in res["picks"])
        tiers = [tp.TIERS.index(p["tier"]) for p in res["picks"]]
        assert tiers == sorted(tiers)
        target = tp._targets(20, level)
        assert sum(target.values()) == 20 and all(res["tier_mix"].get(t, 0) == target[t] for t in tp.TIERS)
    seen = [q["question_id"] for q in pool[:15]]
    res = tp.build_topic_paper(pool, "medium", 20, seen_order=seen, seed=2)
    assert not ({p["question_id"] for p in res["picks"]} & set(seen)) and res["repeats"] == 0


def test_topic_pool_missing_tier_falls_back_and_repeats_are_flagged():
    topic = next(t for t in POOLS if len(POOLS[t]) >= 25)
    no_basic = [q for q in POOLS[topic] if q["tier"] != "basic"]
    res = tp.build_topic_paper(no_basic, "basic", 20, seed=3)
    assert len(res["picks"]) == 20 and res["tier_mix"].get("basic", 0) == 0
    tiny = POOLS[topic][:8]
    res = tp.build_topic_paper(tiny, "medium", 20, seen_order=[q["question_id"] for q in tiny[:5]], seed=4)
    assert len(res["picks"]) == 8 and res["repeats"] == 5 and res["short_by"] == 12
    assert tp.build_topic_paper([], "basic", 10)["picks"] == []
    summary = tp.pool_summary(POOLS, 20)
    assert len(summary) == len(POOLS) and all(r["questions"] == sum(r["by_tier"].values()) for r in summary)


def test_api_adaptive_topic_and_pool_endpoints():
    Session, db = make_db()
    app = FastAPI()
    app.include_router(router)

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override
    client = TestClient(app)
    r = client.get("/students/S1/adaptive_paper?length=30")
    assert r.status_code == 200
    paper = r.json()
    ids = [q["question_id"] for q in paper]
    fields = set(schemas.QuestionOut.model_fields)
    assert len(ids) == 30 == len(set(ids)) and all("correct_answer" not in q and set(q) <= fields for q in paper)
    if "subject" in fields:
        assert all(q["subject"] for q in paper)
    for q in paper[:20]:
        db.add(TestAttempt(student_id="S1", question_id=q["question_id"], paper_number=1, is_correct=True, time_taken_seconds=60, selected_option="a"))
    db.commit()
    again = [q["question_id"] for q in client.get("/students/S1/adaptive_paper?length=30").json()]
    assert not (set(again) & set(ids[:20]))
    explain = client.get("/students/S1/adaptive_paper/explain").json()
    assert explain["profile"]["answers_used"] == 20 and explain["basis"] == "prior_item_parameters_not_fitted_on_students" and explain["short_by"] == 0
    assert client.get("/students/NOPE/adaptive_paper").status_code == 404
    assert client.get("/students/S1/adaptive_paper?length=2").status_code == 422
    topic = max(POOLS, key=lambda t: len(POOLS[t]))
    t = client.get(f"/students/S1/topic_paper?topic_id={topic}&length=15")
    assert t.status_code == 200 and len(t.json()) == 15
    if "topic_id" in fields:
        assert {q["topic_id"] for q in t.json()} == {topic}
    db.add(StudentTopicState(student_id="S1", topic_id=topic, level="advanced", streak=0, last_3_results=[]))
    db.commit()
    adv = client.get(f"/students/S1/topic_paper?topic_id={topic}&length=20").json()
    if "difficulty" in fields:
        assert Counter(q["difficulty"] for q in adv)["advanced"] >= Counter(q["difficulty"] for q in t.json())["advanced"]
    assert client.get("/students/S1/topic_paper?topic_id=Nope").status_code == 404
    assert client.get("/students/NOPE/topic_paper?topic_id=" + topic).status_code == 404
    summary = client.get("/topics/pool_summary").json()
    assert len(summary) == len(POOLS) and sum(r["questions"] for r in summary) == sum(len(p) for p in POOLS.values())
    assert all(r["subject"] in ("Physics", "Chemistry", "Biology") for r in summary)
    db.close()


def simulate(strategy: str, n_students: int = 80, papers: int = 3, length: int = 30, seed: int = 7) -> dict:
    master = random.Random(seed)
    all_ids = list(PARAMS)
    errs_by_paper = defaultdict(list)
    served_p, served_b, exposure = [], [], Counter()
    for s in range(n_students):
        shown = dict(exposure)
        rng = random.Random(master.randrange(10 ** 9))
        theta_true = rng.gauss(0.0, 1.0)
        history: list[dict] = []
        states = {}
        for paper in range(papers):
            seen = {h["question_id"] for h in history}
            if strategy == "adaptive":
                picks = ae.build_adaptive_paper(POOLS, history, length=length, seed=rng.randrange(10 ** 9), exposure=shown, exposure_students=s)["picks"]
                qids = [p["question_id"] for p in picks]
            elif strategy == "random":
                qids = rng.sample([q for q in all_ids if q not in seen and PARAMS[q][3] in IMPORTANCE], length)
            else:
                alloc = ae.allocate(length, {t: [q for q in pool if q["question_id"] not in seen] for t, pool in POOLS.items()}, {"theta": 0.0, "topic_theta": {}}, {t: IMPORTANCE[t] for t in POOLS})
                qids = []
                for topic, k in alloc.items():
                    level = states[topic].level if topic in states else "basic"
                    order = {"basic": ("basic", "medium", "advanced"), "medium": ("medium", "basic", "advanced"), "advanced": ("advanced", "medium", "basic")}[level]
                    pool = [q for q in POOLS[topic] if q["question_id"] not in seen]
                    pick = []
                    for tier in order:
                        cand = [q for q in pool if q["tier"] == tier and q["question_id"] not in {x["question_id"] for x in pick}]
                        rng.shuffle(cand)
                        pick += cand[: k - len(pick)]
                    qids += [q["question_id"] for q in pick]
            for qid in qids:
                a, b, c, topic, subject, tier = PARAMS[qid]
                p = float(ae.p_correct(theta_true, a, b, c))
                ok = rng.random() < p
                history.append({"question_id": qid, "topic_id": topic, "tier": tier, "is_correct": ok})
                served_p.append(p)
                served_b.append(b)
                exposure[qid] += 1
                if strategy == "rule":
                    st = states.setdefault(topic, StudentTopicState(student_id="x", topic_id=topic, level="basic", streak=0, last_3_results=[]))
                    process_answer(st, ok)
            errs_by_paper[paper].append(ae.student_profile(history)["theta"] - theta_true)
    rmse = {p: float(np.sqrt(np.mean(np.square(e)))) for p, e in errs_by_paper.items()}
    total = n_students * papers * length
    return {"rmse_after_paper": {k + 1: round(v, 3) for k, v in rmse.items()}, "mean_p_served": round(float(np.mean(served_p)), 3), "share_in_zpd_band": round(float(np.mean([0.5 <= x <= 0.8 for x in served_p])), 3), "mean_b_served": round(float(np.mean(served_b)), 3), "max_exposure_rate": round(max(exposure.values()) / n_students, 3), "distinct_items": len(exposure), "questions_served": total}


def test_simulated_students_adaptive_beats_random_and_rule_based():
    res = {s: simulate(s) for s in ("random", "rule", "adaptive")}
    print("SIMULATED:", json.dumps(res))
    ad, rnd, rule = (res[k]["rmse_after_paper"] for k in ("adaptive", "random", "rule"))
    for paper in ad:
        assert ad[paper] < rnd[paper] and ad[paper] < rule[paper], (paper, ad, rnd, rule)
    assert res["adaptive"]["share_in_zpd_band"] > 1.5 * res["random"]["share_in_zpd_band"] > 0
    assert res["adaptive"]["share_in_zpd_band"] > res["rule"]["share_in_zpd_band"]
    assert res["adaptive"]["max_exposure_rate"] < 0.30 and res["adaptive"]["distinct_items"] > 3000

if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print(f"ALL {len(tests)} ADAPTIVE ENGINE TESTS PASSED")
