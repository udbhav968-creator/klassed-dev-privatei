"""
Regression tests for the fixes made after the 1 Dec 2026 audit of main (d25f00e):

- answers for a student that does not exist are rejected (404)
- a topic climbs at most one tier per paper submission (medium is not skipped)
- topic-wise practice serves a remedial (mostly basic) mix after a failed topic test
- the AIR shows only a range when the difficulty-label assumptions disagree
- startup uses a lifespan handler, not the deprecated on_event
- a failed topic steps down one tier per paper (hard -> medium -> basic)
- student routes need that student's own signed token
- the three backend-served models are in the provenance registry
- the shipped database holds no student accounts
- an unusual answer pattern (raw score far from the estimate) shows only a range
- the initial assessment serves one of the ML package's equated forms

Run from repo root:
    python -m pytest backend/tests/test_audit_fixes.py
"""
import random
import shutil
import sqlite3
import sys
import tempfile
import uuid
from collections import Counter
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from app.database import get_db  # noqa: E402
from app.main import app  # noqa: E402

SHIPPED_DB = BACKEND / "klassed.db"


@pytest.fixture(autouse=True)
def _restore_overrides():
    saved = dict(app.dependency_overrides)
    yield
    app.dependency_overrides.clear()
    app.dependency_overrides.update(saved)


def _client():
    tmp = Path(tempfile.mkdtemp()) / "klassed.db"
    shutil.copy(SHIPPED_DB, tmp)
    engine = create_engine(f"sqlite:///{tmp}", connect_args={"check_same_thread": False})
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override
    return TestClient(app), sqlite3.connect(tmp)


def _student(client, onboard=True):
    sid = client.post("/auth/signup", json={"name": "T", "email": f"t{uuid.uuid4().hex[:8]}@example.com", "password": "Str0ng!pass"}).json()["student_id"]
    if onboard:
        client.post(f"/students/{sid}/onboarding", json={"class_level": "12", "target_neet_year": 2027})
    return sid


def _wrong(key, qid):
    return next(o for o in "abcd" if o != key[qid])


def test_unknown_student_is_rejected():
    client, db = _client()
    qid = db.execute("select question_id from questions limit 1").fetchone()[0]
    r = client.post("/submit_attempt", json={"student_id": "ghost-1", "question_id": qid, "paper_number": 1, "selected_option": "a", "time_taken_seconds": 5})
    assert r.status_code == 404
    r = client.post("/students/ghost-1/papers/submit", json={"submission_id": str(uuid.uuid4()), "paper_number": 1, "answers": [{"question_id": qid, "selected_option": "a", "time_taken_seconds": 5}]})
    assert r.status_code == 404
    assert db.execute("select count(*) from test_attempts where student_id='ghost-1'").fetchone()[0] == 0


def test_topic_climbs_at_most_one_tier_per_paper():
    client, db = _client()
    key = {q: (a or "").lower() for q, a in db.execute("select question_id, correct_answer from questions")}
    topic = dict(db.execute("select question_id, topic_id from questions"))
    sid = _student(client)
    ia = [q["question_id"] for q in client.get(f"/students/{sid}/initial-assessment").json()["questions"]]
    client.post(f"/students/{sid}/initial-assessment/submit", json={"answers": [{"question_id": q, "selected_option": _wrong(key, q), "time_taken_seconds": 30} for q in ia]})
    paper = [q["question_id"] for q in client.get(f"/students/{sid}/next_paper").json()]
    per_topic = Counter(topic[q] for q in paper)
    focus = max(per_topic, key=per_topic.get)
    assert per_topic[focus] >= 6
    answers = [{"question_id": q, "selected_option": key[q] if topic[q] == focus else _wrong(key, q), "time_taken_seconds": 40} for q in paper]
    r = client.post(f"/students/{sid}/papers/submit", json={"submission_id": str(uuid.uuid4()), "paper_number": 2, "answers": answers})
    assert r.status_code == 200
    level = {s["topic_id"]: s["level"] for s in client.get(f"/students/{sid}/state").json()}[focus]
    assert level == "medium"
    tiers = dict(db.execute("select question_id, difficulty from questions"))
    nxt = [q["question_id"] for q in client.get(f"/students/{sid}/next_paper").json()]
    assert {tiers[q] for q in nxt if topic[q] == focus} == {"medium"}


def test_topic_practice_goes_remedial_after_a_failed_test():
    client, db = _client()
    key = {q: (a or "").lower() for q, a in db.execute("select question_id, correct_answer from questions")}
    tiers = dict(db.execute("select question_id, difficulty from questions"))
    topic = db.execute("select topic_id from questions group by topic_id order by count(*) desc limit 1").fetchone()[0]
    sid = _student(client, onboard=False)
    first = [q["question_id"] for q in client.get(f"/students/{sid}/topic_paper?topic_id={topic}&length=10").json()]
    mix_first = Counter(tiers[q] for q in first)
    client.post(f"/students/{sid}/papers/submit", json={"submission_id": str(uuid.uuid4()), "paper_number": 1, "answers": [{"question_id": q, "selected_option": _wrong(key, q), "time_taken_seconds": 30} for q in first]})
    second = [q["question_id"] for q in client.get(f"/students/{sid}/topic_paper?topic_id={topic}&length=10").json()]
    mix_second = Counter(tiers[q] for q in second)
    assert mix_second["basic"] >= 9 and mix_second["basic"] > mix_first["basic"]
    assert not set(first) & set(second)


def test_air_shows_range_only_when_label_assumptions_disagree():
    client, db = _client()
    key = {q: (a or "").lower() for q, a in db.execute("select question_id, correct_answer from questions")}
    out = {}
    for share in (0.5, 1.0):
        sid = _student(client)
        qs = [q["question_id"] for q in client.get(f"/students/{sid}/initial-assessment").json()["questions"]]
        right = set(random.Random(50).sample(qs, int(round(share * len(qs)))))
        client.post(f"/students/{sid}/initial-assessment/submit", json={"answers": [{"question_id": q, "selected_option": key[q] if q in right else _wrong(key, q), "time_taken_seconds": 40} for q in qs]})
        out[share] = client.get(f"/students/{sid}/air_estimate").json()["air"]["display"]
    mid = out[0.5]
    assert mid["mode"] == "range_only" and mid["confidence"] == "low"
    assert mid["label_spread_marks"] > 40
    lo, hi = mid["marks_range_all_label_assumptions"]
    assert lo < hi and mid["rank_range_all_label_assumptions"][0] < mid["rank_range_all_label_assumptions"][1]
    assert out[1.0]["mode"] == "point"


def test_startup_uses_lifespan_not_on_event():
    assert app.router.on_startup == []
    source = (BACKEND / "app" / "main.py").read_text(encoding="utf-8")
    assert "on_event" not in source and "lifespan=lifespan" in source


def test_backend_models_are_in_the_provenance_registry():
    client, _ = _client()
    prov = client.get("/mlops/model_provenance").json()
    ids = {m["id"] for m in prov["models"]}
    assert {"taxonomy_v2", "deep_taxonomy", "ncert_rag_v2"} <= ids
    assert prov["passed"] and prov["problems"] == []


def test_shipped_database_holds_no_student_accounts():
    db = sqlite3.connect(SHIPPED_DB)
    for table in ("students", "test_attempts", "student_topic_state", "initial_assessments", "exam_submissions", "serving_logs"):
        assert db.execute(f"select count(*) from {table}").fetchone()[0] == 0, table
    assert db.execute("select count(*) from questions").fetchone()[0] == 2350


def test_hard_fail_steps_down_one_tier_per_paper():
    client, db = _client()
    key = {q: (a or "").lower() for q, a in db.execute("select question_id, correct_answer from questions")}
    topic = dict(db.execute("select question_id, topic_id from questions"))
    tiers = dict(db.execute("select question_id, difficulty from questions"))
    sid = _student(client)
    ia = [q["question_id"] for q in client.get(f"/students/{sid}/initial-assessment").json()["questions"]]
    focus = Counter(topic[q] for q in ia).most_common(1)[0][0]

    def submit(qids, focus_right, n):
        ans = [{"question_id": q, "selected_option": key[q] if (topic[q] == focus) == focus_right else _wrong(key, q), "time_taken_seconds": 40} for q in qids]
        return client.post(f"/students/{sid}/papers/submit", json={"submission_id": str(uuid.uuid4()), "paper_number": n, "answers": ans})

    def level():
        return {s["topic_id"]: s["level"] for s in client.get(f"/students/{sid}/state").json()}[focus]

    client.post(f"/students/{sid}/initial-assessment/submit", json={"answers": [{"question_id": q, "selected_option": key[q] if topic[q] == focus else _wrong(key, q), "time_taken_seconds": 40} for q in ia]})
    seen_levels = [level()]
    for n, right in ((2, True), (3, False), (4, False)):
        paper = [q["question_id"] for q in client.get(f"/students/{sid}/next_paper").json()]
        served = {tiers[q] for q in paper if topic[q] == focus}
        assert submit(paper, right, n).status_code == 200
        seen_levels.append((sorted(served), level()))
    assert seen_levels[0] == "medium"
    assert seen_levels[1] == (["medium"], "advanced")
    assert seen_levels[2] == (["advanced"], "medium")
    assert seen_levels[3] == (["medium"], "basic")


def test_student_routes_require_their_own_token(monkeypatch):
    monkeypatch.setenv("KLASSED_REQUIRE_AUTH", "1")
    client, db = _client()
    a = client.post("/auth/signup", json={"name": "Ana", "email": f"a{uuid.uuid4().hex[:8]}@example.com", "password": "Str0ng!pass"}).json()
    b = client.post("/auth/signup", json={"name": "Ben", "email": f"b{uuid.uuid4().hex[:8]}@example.com", "password": "Str0ng!pass"}).json()
    assert a["access_token"] and "password" not in str(a).lower()
    own = {"Authorization": f"Bearer {a['access_token']}"}
    other = {"Authorization": f"Bearer {b['access_token']}"}
    assert client.get(f"/students/{a['student_id']}/state").status_code == 401
    assert client.get(f"/students/{a['student_id']}/state", headers=other).status_code == 401
    assert client.get(f"/students/{a['student_id']}/state", headers=own).status_code == 200
    assert client.get(f"/students/{a['student_id']}/air_estimate", headers=other).status_code == 401
    tampered = {"Authorization": "Bearer " + a["access_token"][:-2] + "xx"}
    assert client.get(f"/students/{a['student_id']}/state", headers=tampered).status_code == 401
    qid = db.execute("select question_id from questions limit 1").fetchone()[0]
    body = {"student_id": a["student_id"], "question_id": qid, "paper_number": 1, "selected_option": "a", "time_taken_seconds": 5}
    assert client.post("/submit_attempt", json=body, headers=other).status_code == 401
    assert client.post("/submit_attempt", json=body, headers=own).status_code == 200
    login = client.post("/auth/login", json={"email": a["email"], "password": "Str0ng!pass"}).json()
    assert client.get(f"/students/{a['student_id']}", headers={"Authorization": f"Bearer {login['access_token']}"}).status_code == 200
    assert client.options(f"/students/{a['student_id']}/state", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"}).status_code == 200


def test_expired_token_is_rejected(monkeypatch):
    monkeypatch.setenv("KLASSED_REQUIRE_AUTH", "1")
    from app.access_tokens import issue_token, student_from_token
    assert student_from_token(issue_token("S1")) == "S1"
    assert student_from_token(issue_token("S1", ttl_days=-1)) is None
    assert student_from_token("garbage") is None


def test_unusual_answer_pattern_shows_range_only():
    client, db = _client()
    key = {q: (a or "").lower() for q, a in db.execute("select question_id, correct_answer from questions")}
    subject = dict(db.execute("select q.question_id, t.subject from questions q join topics t on q.topic_id = t.topic_id"))
    sid = _student(client)
    qs = [q["question_id"] for q in client.get(f"/students/{sid}/initial-assessment").json()["questions"]]
    answers = [{"question_id": q, "selected_option": key[q] if subject[q] != "Biology" else _wrong(key, q), "time_taken_seconds": 40} for q in qs]
    client.post(f"/students/{sid}/initial-assessment/submit", json={"answers": answers})
    display = client.get(f"/students/{sid}/air_estimate").json()["air"]["display"]
    assert display["mode"] == "range_only"
    assert display["raw_vs_equated_gap_marks"] > 120
    assert display["marks_range_all_label_assumptions"][1] >= 260


def test_initial_assessment_uses_an_equated_form():
    import json as _json
    client, db = _client()
    forms = _json.loads((BACKEND.parent / "ml" / "model" / "assessment_forms.json").read_text(encoding="utf-8"))["forms"]
    form_ids = [set(f["question_ids"]) for f in forms]
    sid = _student(client)
    qs = [q["question_id"] for q in client.get(f"/students/{sid}/initial-assessment").json()["questions"]]
    assert len(qs) == 180 == len(set(qs))
    assert max(len(set(qs) & f) for f in form_ids) >= 170
    again = [q["question_id"] for q in client.get(f"/students/{sid}/initial-assessment").json()["questions"]]
    assert again == qs
