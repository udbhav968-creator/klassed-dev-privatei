"""
Tests for the ML endpoints (marks / rank estimate and model provenance) on the lead's backend.

Run from the repo root:   python backend/tests/test_ml_integration.py
Needs the repo's ml/ folder and numpy. Students are SIMULATED (their answers follow the ML item parameters),
so these tests check the wiring and the behaviour, not accuracy on real students.
"""
import os as _os_auth
_os_auth.environ.setdefault("KLASSED_REQUIRE_AUTH", "0")  # token checks are covered in test_audit_fixes.py
import json
import random
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import ml_api  # noqa: E402
from app.adaptive_api import router  # noqa: E402
from app.database import get_db  # noqa: E402
from app.db_models import Student, TestAttempt  # noqa: E402
from test_adaptive_engine import PARAMS, make_db  # noqa: E402

ML_ROOT = ml_api.ML_ROOT
sys.path.insert(0, str(ML_ROOT))
import numpy as np  # noqa: E402
from model.student_profile_initializer import _bank_by_id, _p_correct  # noqa: E402

BANK = _bank_by_id("unified")
FORMS = json.loads((ML_ROOT / "model" / "assessment_forms.json").read_text(encoding="utf-8"))["forms"]
FORM0 = [q for q in FORMS[0]["question_ids"] if q in PARAMS]


def client_and_db():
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
    return TestClient(app), db


def add_student(db, sid):
    if db.query(Student).filter_by(student_id=sid).first():
        return
    db.add(Student(student_id=sid, name=sid, email=f"{sid.lower()}@example.com", password_hash="x", onboarded=True))
    db.commit()


def add_attempts(db, sid, paper, qids, theta, seed, repeat=1):
    rng = random.Random(seed)
    for q in qids:
        ok = rng.random() < float(_p_correct(np.array(theta), BANK[q]))
        for _ in range(repeat):
            db.add(TestAttempt(student_id=sid, question_id=q, paper_number=paper, is_correct=ok, time_taken_seconds=60, selected_option="a"))
    db.commit()


def test_no_attempts_gives_no_rank_and_unknown_student_is_404():
    c, db = client_and_db()
    add_student(db, "S1")
    r = c.get("/students/S1/air_estimate")
    assert r.status_code == 200 and r.json()["status"] == "no_scored_responses" and r.json()["air"] is None
    assert c.get("/students/NOPE/air_estimate").status_code == 404
    db.close()


def test_full_assessment_gives_marks_rank_reliability_and_sensitivity():
    c, db = client_and_db()
    add_student(db, "S1")
    add_attempts(db, "S1", 7, FORM0, 0.6, 1)
    rep = c.get("/students/S1/air_estimate").json()
    assert rep["status"] == "ok" and rep["evidence"]["scope"] == "full_mock"
    assert rep["request"] == {"scope": "latest", "paper_number": 7, "attempt_rows": len(FORM0)}
    a = rep["air"]
    assert 1 <= a["range_90"][0] <= a["estimate"] <= a["range_90"][1] and a["display"]["estimate"] > 0
    assert a["range_if_assumptions_wrong"][0] <= a["range_90"][0] and a["range_if_assumptions_wrong"][1] >= a["range_90"][1]
    assert rep["reliability"]["basis"] == "prior_based_no_real_student_calibration" and "Indicative" in rep["reliability"]["statement"]
    assert set(rep["sensitivity"]["difficulty_labels"]) == {"v21_labels", "labels_uninformative"}
    assert rep["chapter_wise"] and rep["focus_chapters"] and rep["scores"]["raw_marks_this_attempt"] <= 720
    db.close()


def test_scope_paper_number_validation_and_syllabus_modes():
    c, db = client_and_db()
    add_student(db, "S1")
    add_attempts(db, "S1", 1, FORM0, 0.2, 2)
    base = c.get("/students/S1/air_estimate").json()
    assert c.get("/students/S1/air_estimate?scope=all").json()["scores"] == base["scores"]
    assert c.get("/students/S1/air_estimate?paper_number=1").json()["request"]["scope"] == "paper"
    assert c.get("/students/S1/air_estimate?paper_number=99").status_code == 404
    assert c.get("/students/S1/air_estimate?scope=weird").status_code == 422
    assert c.get("/students/S1/air_estimate?syllabus_mode=bogus").status_code == 422
    red = c.get("/students/S1/air_estimate?syllabus_mode=nmc_reduced").json()
    assert red["syllabus_mode"] == "nmc_reduced" and red["air"]["estimate"] == base["air"]["estimate"]
    db.close()


def test_chapter_test_borrows_history_and_retried_submissions_count_once():
    c, db = client_and_db()
    add_student(db, "S1")
    add_attempts(db, "S1", 1, FORM0, 0.5, 3)
    chapter = BANK[FORM0[0]]["chapter"]
    ids = [q for q in FORM0 if BANK[q]["chapter"] == chapter][:5]
    add_attempts(db, "S1", 2, ids, 0.5, 4)
    rep = c.get("/students/S1/air_estimate").json()
    assert rep["request"]["paper_number"] == 2 and rep["status"] == "ok" and rep["evidence"]["source"] == "attempt_plus_history"
    c2, db2 = client_and_db()
    add_student(db2, "S2")
    add_attempts(db2, "S2", 1, FORM0, 0.5, 3)
    twice = c2.get("/students/S2/air_estimate").json()
    c3, db3 = client_and_db()
    add_student(db3, "S3")
    add_attempts(db3, "S3", 1, FORM0, 0.5, 3, repeat=2)
    dup = c3.get("/students/S3/air_estimate").json()
    assert dup["scores"] == twice["scores"] and dup["air"]["estimate"] == twice["air"]["estimate"] and dup["data_hygiene"]["duplicate_responses_dropped"] == len(FORM0)
    for d in (db, db2, db3):
        d.close()


def test_provenance_endpoint_is_honest_and_consistent():
    c, db = client_and_db()
    prov = c.get("/mlops/model_provenance").json()
    assert prov["passed"] and prov["problems"] == [] and len(prov["models"]) >= 15
    by_id = {m["id"]: m for m in prov["models"]}
    assert by_id["irt_items_pyq"]["basis"] == "hand_designed_prior" and by_id["bkt"]["basis"] == "hand_designed_prior"
    assert all(m["validated_on_real_students"] is False for m in prov["models"]) or prov["real_student_attempts"] > 0
    paper = c.get("/students/NOPE/adaptive_paper")
    assert paper.status_code == 404
    db.close()


def test_missing_ml_folder_gives_503_not_a_crash():
    c, db = client_and_db()
    add_student(db, "S1")
    saved_root, saved_path, saved_mods = ml_api.ML_ROOT, list(sys.path), {k: v for k, v in sys.modules.items() if k == "model" or k.startswith("model.")}
    try:
        for k in saved_mods:
            del sys.modules[k]
        sys.path[:] = [p for p in sys.path if Path(p).resolve() != saved_root.resolve()]
        ml_api.ML_ROOT = Path("/nonexistent_ml_folder")
        r = c.get("/students/S1/air_estimate")
        assert r.status_code == 503 and "ML package unavailable" in r.json()["detail"]
        assert c.get("/mlops/model_provenance").status_code == 503
    finally:
        ml_api.ML_ROOT = saved_root
        sys.path[:] = saved_path
        sys.modules.update(saved_mods)
    assert c.get("/students/S1/air_estimate").status_code == 200
    db.close()


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print(f"ALL {len(tests)} ML INTEGRATION TESTS PASSED")
