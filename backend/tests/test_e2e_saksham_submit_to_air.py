"""
End-to-end integration test: Saksham's backend (submit_full_paper, ExamSubmission)
+ ML adaptive/topic endpoints + ML air_estimate.

Run from repo root:
    python backend/tests/test_e2e_saksham_submit_to_air.py
"""
import json
import sys
import uuid
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app import ml_api  # noqa: E402
from app.database import get_db  # noqa: E402
from app.db_models import Base, ExamSubmission, Question, Student, TestAttempt, Topic  # noqa: E402
from app.main import app as main_app  # noqa: E402
from test_adaptive_engine import PARAMS  # noqa: E402

ML_ROOT = ml_api.ML_ROOT
FORMS = json.loads((ML_ROOT / "model" / "assessment_forms.json").read_text(encoding="utf-8"))["forms"]
FORM0 = [q for q in FORMS[0]["question_ids"] if q in PARAMS]


def setup_test_app():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    db = TestingSession()
    topics_seen = set()
    for qid in FORM0:
        row = PARAMS[qid]
        tid = row[3]
        if tid not in topics_seen:
            topics_seen.add(tid)
            db.add(Topic(topic_id=tid, name=tid, subject=row[4] if len(row) > 4 else "Physics"))
    db.commit()

    for qid in FORM0:
        row = PARAMS[qid]
        db.add(Question(
            question_id=qid,
            topic_id=row[3],
            difficulty=row[5] if len(row) > 5 else "basic",
            expected_time_seconds=60,
            text=f"Question {qid}",
            options=["Opt A", "Opt B", "Opt C", "Opt D"],
            correct_answer="a",
        ))
    db.commit()

    db.add(Student(
        student_id="S_TEST_1",
        name="Test Student",
        email="test@example.com",
        password_hash="x",
        onboarded=True,
    ))
    db.commit()

    def override_get_db():
        s = TestingSession()
        try:
            yield s
        finally:
            s.close()

    main_app.dependency_overrides[get_db] = override_get_db
    return TestClient(main_app), db


def test_submit_full_paper_idempotency_and_air_estimate():
    client, db = setup_test_app()
    submission_id = str(uuid.uuid4())

    answers = []
    answered_count = 0
    for i, qid in enumerate(FORM0):
        if i % 5 != 0:
            answers.append({
                "question_id": qid,
                "selected_option": "a",
                "time_spent_ms": 45000,
                "time_taken_seconds": 45,
            })
            answered_count += 1
        else:
            answers.append({
                "question_id": qid,
                "selected_option": None,
                "time_spent_ms": 10000,
                "time_taken_seconds": 10,
            })

    payload = {
        "submission_id": submission_id,
        "paper_number": 1,
        "answers": answers,
    }

    r = client.post("/students/S_TEST_1/papers/submit", json=payload)
    assert r.status_code == 200, f"Submit failed: {r.text}"
    review = r.json()
    assert review["total_questions"] == answered_count
    assert review["score_percent"] == 100.0

    sub_row = db.query(ExamSubmission).filter_by(submission_id=submission_id).first()
    assert sub_row is not None and len(sub_row.responses) == len(FORM0)

    attempts = db.query(TestAttempt).filter_by(student_id="S_TEST_1").all()
    assert len(attempts) == answered_count

    r_retry = client.post("/students/S_TEST_1/papers/submit", json=payload)
    assert r_retry.status_code == 200 and r_retry.json() == review
    assert db.query(TestAttempt).filter_by(student_id="S_TEST_1").count() == answered_count

    r_air = client.get("/students/S_TEST_1/air_estimate")
    assert r_air.status_code == 200, f"air_estimate failed: {r_air.text}"
    air_rep = r_air.json()
    assert air_rep["status"] == "ok"
    assert air_rep["request"]["attempt_rows"] == answered_count
    assert air_rep["air"]["estimate"] >= 1
    print(f"[PASS] test_submit_full_paper_idempotency_and_air_estimate (AIR={air_rep['air']['estimate']}, marks={air_rep['scores']['raw_marks_this_attempt']}/720)")
    db.close()


def test_submit_full_paper_case_insensitive_answer_key():
    client, db = setup_test_app()
    q_id = FORM0[0]
    q = db.query(Question).filter_by(question_id=q_id).first()
    q.correct_answer = "A"
    db.commit()

    payload = {
        "submission_id": str(uuid.uuid4()),
        "paper_number": 2,
        "answers": [{
            "question_id": q_id,
            "selected_option": "a",
            "time_spent_ms": 30000,
            "time_taken_seconds": 30,
        }],
    }
    r = client.post("/students/S_TEST_1/papers/submit", json=payload)
    assert r.status_code == 200, r.text
    att = db.query(TestAttempt).filter_by(
        student_id="S_TEST_1",
        question_id=q_id,
        paper_number=r.json()["paper_number"],
    ).first()
    assert att is not None and att.is_correct is True, "Uppercase correct_answer='A' must match 'a'"
    print("[PASS] test_submit_full_paper_case_insensitive_answer_key")
    db.close()


def test_adaptive_and_topic_papers_submit_through_full_paper_endpoint():
    client, db = setup_test_app()

    # 1. Adaptive paper -> submit via Saksham's /papers/submit
    r_adapt = client.get("/students/S_TEST_1/adaptive_paper?length=15")
    assert r_adapt.status_code == 200, r_adapt.text
    adapt_qs = r_adapt.json()
    assert len(adapt_qs) == 15
    assert all(q.get("subject") for q in adapt_qs), "Adaptive paper questions must include subject for ExamScreen tabs"

    r_sub = client.post("/students/S_TEST_1/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 1,
        "answers": [
            {"question_id": q["question_id"], "selected_option": "a", "time_spent_ms": 20000}
            for q in adapt_qs
        ],
    })
    assert r_sub.status_code == 200, r_sub.text
    assert r_sub.json()["total_questions"] == 15

    # 2. Topic paper -> submit via Saksham's /papers/submit
    topic_id = adapt_qs[0]["topic_id"]
    r_topic = client.get("/students/S_TEST_1/topic_paper", params={"topic_id": topic_id, "length": 5})
    assert r_topic.status_code == 200, r_topic.text
    topic_qs = r_topic.json()
    assert len(topic_qs) >= 1

    r_sub2 = client.post("/students/S_TEST_1/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 2,
        "answers": [
            {"question_id": q["question_id"], "selected_option": "a", "time_spent_ms": 15000}
            for q in topic_qs
        ],
    })
    assert r_sub2.status_code == 200, r_sub2.text
    assert r_sub2.json()["paper_number"] >= 2
    print("[PASS] test_adaptive_and_topic_papers_submit_through_full_paper_endpoint")
    db.close()


if __name__ == "__main__":
    test_submit_full_paper_idempotency_and_air_estimate()
    test_submit_full_paper_case_insensitive_answer_key()
    test_adaptive_and_topic_papers_submit_through_full_paper_endpoint()
    print("\nALL 3 E2E SAKSHAM <-> ML MERGE TESTS PASSED!")
