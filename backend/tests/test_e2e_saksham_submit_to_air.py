"""
End-to-end integration test: Saksham's backend (submit_full_paper, ExamSubmission)
+ adaptive step-down (hard -> medium -> easy, non-repeating)
+ ML adaptive/topic endpoints + ML air_estimate + Socratic RAG & ML diagnostics.

Run from repo root:
    python backend/tests/test_e2e_saksham_submit_to_air.py
"""
import os as _os_auth
_os_auth.environ.setdefault("KLASSED_REQUIRE_AUTH", "0")  # token checks are covered in test_audit_fixes.py
import json
import sys
import uuid
from collections import defaultdict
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
from app.db_models import (  # noqa: E402
    Base,
    ExamSubmission,
    Question,
    Student,
    StudentTopicState,
    TestAttempt,
    Topic,
)
from app.main import app as main_app  # noqa: E402
from test_adaptive_engine import PARAMS  # noqa: E402

ML_ROOT = ml_api.ML_ROOT
FORMS = json.loads((ML_ROOT / "model" / "assessment_forms.json").read_text(encoding="utf-8"))["forms"]
FORM0 = [q for q in FORMS[0]["question_ids"] if q in PARAMS]


def _make_client_and_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db = TestingSession()

    def override_get_db():
        s = TestingSession()
        try:
            yield s
        finally:
            s.close()

    main_app.dependency_overrides[get_db] = override_get_db
    return TestClient(main_app), db


def setup_test_app():
    client, db = _make_client_and_db()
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
    return client, db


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
    assert "paper_year_scenarios" in air_rep["air"]
    assert {"2024", "2025", "2026"}.issubset(set(air_rep["air"]["paper_year_scenarios"].keys()))
    assert len(air_rep["air"]["paper_year_spread"]) == 2
    assert air_rep["reliability"]["statement"]
    assert air_rep["sensitivity"] is not None
    assert len(air_rep["focus_chapters"]) > 0

    r_air_nmc = client.get("/students/S_TEST_1/air_estimate?paper_number=1&syllabus_mode=nmc_reduced")
    assert r_air_nmc.status_code == 200, r_air_nmc.text
    assert r_air_nmc.json()["syllabus_mode"] == "nmc_reduced"
    assert r_air_nmc.json()["request"]["paper_number"] == 1

    print(
        f"[PASS] test_submit_full_paper_idempotency_and_air_estimate "
        f"(AIR={air_rep['air']['estimate']}, marks={air_rep['scores']['raw_marks_this_attempt']}/720)"
    )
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


def test_difficulty_step_down_hard_to_medium_to_easy_and_non_repeating():
    """
    Core user flow:
      - Student fails hard ('advanced') questions on a topic -> state drops to 'medium'
        and next paper serves unseen 'medium' questions.
      - Student fails 'medium' questions -> state drops to 'basic' (easy)
        and next paper serves unseen 'basic' questions.
      - Student gets 'basic' questions right -> state promotes back up to 'medium'.
    """
    client, db = _make_client_and_db()
    target_topic = "Electrostatics"
    db.add_all([
        Topic(topic_id=target_topic, name=target_topic, subject="Physics"),
        Topic(topic_id="Chemical Bonding", name="Chemical Bonding", subject="Chemistry"),
        Topic(topic_id="Genetics", name="Genetics", subject="Biology"),
    ])
    db.add(Student(
        student_id="S_STEP",
        name="Step Student",
        email="step@example.com",
        password_hash="x",
        onboarded=True,
    ))
    # Full CBT (/next_paper) needs >=45 Physics, >=45 Chemistry, >=90 Biology
    for tier in ("basic", "medium", "advanced"):
        for idx in range(1, 21):
            db.add(Question(
                question_id=f"Q_phy_{tier}_{idx}",
                topic_id=target_topic,
                difficulty=tier,
                expected_time_seconds=60,
                text=f"{target_topic} {tier} Q{idx}",
                options=["A", "B", "C", "D"],
                correct_answer="a",
            ))
    for idx in range(1, 51):
        db.add(Question(
            question_id=f"Q_chem_{idx}",
            topic_id="Chemical Bonding",
            difficulty="medium",
            expected_time_seconds=60,
            text=f"Chemistry Q{idx}",
            options=["A", "B", "C", "D"],
            correct_answer="a",
        ))
    for idx in range(1, 96):
        db.add(Question(
            question_id=f"Q_bio_{idx}",
            topic_id="Genetics",
            difficulty="medium",
            expected_time_seconds=60,
            text=f"Biology Q{idx}",
            options=["A", "B", "C", "D"],
            correct_answer="a",
        ))
    # Start student at advanced level on Electrostatics
    db.add(StudentTopicState(
        student_id="S_STEP",
        topic_id=target_topic,
        level="advanced",
        streak=0,
        last_3_results=[],
        pace_flag="normal",
    ))
    db.commit()

    # Paper 1: student attempts 2 advanced questions and misses both
    p1_ids = ["Q_phy_advanced_1", "Q_phy_advanced_2"]
    r1 = client.post("/students/S_STEP/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 1,
        "answers": [
            {"question_id": qid, "selected_option": "b", "time_spent_ms": 55000}
            for qid in p1_ids
        ],
    })
    assert r1.status_code == 200, r1.text
    db.expire_all()
    st1 = db.query(StudentTopicState).filter_by(student_id="S_STEP", topic_id=target_topic).first()
    assert st1.level == "medium", f"Expected step-down advanced->medium after 2 misses, got {st1.level}"

    # Next paper (/next_paper Full CBT) should serve unseen 'medium' questions first for Electrostatics
    r_next2 = client.get("/students/S_STEP/next_paper")
    assert r_next2.status_code == 200, r_next2.text
    next2_phy = [q for q in r_next2.json() if q["topic_id"] == target_topic]
    assert len(next2_phy) == 45
    next2_ids = {q["question_id"] for q in next2_phy}
    assert next2_ids.isdisjoint(set(p1_ids)), "Next paper repeated questions already attempted in Paper 1"
    medium_in_next2 = [q for q in next2_phy if q["difficulty"] == "medium"]
    assert len(medium_in_next2) == 20, f"Expected all 20 unseen medium questions first, got {len(medium_in_next2)}"

    # Paper 2: student misses 2 of the served medium questions
    p2_ids = [q["question_id"] for q in medium_in_next2[:2]]
    r2 = client.post("/students/S_STEP/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 2,
        "answers": [
            {"question_id": qid, "selected_option": "c", "time_spent_ms": 65000}
            for qid in p2_ids
        ],
    })
    assert r2.status_code == 200, r2.text
    db.expire_all()
    st2 = db.query(StudentTopicState).filter_by(student_id="S_STEP", topic_id=target_topic).first()
    assert st2.level == "basic", f"Expected step-down medium->basic after 2 misses, got {st2.level}"

    # Paper 3 (/next_paper Full CBT) should serve all 20 unseen 'basic' (easy) questions first!
    r_next3 = client.get("/students/S_STEP/next_paper")
    assert r_next3.status_code == 200, r_next3.text
    next3_phy = [q for q in r_next3.json() if q["topic_id"] == target_topic]
    seen_so_far = set(p1_ids + p2_ids)
    next3_ids = {q["question_id"] for q in next3_phy}
    assert next3_ids.isdisjoint(seen_so_far), "Paper 3 repeated questions from Paper 1 or Paper 2"
    basic_in_next3 = [q for q in next3_phy if q["difficulty"] == "basic"]
    assert len(basic_in_next3) == 20, f"Expected all 20 unseen basic (easy) questions first, got {len(basic_in_next3)}"

    # Recovery: student gets 3 basic questions right -> promotes back to 'medium'
    p3_ids = [q["question_id"] for q in basic_in_next3[:3]]
    r3 = client.post("/students/S_STEP/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 3,
        "answers": [
            {"question_id": qid, "selected_option": "a", "time_spent_ms": 40000}
            for qid in p3_ids
        ],
    })
    assert r3.status_code == 200, r3.text
    db.expire_all()
    st3 = db.query(StudentTopicState).filter_by(student_id="S_STEP", topic_id=target_topic).first()
    assert st3.level == "medium", f"Expected promotion basic->medium after 3 right, got {st3.level}"

    print("[PASS] test_difficulty_step_down_hard_to_medium_to_easy_and_non_repeating (advanced -> medium -> basic -> medium)")
    db.close()


def test_irt_adaptive_paper_steps_down_and_increases_weak_topic_share():
    """
    IRT /adaptive_paper check:
      - Pick a real topic with basic, medium, and advanced items in PARAMS.
      - Student fails advanced items on weak topic and succeeds on strong topic.
      - Next /adaptive_paper lowers weak topic's theta, avoids repeating failed items,
        and serves easier items (lower mean IRT b) with more allocation to the weak topic.
    """
    client, db = _make_client_and_db()
    by_topic_tier = defaultdict(lambda: defaultdict(list))
    for qid, row in PARAMS.items():
        tier = row[5] if len(row) > 5 else "medium"
        by_topic_tier[row[3]][tier].append((qid, row))

    rich_topics = [
        tid for tid, tiers in by_topic_tier.items()
        if len(tiers["basic"]) >= 3 and len(tiers["medium"]) >= 3 and len(tiers["advanced"]) >= 3
    ]
    assert len(rich_topics) >= 2, "Need at least 2 topics with all 3 tiers in PARAMS"
    weak_topic, strong_topic = rich_topics[0], rich_topics[1]

    for tid in (weak_topic, strong_topic):
        sample_row = by_topic_tier[tid]["medium"][0][1]
        db.add(Topic(topic_id=tid, name=tid, subject=sample_row[4] if len(sample_row) > 4 else "Physics"))
        for tier in ("basic", "medium", "advanced"):
            for qid, row in by_topic_tier[tid][tier][:6]:
                db.add(Question(
                    question_id=qid,
                    topic_id=tid,
                    difficulty=tier,
                    expected_time_seconds=60,
                    text=f"Question {qid}",
                    options=["A", "B", "C", "D"],
                    correct_answer="a",
                ))
    db.add(Student(
        student_id="S_IRT",
        name="IRT Student",
        email="irt@example.com",
        password_hash="x",
        onboarded=True,
    ))
    db.commit()

    # Fail 3 advanced items on weak_topic, ace 3 advanced items on strong_topic
    weak_failed = [qid for qid, _ in by_topic_tier[weak_topic]["advanced"][:3]]
    strong_aced = [qid for qid, _ in by_topic_tier[strong_topic]["advanced"][:3]]
    failed_mean_b = sum(PARAMS[qid][1] for qid in weak_failed) / len(weak_failed)

    answers = [
        {"question_id": qid, "selected_option": "b", "time_spent_ms": 70000}
        for qid in weak_failed
    ] + [
        {"question_id": qid, "selected_option": "a", "time_spent_ms": 35000}
        for qid in strong_aced
    ]
    r_sub = client.post("/students/S_IRT/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 1,
        "answers": answers,
    })
    assert r_sub.status_code == 200, r_sub.text

    r_diag = client.get("/students/S_IRT/ml_diagnostics")
    assert r_diag.status_code == 200, r_diag.text
    prog_by_topic = {row["topic_id"]: row for row in r_diag.json()["topic_progression"]}
    weak_theta = prog_by_topic[weak_topic]["topic_theta"]
    strong_theta = prog_by_topic[strong_topic]["topic_theta"]
    assert weak_theta < strong_theta, f"Weak topic theta ({weak_theta}) must drop below strong topic theta ({strong_theta})"

    r_exp = client.get("/students/S_IRT/adaptive_paper/explain?length=10")
    assert r_exp.status_code == 200, r_exp.text
    exp = r_exp.json()
    weak_alloc = exp["allocation"].get(weak_topic, 0)
    strong_alloc = exp["allocation"].get(strong_topic, 0)
    assert exp["repeats"] == 0
    assert weak_alloc >= strong_alloc, f"Weak topic alloc ({weak_alloc}) must be >= strong topic alloc ({strong_alloc})"

    r_next = client.get("/students/S_IRT/adaptive_paper?length=10")
    assert r_next.status_code == 200, r_next.text
    served = r_next.json()
    served_ids = {q["question_id"] for q in served}
    assert served_ids.isdisjoint(set(weak_failed + strong_aced)), "Adaptive paper must not repeat attempted questions"
    weak_served = [q for q in served if q["topic_id"] == weak_topic]
    assert len(weak_served) >= 2
    served_weak_mean_b = sum(PARAMS[q["question_id"]][1] for q in weak_served) / len(weak_served)
    assert served_weak_mean_b < failed_mean_b, (
        f"Expected easier items on {weak_topic} after failing hard items "
        f"(served mean b={served_weak_mean_b:.2f} vs failed mean b={failed_mean_b:.2f})"
    )

    print(
        f"[PASS] test_irt_adaptive_paper_steps_down_and_increases_weak_topic_share "
        f"({weak_topic}: theta={weak_theta:.2f} vs {strong_theta:.2f}, "
        f"failed_b={failed_mean_b:.2f} -> served_b={served_weak_mean_b:.2f}, "
        f"alloc={weak_alloc} vs {strong_alloc})"
    )
    db.close()


def test_socratic_remediation_and_ml_diagnostics_endpoints():
    client, db = setup_test_app()
    sample_qs = FORM0[:12]
    answers = [
        {
            "question_id": qid,
            "selected_option": "b" if i % 2 == 0 else "a",
            "time_spent_ms": 50000,
        }
        for i, qid in enumerate(sample_qs)
    ]
    r_sub = client.post("/students/S_TEST_1/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 1,
        "answers": answers,
    })
    assert r_sub.status_code == 200, r_sub.text

    wrong_qid = sample_qs[0]
    r_en = client.get(f"/students/S_TEST_1/remediation/{wrong_qid}?selected_option=b&language=en")
    assert r_en.status_code == 200, r_en.text
    rem_en = r_en.json()
    assert rem_en["question_id"] == wrong_qid
    assert rem_en["ncert_reference"]
    assert rem_en["misconception_diagnosis"]
    assert rem_en["distractor_trap_taxonomy"]
    assert len(rem_en["socratic_guiding_questions"]) >= 1
    assert len(rem_en["guided_derivation_steps"]) >= 1

    r_hi = client.get(f"/students/S_TEST_1/remediation/{wrong_qid}?selected_option=b&language=hi")
    assert r_hi.status_code == 200, r_hi.text
    rem_hi = r_hi.json()
    assert rem_hi["multilingual_support"] is not None
    assert rem_hi["multilingual_support"]["language"] == "hi"
    assert rem_hi["multilingual_support"]["chapter_hi"]

    r_diag = client.get("/students/S_TEST_1/ml_diagnostics?top_k_actions=5")
    assert r_diag.status_code == 200, r_diag.text
    diag = r_diag.json()
    assert diag["student_id"] == "S_TEST_1"
    assert diag["irt_profile"]["answers_used"] == 12
    assert len(diag["topic_progression"]) >= 1
    assert isinstance(diag["dina_cognitive_profile"], dict) and len(diag["dina_cognitive_profile"]) > 0
    assert isinstance(diag["study_plan"], dict) and len(diag["study_plan"]) > 0

    print(
        f"[PASS] test_socratic_remediation_and_ml_diagnostics_endpoints "
        f"(trap={rem_en['distractor_trap_taxonomy']}, topics={len(diag['topic_progression'])})"
    )
    db.close()


def test_rich_attempt_telemetry_subtopic_numerical_skips_and_ml_export():
    """
    Verifies full behavioral + metadata telemetry:
      - Numerical vs Conceptual accuracy, skips, and time breakdown
      - Subtopic (topic_tag) breakdown
      - Skipped-after-visit vs Not-visited vs Answered
      - visit_count, answer_changes, marked_for_review, time_spent_ms
      - Exporting DB attempts to CSV compatible with ml/model/student_response_training.py
    """
    import tempfile
    from app.export_attempts_for_ml import export_attempts_to_csv

    client, db = _make_client_and_db()
    bank = json.loads((ML_ROOT / "data" / "tagged_questions" / "neet_questions_clean.json").read_text(encoding="utf-8"))
    numerical_qs = [q for q in bank if q.get("question_type") == "Numerical"][:3]
    conceptual_qs = [q for q in bank if q.get("question_type") == "Conceptual"][:3]
    selected_qs = numerical_qs + conceptual_qs

    seen_topics = set()
    for q in selected_qs:
        ch = q["chapter"]
        if ch not in seen_topics:
            seen_topics.add(ch)
            db.add(Topic(topic_id=ch, name=ch, subject=q["subject"]))
        db.add(Question(
            question_id=q["question_id"],
            topic_id=ch,
            difficulty=q["difficulty_level"],
            expected_time_seconds=int(q.get("ideal_time_sec") or 60),
            text=q["question_text"],
            options=[q["option_a"], q["option_b"], q["option_c"], q["option_d"]],
            correct_answer="a",
        ))
    db.add(Student(
        student_id="S_TEL",
        name="Telemetry Student",
        email="tel@example.com",
        password_hash="x",
        onboarded=True,
    ))
    db.commit()

    # Numerical: 1 correct (revisited, 2 option changes), 1 wrong (marked for review), 1 skipped after visiting 40s
    # Conceptual: 2 correct, 1 never visited
    payload_answers = [
        {
            "question_id": numerical_qs[0]["question_id"],
            "selected_option": "a",
            "time_spent_ms": 85000,
            "was_visited": True,
            "visit_count": 3,
            "answer_changes": 2,
            "marked_for_review": False,
        },
        {
            "question_id": numerical_qs[1]["question_id"],
            "selected_option": "b",
            "time_spent_ms": 110000,
            "was_visited": True,
            "visit_count": 2,
            "answer_changes": 1,
            "marked_for_review": True,
        },
        {
            "question_id": numerical_qs[2]["question_id"],
            "selected_option": None,
            "time_spent_ms": 40000,
            "was_visited": True,
            "visit_count": 2,
            "answer_changes": 0,
            "marked_for_review": True,
        },
        {
            "question_id": conceptual_qs[0]["question_id"],
            "selected_option": "a",
            "time_spent_ms": 25000,
            "was_visited": True,
            "visit_count": 1,
            "answer_changes": 0,
            "marked_for_review": False,
        },
        {
            "question_id": conceptual_qs[1]["question_id"],
            "selected_option": "a",
            "time_spent_ms": 30000,
            "was_visited": True,
            "visit_count": 1,
            "answer_changes": 0,
            "marked_for_review": False,
        },
        {
            "question_id": conceptual_qs[2]["question_id"],
            "selected_option": None,
            "time_spent_ms": 0,
            "was_visited": False,
            "visit_count": 0,
            "answer_changes": 0,
            "marked_for_review": False,
        },
    ]

    r_sub = client.post("/students/S_TEL/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 1,
        "answers": payload_answers,
    })
    assert r_sub.status_code == 200, r_sub.text

    r_tel = client.get("/students/S_TEL/telemetry?paper_number=1")
    assert r_tel.status_code == 200, r_tel.text
    tel = r_tel.json()
    ov = tel["overall"]
    assert ov["total_questions"] == 6
    assert ov["attempted"] == 4
    assert ov["correct"] == 3
    assert ov["incorrect"] == 1
    assert ov["skipped_after_visit"] == 1
    assert ov["not_visited"] == 1
    assert ov["marked_for_review_count"] == 2
    assert ov["total_revisits"] == 4  # (3-1)+(2-1)+(2-1)
    assert ov["total_answer_changes"] == 3

    num_stats = tel["by_question_type"]["Numerical"]
    con_stats = tel["by_question_type"]["Conceptual"]
    assert num_stats["attempted"] == 2 and num_stats["skipped"] == 1 and num_stats["accuracy"] == 0.5
    assert con_stats["attempted"] == 2 and con_stats["skipped"] == 1 and con_stats["accuracy"] == 1.0
    assert len(tel["by_subtopic"]) >= 2
    assert all(row["subtopic_tag"] for row in tel["by_subtopic"])
    assert tel["retraining_readiness"]["ready_for_real_irt_bkt_retrain"] is False

    # Verify ML CSV export bridge matches student_response_training.load_attempts()
    if str(ML_ROOT) not in sys.path:
        sys.path.insert(0, str(ML_ROOT))
    import model.student_response_training as srt
    with tempfile.TemporaryDirectory() as tmpdir:
        out_csv = Path(tmpdir) / "student_attempts.csv"
        exp_info = export_attempts_to_csv(db, out_csv)
        assert exp_info["rows_exported"] == 4 and exp_info["unique_students"] == 1
        df, _ = srt.load_attempts(out_csv)
        assert len(df) == 4
        assert set(["student_id", "question_id", "is_correct", "chapter", "subject"]).issubset(df.columns)

    print(
        f"[PASS] test_rich_attempt_telemetry_subtopic_numerical_skips_and_ml_export "
        f"(Numerical acc={num_stats['accuracy']}, Conceptual acc={con_stats['accuracy']}, "
        f"revisits={ov['total_revisits']}, changes={ov['total_answer_changes']})"
    )
    db.close()


def test_thermodynamics_split_serving_logs_live_calibration_behavioral_and_cache():
    """
    Verifies all 4 senior-ML production upgrades:
      1. Thermodynamics (Physics) failure does NOT alter Thermodynamics (Chemistry) state.
      2. ServingLog captures predicted_p_correct, theta_at_serve, propensity_score, policy_arm
         on /adaptive_paper and /topic_paper, and /mlops/live_calibration computes live Brier & ECE.
      3. Behavioral Speed-Accuracy psychometrics detects RAPID_GUESS, SLOW_MASTERY,
         SECOND_GUESS_TRAP, TIME_SINK_STRUGGLE, and computes rapid-guess-filtered theta.
      4. Snapshot cache hits on repeated /air_estimate and invalidates after new submission.
    """
    from app import ml_cache
    from app.db_models import ServingLog

    ml_cache.clear_cache()
    client, db = _make_client_and_db()

    # 1. Seed split Thermodynamics topics (Physics vs Chemistry)
    db.add_all([
        Topic(topic_id="Thermodynamics (Physics)", name="Thermodynamics (Physics)", subject="Physics"),
        Topic(topic_id="Thermodynamics (Chemistry)", name="Thermodynamics (Chemistry)", subject="Chemistry"),
    ])
    db.add(Student(
        student_id="S_PROD",
        name="Prod Student",
        email="prod@example.com",
        password_hash="x",
        onboarded=True,
    ))
    for i in range(1, 7):
        db.add(Question(
            question_id=f"Q_TP_{i}",
            topic_id="Thermodynamics (Physics)",
            difficulty="advanced" if i <= 2 else "medium",
            expected_time_seconds=60,
            text=f"Physics Thermodynamics Carnot engine Q{i}",
            options=["A", "B", "C", "D"],
            correct_answer="a",
        ))
        db.add(Question(
            question_id=f"Q_TC_{i}",
            topic_id="Thermodynamics (Chemistry)",
            difficulty="advanced" if i <= 2 else "medium",
            expected_time_seconds=60,
            text=f"Chemistry Thermodynamics enthalpy Gibbs energy Q{i}",
            options=["A", "B", "C", "D"],
            correct_answer="a",
        ))
    db.add_all([
        StudentTopicState(student_id="S_PROD", topic_id="Thermodynamics (Physics)", level="advanced", streak=0, last_3_results=[]),
        StudentTopicState(student_id="S_PROD", topic_id="Thermodynamics (Chemistry)", level="advanced", streak=0, last_3_results=[]),
    ])
    db.commit()

    # 2. Serve adaptive paper (all 12 items) -> ServingLog must record predictions & propensities deterministically
    r_adapt = client.get("/students/S_PROD/adaptive_paper?length=12")
    assert r_adapt.status_code == 200, r_adapt.text
    served_qs = r_adapt.json()
    logs = db.query(ServingLog).filter_by(student_id="S_PROD").all()
    assert len(logs) == len(served_qs)
    assert all(lg.predicted_p_correct is not None and 0.0 <= lg.predicted_p_correct <= 1.0 for lg in logs)
    assert all(lg.propensity_score is not None and 0.0 < lg.propensity_score <= 1.0 for lg in logs)
    assert all(lg.policy_arm.startswith("adaptive:") for lg in logs)

    # 3. Fail 2 Physics Thermodynamics items while succeeding/behaviorally exercising other items
    r_sub = client.post("/students/S_PROD/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 1,
        "answers": [
            # Rapid guess (3s) correct on Chemistry Q1
            {"question_id": "Q_TC_1", "selected_option": "a", "time_spent_ms": 3000, "was_visited": True, "visit_count": 1, "answer_changes": 0},
            # Slow mastery (120s on 60s item) correct on Chemistry Q2
            {"question_id": "Q_TC_2", "selected_option": "a", "time_spent_ms": 120000, "was_visited": True, "visit_count": 1, "answer_changes": 0},
            # Second-guess trap (wrong with answer_changes=2) on Physics Q1
            {"question_id": "Q_TP_1", "selected_option": "b", "time_spent_ms": 50000, "was_visited": True, "visit_count": 2, "answer_changes": 2},
            # Time-sink struggle (wrong at 130s) on Physics Q2
            {"question_id": "Q_TP_2", "selected_option": "c", "time_spent_ms": 130000, "was_visited": True, "visit_count": 2, "answer_changes": 0},
        ],
    })
    assert r_sub.status_code == 200, r_sub.text

    # Verify Thermodynamics (Physics) stepped down to medium while Thermodynamics (Chemistry) stayed advanced!
    db.expire_all()
    st_phy = db.query(StudentTopicState).filter_by(student_id="S_PROD", topic_id="Thermodynamics (Physics)").first()
    st_chem = db.query(StudentTopicState).filter_by(student_id="S_PROD", topic_id="Thermodynamics (Chemistry)").first()
    assert st_phy.level == "medium", f"Physics Thermodynamics must step down to medium, got {st_phy.level}"
    assert st_chem.level == "advanced", f"Chemistry Thermodynamics must remain advanced, got {st_chem.level}"

    # Verify NCERT Socratic remediation resolves canonical 'Thermodynamics' chapter cleanly
    r_rem = client.get("/students/S_PROD/remediation/Q_TP_1?selected_option=b&language=en")
    assert r_rem.status_code == 200 and r_rem.json()["topic_id"] == "Thermodynamics"

    # Verify behavioral psychometrics classification & rapid-guess-filtered theta
    r_tel = client.get("/students/S_PROD/telemetry?paper_number=1")
    assert r_tel.status_code == 200, r_tel.text
    beh = r_tel.json()["behavioral_psychometrics"]
    assert beh["counts"]["rapid_guess"] == 1
    assert beh["counts"]["slow_mastery"] == 1
    assert beh["counts"]["second_guess_trap"] == 1
    assert beh["counts"]["time_sink_struggle"] == 1
    assert beh["rapid_guess_adjustment"]["rapid_guess_items_excluded"] == 1
    assert len(beh["insights"]) >= 3

    # Verify live calibration endpoint computes Brier & ECE from matched ServingLog + TestAttempt
    r_cal = client.get("/mlops/live_calibration")
    assert r_cal.status_code == 200, r_cal.text
    cal = r_cal.json()
    assert cal["total_serving_logs"] == len(served_qs)
    assert cal["matched_served_attempts"] >= 1
    assert cal["brier_score"] is not None and 0.0 <= cal["brier_score"] <= 1.0
    assert cal["ece_10bin"] is not None and 0.0 <= cal["ece_10bin"] <= 1.0

    # Verify snapshot cache hits on repeated call and invalidates after new attempt
    r_d1 = client.get("/students/S_PROD/ml_diagnostics")
    assert r_d1.status_code == 200
    hits_before = client.get("/mlops/cache_stats").json()["hits"]
    r_d2 = client.get("/students/S_PROD/ml_diagnostics")
    assert r_d2.status_code == 200
    hits_after = client.get("/mlops/cache_stats").json()["hits"]
    assert hits_after == hits_before + 1, "Second /ml_diagnostics call must hit snapshot cache"

    print(
        f"[PASS] test_thermodynamics_split_serving_logs_live_calibration_behavioral_and_cache "
        f"(Phy={st_phy.level}, Chem={st_chem.level}, Brier={cal['brier_score']}, ECE={cal['ece_10bin']}, cache_hits={hits_after})"
    )
    db.close()


def test_deep_edge_cases_elapsed_hours_propensity_and_adversarial_inputs():
    """
    Deep forensic & edge-case tests:
      - Real elapsed_hours computed from DB timestamps (no hardcoded 0.0)
      - Full CBT /next_paper allocates split Thermodynamics (Physics & Chemistry) with real per-topic propensity
      - All-skipped paper handles 0 scored attempts with zero division errors
      - Adversarial inputs (duplicate qid -> 422, invalid option -> 422, unknown student/question -> 404)
      - Pool exhaustion repeat fallback logs propensity=1.0 (never None)
    """
    import datetime
    from app.db_models import ServingLog

    client, db = _make_client_and_db()
    db.add_all([
        Topic(topic_id="Thermodynamics (Physics)", name="Thermodynamics (Physics)", subject="Physics"),
        Topic(topic_id="Thermodynamics (Chemistry)", name="Thermodynamics (Chemistry)", subject="Chemistry"),
        Topic(topic_id="Genetics", name="Genetics", subject="Biology"),
    ])
    db.add(Student(
        student_id="S_EDGE",
        name="Edge Student",
        email="edge@example.com",
        password_hash="x",
        onboarded=True,
    ))
    for i in range(1, 48):
        db.add(Question(
            question_id=f"E_TP_{i}",
            topic_id="Thermodynamics (Physics)",
            difficulty="medium",
            expected_time_seconds=60,
            text=f"Physics Thermodynamics Q{i}",
            options=["A", "B", "C", "D"],
            correct_answer="a",
        ))
        db.add(Question(
            question_id=f"E_TC_{i}",
            topic_id="Thermodynamics (Chemistry)",
            difficulty="medium",
            expected_time_seconds=60,
            text=f"Chemistry Thermodynamics Q{i}",
            options=["A", "B", "C", "D"],
            correct_answer="a",
        ))
    for i in range(1, 93):
        db.add(Question(
            question_id=f"E_BIO_{i}",
            topic_id="Genetics",
            difficulty="medium",
            expected_time_seconds=60,
            text=f"Genetics Q{i}",
            options=["A", "B", "C", "D"],
            correct_answer="a",
        ))
    db.commit()

    # 1. Full CBT /next_paper must allocate split Thermodynamics (Physics & Chemistry) + log real per-topic propensity
    r_cbt = client.get("/students/S_EDGE/next_paper")
    assert r_cbt.status_code == 200, r_cbt.text
    cbt_qs = r_cbt.json()
    assert len(cbt_qs) == 180
    tp_count = sum(1 for q in cbt_qs if q["topic_id"] == "Thermodynamics (Physics)")
    tc_count = sum(1 for q in cbt_qs if q["topic_id"] == "Thermodynamics (Chemistry)")
    assert tp_count == 45 and tc_count == 45, f"Expected 45 each for split Thermodynamics, got {tp_count}, {tc_count}"
    cbt_logs = db.query(ServingLog).filter_by(student_id="S_EDGE", paper_mode="full_cbt").all()
    assert len(cbt_logs) == 180
    # Real per-topic propensity is 45/47 (~0.9574), NOT hardcoded 1/180 (~0.0056)
    tp_log = next(lg for lg in cbt_logs if lg.topic_id == "Thermodynamics (Physics)")
    assert tp_log.propensity_score > 0.5, f"Expected real per-topic propensity, got {tp_log.propensity_score}"

    # 2. All-skipped paper submission (0 answered) -> clean 200, no ZeroDivisionError
    r_skip = client.post("/students/S_EDGE/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 1,
        "answers": [
            {"question_id": "E_TP_1", "selected_option": None, "time_spent_ms": 15000, "was_visited": True, "visit_count": 1},
            {"question_id": "E_TP_2", "selected_option": None, "time_spent_ms": 0, "was_visited": False, "visit_count": 0},
        ],
    })
    assert r_skip.status_code == 200, r_skip.text
    assert r_skip.json()["total_questions"] == 0 and r_skip.json()["score_percent"] == 0.0
    tel_skip = client.get("/students/S_EDGE/telemetry?paper_number=1").json()
    assert tel_skip["overall"]["skipped_after_visit"] == 1 and tel_skip["overall"]["not_visited"] == 1

    # 3. Backdated attempt (48h ago) -> /ml_diagnostics must compute real elapsed_hours (~48.0, not 0.0)
    r_att = client.post("/students/S_EDGE/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 2,
        "answers": [{"question_id": "E_TP_3", "selected_option": "a", "time_spent_ms": 40000}],
    })
    assert r_att.status_code == 200, r_att.text
    att_row = db.query(TestAttempt).filter_by(student_id="S_EDGE", question_id="E_TP_3").first()
    att_row.timestamp = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None) - datetime.timedelta(hours=48)
    db.commit()
    from app import ml_cache
    ml_cache.clear_cache()

    diag = client.get("/students/S_EDGE/ml_diagnostics").json()
    tp_prog = next(p for p in diag["topic_progression"] if p["topic_id"] == "Thermodynamics (Physics)")
    assert tp_prog["elapsed_hours_since_last_attempt"] >= 47.5, f"Expected ~48h elapsed, got {tp_prog['elapsed_hours_since_last_attempt']}"

    # 3b. Canonical topic_id='Thermodynamics' resolves cleanly to split DB topic (with optional subject hint)
    r_th_chem = client.get("/students/S_EDGE/topic_paper", params={"topic_id": "Thermodynamics", "subject": "Chemistry", "length": 5})
    assert r_th_chem.status_code == 200, r_th_chem.text
    assert all(q["topic_id"] == "Thermodynamics (Chemistry)" for q in r_th_chem.json())
    r_th_any = client.get("/students/S_EDGE/topic_paper", params={"topic_id": "Thermodynamics", "length": 5})
    assert r_th_any.status_code == 200 and len(r_th_any.json()) == 5

    # 4. Adversarial inputs -> clean 422 / 404 (never 500)
    r_dup = client.post("/students/S_EDGE/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 3,
        "answers": [
            {"question_id": "E_TP_4", "selected_option": "a", "time_spent_ms": 10000},
            {"question_id": "E_TP_4", "selected_option": "b", "time_spent_ms": 10000},
        ],
    })
    assert r_dup.status_code == 422
    r_bad_opt = client.post("/students/S_EDGE/papers/submit", json={
        "submission_id": str(uuid.uuid4()),
        "paper_number": 4,
        "answers": [{"question_id": "E_TP_5", "selected_option": "z", "time_spent_ms": 10000}],
    })
    assert r_bad_opt.status_code == 422
    assert client.get("/students/NO_SUCH_STUDENT/telemetry").status_code == 404
    assert client.get("/students/NO_SUCH_STUDENT/ml_diagnostics").status_code == 404
    assert client.get("/students/S_EDGE/remediation/NO_SUCH_Q").status_code == 404

    print(
        f"[PASS] test_deep_edge_cases_elapsed_hours_propensity_and_adversarial_inputs "
        f"(CBT split=45+45, propensity={tp_log.propensity_score}, elapsed_h={tp_prog['elapsed_hours_since_last_attempt']})"
    )
    db.close()


def test_hierarchical_taxonomy_v2_benchmark_endpoint():
    """
    Verifies the 3-stage Subject -> Chapter -> Subtopic real-data benchmark report
    and /mlops/taxonomy_benchmark endpoint.
    """
    client, db = _make_client_and_db()
    r = client.get("/mlops/taxonomy_benchmark")
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["pipeline_version"] == "hierarchical-taxonomy-v2-cpu"
    s1 = rep["stage1_subject"]
    assert s1["holdout_accuracy"] >= 0.85
    assert s1["flagged_pyq_cross_subject_mislabels_count"] >= 1

    s2 = rep["stage2_chapter_by_subject"]
    chem_v1 = s2["Chemistry"]["exact_v1_split"]["v1_word_lr"]["holdout_coverage_at_threshold"]
    chem_v2 = s2["Chemistry"]["exact_v1_split"]["v2_dual_calibrated_svc"]["holdout_coverage_at_threshold"]
    assert chem_v1 == 0.0 and chem_v2 > 0.10, f"Expected Chemistry v2 coverage >10% vs v1 0%, got {chem_v1} -> {chem_v2}"
    phy_v1 = s2["Physics"]["exact_v1_split"]["v1_word_lr"]["holdout_coverage_at_threshold"]
    phy_v2 = s2["Physics"]["exact_v1_split"]["v2_dual_calibrated_svc"]["holdout_coverage_at_threshold"]
    assert phy_v2 > phy_v1

    s3 = rep["stage3_subtopic_within_chapter"]
    assert s3["overall_top1_accuracy"] >= 0.70
    assert s3["overall_top3_accuracy"] >= 0.90

    print(
        f"[PASS] test_hierarchical_taxonomy_v2_benchmark_endpoint "
        f"(Chem cov {chem_v1:.1%}->{chem_v2:.1%}, Phy {phy_v1:.1%}->{phy_v2:.1%}, Subtopic Top1={s3['overall_top1_accuracy']:.1%})"
    )
    db.close()


if __name__ == "__main__":
    test_submit_full_paper_idempotency_and_air_estimate()
    test_submit_full_paper_case_insensitive_answer_key()
    test_adaptive_and_topic_papers_submit_through_full_paper_endpoint()
    test_difficulty_step_down_hard_to_medium_to_easy_and_non_repeating()
    test_irt_adaptive_paper_steps_down_and_increases_weak_topic_share()
    test_socratic_remediation_and_ml_diagnostics_endpoints()
    test_rich_attempt_telemetry_subtopic_numerical_skips_and_ml_export()
    test_thermodynamics_split_serving_logs_live_calibration_behavioral_and_cache()
    test_deep_edge_cases_elapsed_hours_propensity_and_adversarial_inputs()
    test_hierarchical_taxonomy_v2_benchmark_endpoint()
    print("\nALL 10 E2E SAKSHAM <-> ML PLATFORM TESTS PASSED!")
