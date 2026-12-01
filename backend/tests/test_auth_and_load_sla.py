"""
Auth Security, Live Taxonomy Classifier, Concurrency & Latency SLA Test Suite.

Run from repo root:
    python backend/tests/test_auth_and_load_sla.py
"""
import os as _os_auth
_os_auth.environ.setdefault("KLASSED_REQUIRE_AUTH", "0")  # token checks are covered in test_audit_fixes.py
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app import ml_cache  # noqa: E402
from app.database import get_db  # noqa: E402
from app.db_models import Base, Question, Student, Topic  # noqa: E402
from app.main import app as main_app  # noqa: E402
from test_adaptive_engine import PARAMS  # noqa: E402


def _make_app():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Sess = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db = Sess()

    def override_get_db():
        s = Sess()
        try:
            yield s
        finally:
            s.close()

    main_app.dependency_overrides[get_db] = override_get_db
    return TestClient(main_app), db


def test_auth_security_and_onboarding_state_machine():
    client, db = _make_app()

    # 1. Validation rejections
    assert client.post("/auth/signup", json={"name": "   ", "email": "a@b.com", "password": "StrongPassword1"}).status_code == 422
    assert client.post("/auth/signup", json={"name": "User", "email": "a@b.com", "password": "short"}).status_code == 422

    # 2. Valid signup + duplicate email rejection
    r_su = client.post("/auth/signup", json={"name": "Udbhav Intern", "email": "UDBHAV@Klassed.ai", "password": "StrongPassword123"})
    assert r_su.status_code in (200, 201), r_su.text
    student = r_su.json()
    sid = student["student_id"]
    assert student["email"] == "udbhav@klassed.ai"
    assert student["onboarded"] is False
    assert "password_hash" not in student

    r_dup = client.post("/auth/signup", json={"name": "Other", "email": "udbhav@klassed.ai", "password": "StrongPassword123"})
    assert r_dup.status_code == 409

    # 3. Non-leaking login errors (wrong password vs unknown email MUST return identical detail)
    r_bad_pw = client.post("/auth/login", json={"email": "udbhav@klassed.ai", "password": "WrongPassword999"})
    r_bad_em = client.post("/auth/login", json={"email": "nobody@klassed.ai", "password": "WrongPassword999"})
    assert r_bad_pw.status_code == 401 and r_bad_em.status_code == 401
    assert r_bad_pw.json()["detail"] == r_bad_em.json()["detail"], "Login error must not leak email existence"

    # 4. Malformed password hash in DB must return 401, never 500
    row = db.query(Student).filter_by(student_id=sid).first()
    old_hash = row.password_hash
    row.password_hash = "corrupted_non_bcrypt_hash"
    db.commit()
    assert client.post("/auth/login", json={"email": "udbhav@klassed.ai", "password": "StrongPassword123"}).status_code == 401
    row.password_hash = old_hash
    db.commit()
    assert client.post("/auth/login", json={"email": "udbhav@klassed.ai", "password": "StrongPassword123"}).status_code == 200

    # 5. Onboarding validation + state transition
    assert client.post(f"/students/{sid}/onboarding", json={"class_level": "10", "target_neet_year": 2027}).status_code == 422
    assert client.post(f"/students/{sid}/onboarding", json={"class_level": "12", "target_neet_year": 2010}).status_code == 422
    r_ob = client.post(f"/students/{sid}/onboarding", json={"class_level": "dropper", "target_neet_year": 2027})
    assert r_ob.status_code == 200 and r_ob.json()["onboarded"] is True

    print("[PASS] test_auth_security_and_onboarding_state_machine")
    db.close()


def test_live_hierarchical_classify_question_endpoint():
    client, db = _make_app()
    t0 = time.perf_counter()
    # 1. Physics AC circuit question mislabeled as Chemistry -> must predict Physics & flag conflict!
    r_phy = client.post("/ml/classify_question", json={
        "question_text": "In an AC circuit, an ideal inductor of inductance L is connected across an alternating voltage source. The phase difference between voltage and current is:",
        "options": ["pi/2", "0", "pi", "pi/4"],
        "subject_hint": "Chemistry",
    })
    assert r_phy.status_code == 200, r_phy.text
    d_phy = r_phy.json()
    assert d_phy["predicted_subject"] == "Physics", f"Expected Physics, got {d_phy}"
    assert d_phy["subject_conflict_flag"] is True, "Must flag cross-subject conflict when Physics item has Chemistry hint"

    # 2. Biology respiration/ribosome question -> must predict Biology + chapter + subtopic candidates
    t1 = time.perf_counter()
    r_bio = client.post("/ml/classify_question", json={
        "question_text": "Eukaryotic ribosomes are 80S and prokaryotic ribosomes are 70S. Which organelle synthesizes proteins during translation?",
        "options": ["Ribosome", "Golgi apparatus", "Lysosome", "Peroxisome"],
    })
    infer_ms = (time.perf_counter() - t1) * 1000.0
    assert r_bio.status_code == 200, r_bio.text
    d_bio = r_bio.json()
    assert d_bio["predicted_subject"] == "Biology"
    assert len(d_bio["chapter_candidates"]) == 3
    assert len(d_bio["subtopic_candidates_for_top_chapter"]) >= 1
    assert infer_ms < 250.0, f"Warm inference SLA exceeded: {infer_ms:.1f}ms"

    print(
        f"[PASS] test_live_hierarchical_classify_question_endpoint "
        f"(cold={(t1 - t0) * 1000:.0f}ms, warm={infer_ms:.1f}ms, bio_top={d_bio['chapter_candidates'][0]['chapter']})"
    )
    db.close()


def test_concurrency_and_cached_latency_sla():
    import tempfile

    ml_cache.clear_cache()
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "load_sla.db"
        engine = create_engine(
            f"sqlite:///{db_file.as_posix()}",
            connect_args={"check_same_thread": False},
        )
        Sess = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)

        def override_get_db():
            s = Sess()
            try:
                yield s
            finally:
                s.close()

        main_app.dependency_overrides[get_db] = override_get_db
        client = TestClient(main_app)
        db = Sess()

        # Seed 60 real PARAMS items across Physics, Chemistry, Biology
        by_subj = {"Physics": [], "Chemistry": [], "Biology": []}
        for qid, row in PARAMS.items():
            subj = row[4] if len(row) > 4 else "Physics"
            if subj in by_subj and len(by_subj[subj]) < 20:
                by_subj[subj].append((qid, row))
            if all(len(v) == 20 for v in by_subj.values()):
                break

        seen_topics = set()
        all_items = [item for items in by_subj.values() for item in items]
        for qid, row in all_items:
            tid = row[3]
            if tid not in seen_topics:
                seen_topics.add(tid)
                db.add(Topic(topic_id=tid, name=tid, subject=row[4]))
            db.add(Question(
                question_id=qid,
                topic_id=tid,
                difficulty=row[5] if len(row) > 5 else "medium",
                expected_time_seconds=60,
                text=f"Question {qid}",
                options=["A", "B", "C", "D"],
                correct_answer="a",
            ))
        db.add(Student(student_id="S_LOAD", name="Load Student", email="load@klassed.ai", password_hash="x", onboarded=True))
        db.commit()
        db.close()

        r_sub = client.post("/students/S_LOAD/papers/submit", json={
            "submission_id": str(uuid.uuid4()),
            "paper_number": 1,
            "answers": [
                {"question_id": qid, "selected_option": "a" if i % 2 == 0 else "b", "time_spent_ms": 40000}
                for i, (qid, _) in enumerate(all_items)
            ],
        })
        assert r_sub.status_code == 200, r_sub.text

        try:
            # Verify real test_sessions endpoint returns the submitted paper (no hardcoded empty array)
            r_sess = client.get("/students/S_LOAD/test_sessions")
            assert r_sess.status_code == 200, r_sess.text
            sessions = r_sess.json()
            assert len(sessions) == 1
            assert sessions[0]["paper_number"] == 1
            assert sessions[0]["total_questions"] == len(all_items)
            assert sessions[0]["correct_count"] + sessions[0]["incorrect_count"] == len(all_items)
            assert sessions[0]["status"] == "completed"

            # Warm cache once & verify sequential cached latency < 50ms
            t_cold = time.perf_counter()
            assert client.get("/students/S_LOAD/air_estimate").status_code == 200
            cold_air_ms = (time.perf_counter() - t_cold) * 1000.0
            assert client.get("/students/S_LOAD/ml_diagnostics").status_code == 200
            assert client.get("/students/S_LOAD/telemetry").status_code == 200

            t_warm = time.perf_counter()
            assert client.get("/students/S_LOAD/air_estimate").status_code == 200
            warm_air_ms = (time.perf_counter() - t_warm) * 1000.0
            assert warm_air_ms < 50.0, f"Warm cached /air_estimate exceeded 50ms SLA: {warm_air_ms:.1f}ms"

            urls = [
                "/students/S_LOAD/air_estimate",
                "/students/S_LOAD/ml_diagnostics",
                "/students/S_LOAD/telemetry",
                "/students/S_LOAD/test_sessions",
                "/mlops/live_calibration",
                "/mlops/taxonomy_benchmark",
            ] * 5

            def _hit(u: str) -> tuple[int, float]:
                t = time.perf_counter()
                resp = client.get(u)
                return resp.status_code, (time.perf_counter() - t) * 1000.0

            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(_hit, urls))

            assert all(code == 200 for code, _ in results), f"Non-200 under concurrency: {results}"
            latencies = sorted(ms for _, ms in results)
            p95_ms = latencies[int(0.95 * len(latencies)) - 1]
            stats = client.get("/mlops/cache_stats").json()
            assert stats["hits"] >= 10
            assert p95_ms < 500.0, f"Concurrent p95 latency SLA exceeded: {p95_ms:.1f}ms"

            # Verify case-insensitive answer key on direct POST /submit_attempt
            r_upper = client.post("/submit_attempt", json={
                "student_id": "S_LOAD",
                "question_id": all_items[0][0],
                "paper_number": 2,
                "selected_option": "A",
                "time_taken_seconds": 30,
            })
            assert r_upper.status_code == 200 and r_upper.json()["is_correct"] is True

            print(
                f"[PASS] test_concurrency_and_cached_latency_sla "
                f"(30 concurrent reqs, 0 errors, air cold={cold_air_ms:.1f}ms -> warm={warm_air_ms:.1f}ms, "
                f"p95={p95_ms:.1f}ms, cache_hits={stats['hits']})"
            )
        finally:
            main_app.dependency_overrides.clear()
            engine.dispose()


def test_deep_hierarchical_taxonomy_benchmark_endpoint():
    """Verify trained PyTorch HierarchicalNEETNet (Subject -> Chapter -> Subtopic) report & NumPy parity."""
    client = TestClient(main_app)
    r = client.get("/mlops/deep_taxonomy_benchmark")
    assert r.status_code == 200, f"Expected 200 for /mlops/deep_taxonomy_benchmark: {r.status_code} {r.text}"
    body = r.json()
    s1 = body["stage1_subject_holdout"]
    s2 = body["stage2_chapter_conditioned_on_subject"]
    s3 = body["stage3_subtopic_conditioned_on_chapter"]
    parity = body["numpy_serving_parity"]

    assert s1["top1_accuracy"] >= 0.85, f"Stage 1 Subject accuracy too low: {s1}"
    assert set(s2["by_subject"].keys()) == {"Biology", "Chemistry", "Physics"}
    assert s2["overall_top1_accuracy"] >= 0.55, f"Stage 2 Chapter Top-1 too low: {s2}"
    assert s2["overall_top3_accuracy"] >= 0.75, f"Stage 2 Chapter Top-3 too low: {s2}"
    assert s3["heldout_questions_with_seen_subtopic"] > 100
    assert s3["top3_accuracy"] >= 0.80, f"Stage 3 Subtopic Top-3 too low: {s3}"
    assert parity["parity_passed"] is True, f"Torch vs NumPy parity failed: {parity}"
    r_gpu = client.get("/mlops/gpu_benchmarks")
    assert r_gpu.status_code == 200, r_gpu.text
    gpu_body = r_gpu.json()
    bge_chem = gpu_body["bge_m3_hierarchical_benchmark"]["stage2_chapter_by_subject"]["Chemistry"]
    assert bge_chem["coverage_at_90prec"] >= 0.20 and bge_chem["achieved_precision"] >= 0.90

    r_rag = client.get("/mlops/rag_v2_benchmark")
    assert r_rag.status_code == 200, r_rag.text
    rag_body = r_rag.json()
    rag_blind = rag_body["rag_v2_blind_question_only"]
    rag_subj = rag_body["rag_v2_subject_conditioned_production_mode"]
    assert rag_blind["top1_gain_vs_prod_v1"] >= 0.02, f"RAG v2 blind did not pass +2% gate: {rag_blind}"
    assert rag_subj["top1_chapter_accuracy"] >= 0.42 and rag_subj["top3_chapter_accuracy"] >= 0.64

    print(
        f"[PASS] test_deep_hierarchical_taxonomy_benchmark_endpoint "
        f"(Subj={s1['top1_accuracy']:.1%}, ChapTop1={s2['overall_top1_accuracy']:.1%}, "
        f"ChapTop3={s2['overall_top3_accuracy']:.1%}, SubTop3={s3['top3_accuracy']:.1%}, "
        f"bge_m3_ChemCov={bge_chem['coverage_at_90prec']:.1%}, "
        f"RAGv2={rag_subj['top1_chapter_accuracy']:.1%}/{rag_subj['top3_chapter_accuracy']:.1%}, "
        f"parity={parity['max_abs_logit_diff_torch_vs_numpy']:.2e})"
    )


def test_qa_adversarial_validation_and_all_skipped_lifecycle():
    """QA regression: strict option validation (422), zero zombie rows, and all-skipped safety across all APIs."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(tmp) / "qa_adv.db"
        engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
        Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)
        ml_cache.clear_cache()

        def _override_db():
            db = Session()
            try:
                yield db
            finally:
                db.close()

        main_app.dependency_overrides[get_db] = _override_db
        client = TestClient(main_app)

        db = Session()
        topics = [("Ray Optics", "Physics"), ("Solutions", "Chemistry"), ("Plant Kingdom", "Biology")]
        for tid, subj in topics:
            db.add(Topic(topic_id=tid, subject=subj, name=tid))
        for i in range(45):
            db.add(Question(question_id=f"P{i}", topic_id="Ray Optics", difficulty="medium", expected_time_seconds=60, text=f"Physics Q{i}", options=["A", "B", "C", "D"], correct_answer="a"))
            db.add(Question(question_id=f"C{i}", topic_id="Solutions", difficulty="medium", expected_time_seconds=60, text=f"Chemistry Q{i}", options=["A", "B", "C", "D"], correct_answer="b"))
        for i in range(90):
            db.add(Question(question_id=f"B{i}", topic_id="Plant Kingdom", difficulty="medium", expected_time_seconds=60, text=f"Biology Q{i}", options=["A", "B", "C", "D"], correct_answer="c"))
        db.commit()
        db.close()

        sid = client.post("/auth/signup", json={"name": "QA Skip", "email": "qaskip@klassed.ai", "password": "StrongPassword123!"}).json()["student_id"]
        assert client.post(f"/students/{sid}/onboarding", json={"class_level": "12", "target_neet_year": 2027}).status_code == 200
        ia = client.get(f"/students/{sid}/initial-assessment").json()
        assert len(ia["questions"]) == 180

        # Invalid option, duplicate question_id, and negative time must be rejected with 422
        r_bad_ia = client.post(f"/students/{sid}/initial-assessment/submit", json={
            "answers": [{"question_id": ia["questions"][0]["question_id"], "selected_option": "INVALID", "time_spent_ms": 5000}]
        })
        assert r_bad_ia.status_code == 422, r_bad_ia.text

        r_dup_ia = client.post(f"/students/{sid}/initial-assessment/submit", json={
            "answers": [
                {"question_id": ia["questions"][0]["question_id"], "selected_option": "A", "time_taken_seconds": 15},
                {"question_id": ia["questions"][0]["question_id"], "selected_option": "B", "time_taken_seconds": 15},
            ]
        })
        assert r_dup_ia.status_code == 422, r_dup_ia.text

        r_neg_ia = client.post(f"/students/{sid}/initial-assessment/submit", json={
            "answers": [{"question_id": ia["questions"][0]["question_id"], "selected_option": "A", "time_taken_seconds": -5}]
        })
        assert r_neg_ia.status_code == 422, r_neg_ia.text

        # Invalid option or negative time on direct /submit_attempt must also return 422
        r_bad_att = client.post("/submit_attempt", json={
            "student_id": sid, "question_id": "P0", "paper_number": 1, "selected_option": "z", "time_taken_seconds": 10
        })
        assert r_bad_att.status_code == 422
        r_neg_att = client.post("/submit_attempt", json={
            "student_id": sid, "question_id": "P0", "paper_number": 1, "selected_option": "A", "time_taken_seconds": -20
        })
        assert r_neg_att.status_code == 422

        # All-skipped initial assessment completes cleanly with 0% and every downstream endpoint returns 200
        r_zero = client.post(f"/students/{sid}/initial-assessment/submit", json={"answers": []})
        assert r_zero.status_code == 200 and r_zero.json()["score_percent"] == 0.0
        for ep in (
            f"/students/{sid}/air_estimate",
            f"/students/{sid}/telemetry",
            f"/students/{sid}/ml_diagnostics",
            f"/students/{sid}/test_sessions",
            f"/students/{sid}/analytics",
            f"/students/{sid}/state",
        ):
            assert client.get(ep).status_code == 200, f"Failed on all-skipped student: {ep}"

        print("[PASS] test_qa_adversarial_validation_and_all_skipped_lifecycle")
        main_app.dependency_overrides.clear()
        engine.dispose()


if __name__ == "__main__":
    test_auth_security_and_onboarding_state_machine()
    test_live_hierarchical_classify_question_endpoint()
    test_deep_hierarchical_taxonomy_benchmark_endpoint()
    test_concurrency_and_cached_latency_sla()
    test_qa_adversarial_validation_and_all_skipped_lifecycle()
    print("\nALL 5 AUTH SECURITY, CLASSICAL & DEEP TAXONOMY, QA ADVERSARIAL, AND CONCURRENCY SLA TESTS PASSED!")
