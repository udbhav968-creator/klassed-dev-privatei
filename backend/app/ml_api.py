"""
ML endpoints: marks / rank estimate after an attempt, and the honest model-provenance table.

The ML code lives in the repo's `ml/` folder (see docs/ML_INTEGRATION.md). It is imported lazily,
so the backend still starts, and answers 503 with a clear message, if `ml/` or numpy is missing.

Included through adaptive_api.router, so main.py needs no extra line.
"""
from __future__ import annotations

import datetime
import json
import re
import sys
from collections import defaultdict
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import distinct, func
from sqlalchemy.orm import Session

from . import adaptive_engine, behavioral_psychometrics, ml_cache
from .database import get_db
from .db_models import ExamSubmission, InitialAssessment, Question, ServingLog, Student, StudentTopicState, TestAttempt, Topic
from .paths import PROJECT_ROOT

ML_ROOT = PROJECT_ROOT / "ml"
router = APIRouter(tags=["ml"])


def _ml():
    root = str(ML_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        import model.air_estimator as air
        import model.model_provenance as provenance
        import model.syllabus as syllabus
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"ML package unavailable: {type(exc).__name__}: {exc}")
    return air, provenance, syllabus


def _ml_diagnostics_modules():
    root = str(ML_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        import model.dina_cognitive_diagnosis as dina
        import model.rag_socratic_engine as rag
        import model.study_plan_and_coverage_engine as study_plan
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"ML diagnostics package unavailable: {type(exc).__name__}: {exc}")
    return rag, dina, study_plan


def _as_response(attempt: TestAttempt) -> dict:
    return {"question_id": attempt.question_id, "is_correct": attempt.is_correct, "time_taken_seconds": attempt.time_taken_seconds}


@lru_cache(maxsize=1)
def _question_metadata_by_id() -> dict[str, dict]:
    bank_path = ML_ROOT / "data" / "tagged_questions" / "neet_questions_clean.json"
    if not bank_path.exists():
        return {}
    try:
        rows = json.loads(bank_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {
        str(q["question_id"]): {
            "chapter": q.get("chapter"),
            "subject": q.get("subject"),
            "subtopic_tag": q.get("topic_tag") or q.get("chapter"),
            "question_type": q.get("question_type") or "Conceptual",
            "skill": q.get("skill") or "",
            "has_diagram": bool(q.get("has_diagram", False)),
            "ideal_time_sec": int(q.get("ideal_time_sec") or 60),
        }
        for q in rows
        if q.get("question_id")
    }


def _infer_question_type(text: str) -> str:
    low = (text or "").lower()
    if "assertion" in low and "reason" in low:
        return "Assertion-Reason"
    if "match list" in low or "column i" in low:
        return "Match-the-Column"
    if "statement i" in low and "statement ii" in low:
        return "Statement-Based"
    if re.search(r"\d+(?:\.\d+)?\s*(?:m/s|kg|mol|cm|mm|nm|ev|v|a|hz|k|j|n|pa|ohm|ω|%|\^|×|x\s*10)", low):
        return "Numerical"
    return "Conceptual"


def _build_student_telemetry(db: Session, student_id: str, paper_number: int | None = None) -> dict:
    meta_by_id = _question_metadata_by_id()
    topic_subjects = {t.topic_id: t.subject for t in db.query(Topic).all()}

    sub_q = db.query(ExamSubmission).filter_by(student_id=student_id)
    att_q = db.query(TestAttempt).filter_by(student_id=student_id)
    if paper_number is not None:
        sub_q = sub_q.filter_by(paper_number=paper_number)
        att_q = att_q.filter_by(paper_number=paper_number)

    submissions = sub_q.order_by(ExamSubmission.paper_number, ExamSubmission.submitted_at).all()
    attempts = att_q.order_by(TestAttempt.paper_number, TestAttempt.timestamp, TestAttempt.attempt_id).all()

    attempt_map: dict[tuple[int, str], TestAttempt] = {}
    qids: set[str] = set()
    for att in attempts:
        attempt_map[(att.paper_number, att.question_id)] = att
        qids.add(att.question_id)
    for sub in submissions:
        for resp in (sub.responses or []):
            if isinstance(resp, dict) and resp.get("question_id"):
                qids.add(resp["question_id"])

    questions_by_id = (
        {q.question_id: q for q in db.query(Question).filter(Question.question_id.in_(qids)).all()}
        if qids
        else {}
    )

    events: list[dict] = []
    covered_keys: set[tuple[int, str]] = set()

    for sub in submissions:
        for resp in (sub.responses or []):
            if not isinstance(resp, dict) or not resp.get("question_id"):
                continue
            qid = resp["question_id"]
            key = (sub.paper_number, qid)
            covered_keys.add(key)
            q = questions_by_id.get(qid)
            att = attempt_map.get(key)
            meta = meta_by_id.get(qid, {})
            selected = resp.get("selected_option")
            time_ms = int(resp.get("time_spent_ms") or 0)
            was_visited = resp.get("was_visited")
            if was_visited is None:
                was_visited = (selected is not None) or (time_ms > 0)
            visit_count = int(resp.get("visit_count") if resp.get("visit_count") is not None else (1 if was_visited else 0))
            answer_changes = int(resp.get("answer_changes") or 0)
            marked_for_review = bool(resp.get("marked_for_review") or False)

            if selected is not None:
                is_correct = bool(att.is_correct) if att is not None else (
                    q is not None and str(selected).strip().lower() == str(q.correct_answer).strip().lower()
                )
                status = "correct" if is_correct else "incorrect"
            else:
                is_correct = None
                status = "skipped" if was_visited else "not_visited"

            chapter = (q.topic_id if q else None) or meta.get("chapter") or "Unknown"
            subject = topic_subjects.get(chapter) or meta.get("subject") or "Unknown"
            expected_sec = int(q.expected_time_seconds if q and q.expected_time_seconds else meta.get("ideal_time_sec", 60))
            q_type = meta.get("question_type") or _infer_question_type(q.text if q else "")
            subtopic = meta.get("subtopic_tag") or chapter

            events.append({
                "paper_number": sub.paper_number,
                "question_id": qid,
                "subject": subject,
                "chapter": chapter,
                "subtopic_tag": subtopic,
                "question_type": q_type,
                "skill": meta.get("skill") or "",
                "difficulty": q.difficulty if q else "medium",
                "has_diagram": bool(meta.get("has_diagram", False)),
                "status": status,
                "is_correct": is_correct,
                "selected_option": selected,
                "time_spent_ms": time_ms,
                "time_spent_sec": round(time_ms / 1000.0, 2),
                "expected_time_sec": expected_sec,
                "time_ratio": round((time_ms / 1000.0) / max(1, expected_sec), 3),
                "was_visited": bool(was_visited),
                "visit_count": visit_count,
                "answer_changes": answer_changes,
                "marked_for_review": marked_for_review,
            })

    # Include any TestAttempt rows recorded directly via /submit_attempt (without ExamSubmission)
    for att in attempts:
        key = (att.paper_number, att.question_id)
        if key in covered_keys:
            continue
        q = questions_by_id.get(att.question_id)
        meta = meta_by_id.get(att.question_id, {})
        chapter = (q.topic_id if q else None) or meta.get("chapter") or "Unknown"
        subject = topic_subjects.get(chapter) or meta.get("subject") or "Unknown"
        expected_sec = int(q.expected_time_seconds if q and q.expected_time_seconds else meta.get("ideal_time_sec", 60))
        time_ms = int(att.time_taken_seconds or 0) * 1000
        events.append({
            "paper_number": att.paper_number,
            "question_id": att.question_id,
            "subject": subject,
            "chapter": chapter,
            "subtopic_tag": meta.get("subtopic_tag") or chapter,
            "question_type": meta.get("question_type") or _infer_question_type(q.text if q else ""),
            "skill": meta.get("skill") or "",
            "difficulty": q.difficulty if q else "medium",
            "has_diagram": bool(meta.get("has_diagram", False)),
            "status": "correct" if att.is_correct else "incorrect",
            "is_correct": bool(att.is_correct),
            "selected_option": att.selected_option,
            "time_spent_ms": time_ms,
            "time_spent_sec": round(time_ms / 1000.0, 2),
            "expected_time_sec": expected_sec,
            "time_ratio": round((time_ms / 1000.0) / max(1, expected_sec), 3),
            "was_visited": True,
            "visit_count": 1,
            "answer_changes": 0,
            "marked_for_review": False,
        })

    attempted_ev = [e for e in events if e["status"] in ("correct", "incorrect")]
    skipped_ev = [e for e in events if e["status"] == "skipped"]
    not_visited_ev = [e for e in events if e["status"] == "not_visited"]
    correct_ev = [e for e in attempted_ev if e["is_correct"]]

    by_type_acc: dict[str, list[dict]] = defaultdict(list)
    by_sub_acc: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for ev in events:
        by_type_acc[ev["question_type"]].append(ev)
        by_sub_acc[(ev["chapter"], ev["subtopic_tag"], ev["subject"])].append(ev)

    by_question_type = {}
    for q_type, rows in sorted(by_type_acc.items()):
        att_r = [r for r in rows if r["status"] in ("correct", "incorrect")]
        corr_r = [r for r in att_r if r["is_correct"]]
        skip_r = [r for r in rows if r["status"] in ("skipped", "not_visited")]
        by_question_type[q_type] = {
            "total": len(rows),
            "attempted": len(att_r),
            "skipped": len(skip_r),
            "correct": len(corr_r),
            "accuracy": round(len(corr_r) / len(att_r), 4) if att_r else None,
            "avg_time_sec": round(sum(r["time_spent_sec"] for r in att_r) / len(att_r), 2) if att_r else 0.0,
            "avg_expected_sec": round(sum(r["expected_time_sec"] for r in rows) / len(rows), 2) if rows else 60.0,
            "answer_changes": sum(r["answer_changes"] for r in rows),
        }

    by_subtopic = []
    for (chapter, subtopic_tag, subject), rows in by_sub_acc.items():
        att_r = [r for r in rows if r["status"] in ("correct", "incorrect")]
        corr_r = [r for r in att_r if r["is_correct"]]
        skip_r = [r for r in rows if r["status"] in ("skipped", "not_visited")]
        acc = round(len(corr_r) / len(att_r), 4) if att_r else None
        by_subtopic.append({
            "chapter": chapter,
            "subtopic_tag": subtopic_tag,
            "subject": subject,
            "total": len(rows),
            "attempted": len(att_r),
            "skipped": len(skip_r),
            "correct": len(corr_r),
            "accuracy": acc,
            "avg_time_sec": round(sum(r["time_spent_sec"] for r in rows) / len(rows), 2) if rows else 0.0,
            "revisits": sum(max(0, r["visit_count"] - 1) for r in rows),
            "answer_changes": sum(r["answer_changes"] for r in rows),
        })
    by_subtopic.sort(key=lambda r: (r["accuracy"] if r["accuracy"] is not None else -1.0, -r["skipped"], r["chapter"]))

    irt_history = [
        {
            "question_id": e["question_id"],
            "is_correct": bool(e["is_correct"]),
            "topic_id": e["chapter"],
            "tier": e["difficulty"],
        }
        for e in attempted_ev
    ]
    behavioral = behavioral_psychometrics.compute_behavioral_summary(events, irt_history)

    total_real_students = int(db.query(func.count(distinct(TestAttempt.student_id))).scalar() or 0)
    total_real_attempts = int(db.query(func.count(TestAttempt.attempt_id)).scalar() or 0)

    return {
        "student_id": student_id,
        "paper_number": paper_number,
        "overall": {
            "total_questions": len(events),
            "attempted": len(attempted_ev),
            "correct": len(correct_ev),
            "incorrect": len(attempted_ev) - len(correct_ev),
            "accuracy": round(len(correct_ev) / len(attempted_ev), 4) if attempted_ev else None,
            "skipped_after_visit": len(skipped_ev),
            "not_visited": len(not_visited_ev),
            "marked_for_review_count": sum(1 for e in events if e["marked_for_review"]),
            "total_revisits": sum(max(0, e["visit_count"] - 1) for e in events),
            "total_answer_changes": sum(e["answer_changes"] for e in events),
            "total_time_ms": sum(e["time_spent_ms"] for e in events),
            "avg_time_attempted_sec": round(sum(e["time_spent_sec"] for e in attempted_ev) / len(attempted_ev), 2) if attempted_ev else 0.0,
            "avg_time_skipped_sec": round(sum(e["time_spent_sec"] for e in skipped_ev) / len(skipped_ev), 2) if skipped_ev else 0.0,
        },
        "behavioral_psychometrics": behavioral,
        "by_question_type": by_question_type,
        "by_subtopic": by_subtopic,
        "question_log": events,
        "retraining_readiness": {
            "db_students_with_attempts": total_real_students,
            "db_total_scored_attempts": total_real_attempts,
            "irt_bkt_em_min_students": 200,
            "irt_bkt_em_min_attempts": 20000,
            "deep_kt_min_students": 300,
            "ready_for_real_irt_bkt_retrain": total_real_students >= 200 and total_real_attempts >= 20000,
            "ready_for_real_deep_kt_retrain": total_real_students >= 300,
        },
    }


def _student_watermark(db: Session, student_id: str) -> tuple:
    att_count, max_att_id = (
        db.query(func.count(TestAttempt.attempt_id), func.max(TestAttempt.attempt_id))
        .filter(TestAttempt.student_id == student_id)
        .one()
    )
    sub_count = db.query(func.count(ExamSubmission.submission_id)).filter(ExamSubmission.student_id == student_id).scalar() or 0
    return (id(db.get_bind()), int(att_count or 0), int(max_att_id or 0), int(sub_count))


@router.get("/students/{student_id}/air_estimate")
def air_estimate(
    student_id: str,
    scope: str = Query("latest", pattern="^(latest|all)$"),
    paper_number: int | None = None,
    syllabus_mode: str = "all",
    db: Session = Depends(get_db),
):
    """
    scope=latest (default): the most recent paper is "this attempt", earlier answers are history.
    scope=all: every answer the student has given (last answer per question wins).
    paper_number=N: treat paper N as "this attempt" (overrides scope).
    The rank is only given when the evidence covers Physics, Chemistry and Biology (10 questions each);
    a chapter test borrows the earlier history to reach that.
    """
    if not db.query(Student).filter_by(student_id=student_id).first():
        raise HTTPException(status_code=404, detail="Student not found")
    air, _, syllabus = _ml()
    try:
        mode = syllabus.normalise_syllabus_mode(syllabus_mode)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    watermark = _student_watermark(db, student_id)
    cache_key = ("air_estimate", student_id, scope, paper_number, mode, watermark)

    def _compute():
        rows = db.query(TestAttempt).filter_by(student_id=student_id).order_by(TestAttempt.timestamp, TestAttempt.attempt_id).all()
        if not rows:
            return {**air.build_air_report([], syllabus_mode=mode), "request": {"scope": scope, "paper_number": None, "attempt_rows": 0}}
        if paper_number is None and scope == "all":
            report = air.build_air_report([_as_response(a) for a in rows], syllabus_mode=mode)
            return {**report, "request": {"scope": "all", "paper_number": None, "attempt_rows": len(rows)}}
        target = paper_number if paper_number is not None else rows[-1].paper_number
        current = [_as_response(a) for a in rows if a.paper_number == target]
        if not current:
            raise HTTPException(status_code=404, detail="No attempt found for this paper number")
        history = [_as_response(a) for a in rows if a.paper_number != target]
        report = air.build_air_report(current, history, syllabus_mode=mode)
        return {**report, "request": {"scope": "paper" if paper_number is not None else "latest", "paper_number": target, "attempt_rows": len(rows)}}

    return ml_cache.get_or_compute(cache_key, _compute)


@router.get("/students/{student_id}/remediation/{question_id}")
def question_remediation(
    student_id: str,
    question_id: str,
    selected_option: str | None = None,
    language: str = Query("en", pattern="^(en|hi)$"),
    db: Session = Depends(get_db),
):
    if not db.query(Student).filter_by(student_id=student_id).first():
        raise HTTPException(status_code=404, detail="Student not found")
    question = db.query(Question).filter_by(question_id=question_id).first()
    if not question:
        raise HTTPException(status_code=404, detail="Question not found")
    chosen = selected_option
    if chosen is None:
        last_attempt = (
            db.query(TestAttempt)
            .filter_by(student_id=student_id, question_id=question_id)
            .order_by(TestAttempt.timestamp.desc(), TestAttempt.attempt_id.desc())
            .first()
        )
        chosen = last_attempt.selected_option if last_attempt else None
    rag, _, _ = _ml_diagnostics_modules()
    return rag.generate_socratic_remediation(
        question_id=question.question_id,
        topic_id=adaptive_engine.canonical_chapter_name(question.topic_id),
        question_text=question.text,
        options=list(question.options or []),
        correct_answer=question.correct_answer,
        selected_option=chosen,
        language=language,
    )


@router.get("/students/{student_id}/ml_diagnostics")
def ml_diagnostics(
    student_id: str,
    top_k_actions: int = Query(10, ge=3, le=25),
    db: Session = Depends(get_db),
):
    if not db.query(Student).filter_by(student_id=student_id).first():
        raise HTTPException(status_code=404, detail="Student not found")
    _, dina, study_plan = _ml_diagnostics_modules()
    watermark = _student_watermark(db, student_id)
    cache_key = ("ml_diagnostics", student_id, top_k_actions, watermark)

    def _compute():
        rows = (
            db.query(TestAttempt, Question)
            .join(Question, TestAttempt.question_id == Question.question_id)
            .filter(TestAttempt.student_id == student_id)
            .order_by(TestAttempt.timestamp, TestAttempt.attempt_id)
            .all()
        )
        history = [
            {"question_id": a.question_id, "is_correct": bool(a.is_correct), "topic_id": q.topic_id, "tier": q.difficulty}
            for a, q in rows
        ]
        irt_prof = adaptive_engine.student_profile(history)
        attempt_records = [
            {
                "question_id": a.question_id,
                "topic_id": adaptive_engine.canonical_chapter_name(q.topic_id),
                "question_text": q.text,
                "is_correct": bool(a.is_correct),
                "time_taken_seconds": int(a.time_taken_seconds or 0),
                "expected_time_seconds": int(q.expected_time_seconds or 60),
                "difficulty": q.difficulty,
            }
            for a, q in rows
        ]
        now_utc = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
        last_ts_by_topic: dict[str, datetime.datetime] = {}
        for a, q in rows:
            if a.timestamp is not None:
                ts_naive = (
                    a.timestamp.astimezone(datetime.timezone.utc).replace(tzinfo=None)
                    if a.timestamp.tzinfo is not None
                    else a.timestamp
                )
                prev = last_ts_by_topic.get(q.topic_id)
                if prev is None or ts_naive > prev:
                    last_ts_by_topic[q.topic_id] = ts_naive

        topic_items: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for qid, tid, diff in db.query(Question.question_id, Question.topic_id, Question.difficulty).all():
            topic_items[tid].append((qid, diff))

        states = db.query(StudentTopicState).filter_by(student_id=student_id).all()
        topic_states_payload = []
        topic_progression = []
        for st in states:
            t_entry = irt_prof["topic_theta"].get(st.topic_id)
            t_theta = float(t_entry[0]) if t_entry else float(irt_prof["theta"])
            t_sem = float(t_entry[1]) if t_entry else float(irt_prof["theta_sem"])

            items = topic_items.get(st.topic_id) or []
            if items:
                probs = [
                    float(adaptive_engine.p_correct(t_theta, *adaptive_engine.item_params(qid, diff)[:2], 0.0))
                    for qid, diff in items
                ]
                mastery_est = round(sum(probs) / len(probs), 4)
            else:
                mastery_est = round(float(adaptive_engine.p_correct(t_theta, 1.0, 0.0, 0.0)), 4)

            last_ts = last_ts_by_topic.get(st.topic_id)
            elapsed_hours = round(max(0.0, (now_utc - last_ts).total_seconds() / 3600.0), 2) if last_ts else 0.0

            topic_states_payload.append({
                "topic_id": adaptive_engine.canonical_chapter_name(st.topic_id),
                "mastery_prob": mastery_est,
                "irt_theta": t_theta,
                "confidence_interval": min(0.5, round(t_sem, 4)),
                "level": st.level,
                "pace_flag": st.pace_flag,
                "streak": st.streak,
                "elapsed_hours": elapsed_hours,
            })
            topic_progression.append({
                "topic_id": st.topic_id,
                "level": st.level,
                "pace_flag": st.pace_flag,
                "streak": st.streak,
                "topic_theta": round(t_theta, 3),
                "topic_theta_sem": round(t_sem, 3),
                "mastery_estimate": mastery_est,
                "elapsed_hours_since_last_attempt": elapsed_hours,
                "last_3_results": list(st.last_3_results or []),
            })
        dina_profile = dina.compute_dina_and_rt_profile(attempt_records)
        plan = study_plan.compute_syllabus_coverage_and_improvement_plan(
            student_id=student_id,
            global_theta=float(irt_prof["theta"]),
            topic_states=topic_states_payload,
            attempt_records=attempt_records,
            top_k_actions=top_k_actions,
        )
        telemetry = _build_student_telemetry(db, student_id)
        return {
            "student_id": student_id,
            "experiment_arm": behavioral_psychometrics.assign_experiment_arm(student_id),
            "irt_profile": {
                "theta": round(float(irt_prof["theta"]), 3),
                "theta_sem": round(float(irt_prof["theta_sem"]), 3),
                "answers_used": irt_prof["answers_used"],
            },
            "topic_progression": sorted(topic_progression, key=lambda r: r["topic_theta"]),
            "dina_cognitive_profile": dina_profile,
            "study_plan": plan,
            "attempt_telemetry": {
                "overall": telemetry["overall"],
                "behavioral_psychometrics": telemetry["behavioral_psychometrics"],
                "by_question_type": telemetry["by_question_type"],
                "weakest_subtopics": telemetry["by_subtopic"][:10],
                "retraining_readiness": telemetry["retraining_readiness"],
            },
        }

    return ml_cache.get_or_compute(cache_key, _compute)


@router.get("/students/{student_id}/telemetry")
def student_telemetry(
    student_id: str,
    paper_number: int | None = None,
    db: Session = Depends(get_db),
):
    if not db.query(Student).filter_by(student_id=student_id).first():
        raise HTTPException(status_code=404, detail="Student not found")
    watermark = _student_watermark(db, student_id)
    cache_key = ("telemetry", student_id, paper_number, watermark)
    return ml_cache.get_or_compute(
        cache_key,
        lambda: _build_student_telemetry(db, student_id, paper_number=paper_number),
    )


@router.get("/students/{student_id}/test_sessions")
def student_test_sessions(student_id: str, db: Session = Depends(get_db)):
    """Real completed test-session history derived strictly from DB submissions and attempts."""
    if not db.query(Student).filter_by(student_id=student_id).first():
        raise HTTPException(status_code=404, detail="Student not found")
    watermark = _student_watermark(db, student_id)
    cache_key = ("test_sessions", student_id, watermark)

    def _compute() -> list[dict]:
        submissions = (
            db.query(ExamSubmission)
            .filter_by(student_id=student_id)
            .order_by(ExamSubmission.submitted_at.desc(), ExamSubmission.paper_number.desc())
            .all()
        )
        attempts = (
            db.query(TestAttempt)
            .filter_by(student_id=student_id)
            .order_by(TestAttempt.timestamp.desc(), TestAttempt.attempt_id.desc())
            .all()
        )
        attempts_by_paper: dict[int, list[TestAttempt]] = defaultdict(list)
        for att in attempts:
            attempts_by_paper[att.paper_number].append(att)

        serving_modes_by_qid: dict[str, str] = {}
        for lg in (
            db.query(ServingLog)
            .filter_by(student_id=student_id)
            .order_by(ServingLog.served_at, ServingLog.log_id)
            .all()
        ):
            serving_modes_by_qid[lg.question_id] = lg.paper_mode

        q_topics = {qid: tid for qid, tid in db.query(Question.question_id, Question.topic_id).all()}

        sessions: list[dict] = []
        covered_papers: set[int] = set()

        for sub in submissions:
            covered_papers.add(sub.paper_number)
            paper_atts = attempts_by_paper.get(sub.paper_number, [])
            resp_list = sub.responses if isinstance(sub.responses, list) else []
            total_q = len(resp_list) or len(paper_atts)
            correct_c = sum(1 for a in paper_atts if a.is_correct)
            incorrect_c = sum(1 for a in paper_atts if not a.is_correct)
            unattempted_c = max(0, total_q - len(paper_atts))
            score_pct = round(100.0 * correct_c / total_q, 1) if total_q else 0.0

            qids = [r.get("question_id") for r in resp_list if isinstance(r, dict) and r.get("question_id")]
            topics_in_paper = {q_topics[q] for q in qids if q in q_topics}
            served_modes = [serving_modes_by_qid[q] for q in qids if q in serving_modes_by_qid]

            if sub.initial_assessment_id is not None or str(sub.submission_id).startswith("initial:"):
                test_type = "initial_assessment"
                test_name = "Initial Baseline Assessment"
            elif served_modes and served_modes.count("topic") >= len(served_modes) / 2:
                test_type = "topic_wise"
                only_topic = next(iter(topics_in_paper)) if len(topics_in_paper) == 1 else None
                test_name = f"Topic Drill · {only_topic}" if only_topic else f"Topic-Wise Paper #{sub.paper_number}"
            elif served_modes and served_modes.count("adaptive") >= len(served_modes) / 2:
                test_type = "adaptive"
                test_name = f"Adaptive Practice #{sub.paper_number}"
            elif len(topics_in_paper) == 1 and total_q <= 60:
                test_type = "topic_wise"
                test_name = f"Topic Drill · {next(iter(topics_in_paper))}"
            elif total_q >= 150:
                test_type = "full_cbt"
                test_name = f"Full NEET CBT #{sub.paper_number}"
            else:
                test_type = "adaptive"
                test_name = f"Practice Paper #{sub.paper_number}"

            ts_iso = sub.submitted_at.isoformat() if sub.submitted_at else ""
            sessions.append({
                "session_id": str(sub.submission_id),
                "test_name": test_name,
                "test_type": test_type,
                "status": "completed",
                "started_at": ts_iso,
                "completed_at": ts_iso,
                "paper_number": sub.paper_number,
                "score_percent": score_pct,
                "correct_count": correct_c,
                "incorrect_count": incorrect_c,
                "unattempted_count": unattempted_c,
                "total_questions": total_q,
            })

        # Also include legacy papers recorded only in TestAttempt (without ExamSubmission)
        for p_num, paper_atts in sorted(attempts_by_paper.items(), reverse=True):
            if p_num in covered_papers:
                continue
            total_q = len(paper_atts)
            correct_c = sum(1 for a in paper_atts if a.is_correct)
            incorrect_c = total_q - correct_c
            topics_in_paper = {q_topics[a.question_id] for a in paper_atts if a.question_id in q_topics}
            if len(topics_in_paper) == 1 and total_q <= 60:
                test_type = "topic_wise"
                test_name = f"Topic Drill · {next(iter(topics_in_paper))}"
            elif total_q >= 150:
                test_type = "full_cbt"
                test_name = f"Full NEET CBT #{p_num}"
            else:
                test_type = "adaptive"
                test_name = f"Practice Paper #{p_num}"
            latest_ts = max((a.timestamp for a in paper_atts if a.timestamp is not None), default=None)
            ts_iso = latest_ts.isoformat() if latest_ts else ""
            sessions.append({
                "session_id": f"paper:{p_num}",
                "test_name": test_name,
                "test_type": test_type,
                "status": "completed",
                "started_at": ts_iso,
                "completed_at": ts_iso,
                "paper_number": p_num,
                "score_percent": round(100.0 * correct_c / total_q, 1) if total_q else 0.0,
                "correct_count": correct_c,
                "incorrect_count": incorrect_c,
                "unattempted_count": 0,
                "total_questions": total_q,
            })

        return sessions

    return ml_cache.get_or_compute(cache_key, _compute)


@router.get("/mlops/live_calibration")
def live_calibration(db: Session = Depends(get_db)):
    return behavioral_psychometrics.compute_live_calibration(db)


@router.get("/mlops/cache_stats")
def cache_stats():
    return ml_cache.cache_stats()


class ClassifyQuestionIn(BaseModel):
    question_text: str = Field(min_length=5, max_length=5000)
    options: list[str] = Field(default_factory=list, max_length=6)
    subject_hint: str | None = None


@router.post("/ml/classify_question")
def classify_question(payload: ClassifyQuestionIn):
    from . import hierarchical_taxonomy

    try:
        pipe = hierarchical_taxonomy.get_pipeline()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Taxonomy model unavailable: {type(exc).__name__}: {exc}")
    return pipe.classify(
        question_text=payload.question_text,
        options=payload.options,
        subject_hint=payload.subject_hint,
    )


@router.get("/mlops/taxonomy_benchmark")
def taxonomy_benchmark():
    from . import hierarchical_taxonomy

    report = hierarchical_taxonomy.load_saved_benchmark_report()
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="Taxonomy benchmark report not found. Run `python -m app.hierarchical_taxonomy` from backend/.",
        )
    return report


@router.get("/mlops/deep_taxonomy_benchmark")
def deep_taxonomy_benchmark():
    from . import deep_hierarchical_taxonomy

    report = deep_hierarchical_taxonomy.load_saved_deep_report()
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="Deep hierarchical taxonomy report not found. Run `python -m app.deep_hierarchical_taxonomy` from backend/.",
        )
    return report


@router.get("/mlops/gpu_benchmarks")
def gpu_benchmarks():
    deep_dir = ML_ROOT / "model" / "deep"
    bge_path = deep_dir / "bge_m3_chapter_benchmark.json"
    dense_path = deep_dir / "dense_challengers_report.json"
    if not bge_path.exists() and not dense_path.exists():
        raise HTTPException(status_code=404, detail="GPU benchmark reports not found.")
    return {
        "bge_m3_hierarchical_benchmark": json.loads(bge_path.read_text(encoding="utf-8")) if bge_path.exists() else None,
        "dense_encoders_report": json.loads(dense_path.read_text(encoding="utf-8")) if dense_path.exists() else None,
    }


@router.get("/mlops/rag_v2_benchmark")
def rag_v2_benchmark():
    from . import ncert_rag_v2

    report = ncert_rag_v2.load_saved_rag_v2_report()
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="NCERT RAG v2 benchmark report not found. Run `python -m app.ncert_rag_v2` from backend/.",
        )
    return report


@router.get("/mlops/model_provenance")
def model_provenance():
    _, provenance, _ = _ml()
    prov = provenance.build_provenance()
    problems = provenance.check_consistency(prov)
    return {**prov, "problems": problems, "passed": not problems}
