"""
ML endpoints: marks / rank estimate after an attempt, and the honest model-provenance table.

The ML code lives in the repo's `ml/` folder (see docs/ML_INTEGRATION.md). It is imported lazily,
so the backend still starts, and answers 503 with a clear message, if `ml/` or numpy is missing.

Included through adaptive_api.router, so main.py needs no extra line.
"""
from __future__ import annotations

import sys

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from . import adaptive_engine
from .database import get_db
from .db_models import Question, Student, StudentTopicState, TestAttempt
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
        topic_id=question.topic_id,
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
            "topic_id": q.topic_id,
            "question_text": q.text,
            "is_correct": bool(a.is_correct),
            "time_taken_seconds": int(a.time_taken_seconds or 0),
            "expected_time_seconds": int(q.expected_time_seconds or 60),
            "difficulty": q.difficulty,
        }
        for a, q in rows
    ]
    states = db.query(StudentTopicState).filter_by(student_id=student_id).all()
    topic_states_payload = []
    topic_progression = []
    for st in states:
        t_entry = irt_prof["topic_theta"].get(st.topic_id)
        t_theta = float(t_entry[0]) if t_entry else float(irt_prof["theta"])
        t_sem = float(t_entry[1]) if t_entry else float(irt_prof["theta_sem"])
        mastery_est = round(float(adaptive_engine.p_correct(t_theta, 1.0, 0.0, 0.0)), 4)
        topic_states_payload.append({
            "topic_id": st.topic_id,
            "mastery_prob": mastery_est,
            "irt_theta": t_theta,
            "confidence_interval": min(0.5, round(t_sem, 4)),
            "level": st.level,
            "pace_flag": st.pace_flag,
            "streak": st.streak,
            "elapsed_hours": 0.0,
        })
        topic_progression.append({
            "topic_id": st.topic_id,
            "level": st.level,
            "pace_flag": st.pace_flag,
            "streak": st.streak,
            "topic_theta": round(t_theta, 3),
            "topic_theta_sem": round(t_sem, 3),
            "mastery_estimate": mastery_est,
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
    return {
        "student_id": student_id,
        "irt_profile": {
            "theta": round(float(irt_prof["theta"]), 3),
            "theta_sem": round(float(irt_prof["theta_sem"]), 3),
            "answers_used": irt_prof["answers_used"],
        },
        "topic_progression": sorted(topic_progression, key=lambda r: r["topic_theta"]),
        "dina_cognitive_profile": dina_profile,
        "study_plan": plan,
    }


@router.get("/mlops/model_provenance")
def model_provenance():
    _, provenance, _ = _ml()
    prov = provenance.build_provenance()
    problems = provenance.check_consistency(prov)
    return {**prov, "problems": problems, "passed": not problems}
